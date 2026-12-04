Each dataset has one job in the pipeline:

| Step | Dataset | What it produces |
|---|---|---|
| 1. Routing statistics | FLORES+ `dev` | How often each expert is chosen, per language and layer |
| 2. Specialization metrics | (computed from step 1) | Candidate language experts |
| 3. Ablation | FLORES+ `devtest`, or a FineWeb-2 sample | ΔPerplexity per language when an expert is masked |
| 4. Downstream check | Belebele, XNLI, XCOPA, MGSM… through `lm-eval` | Task accuracy with and without those experts |

## 0. Fix `download_datasets.py` first

I found three problems in your current script:
- **The save step will crash.** `dev_texts[l] = d["dev"]` stores a `Dataset` object, so `json.dumps` will fail. Use `d["dev"]["text"]` (and the same for `devtest`).
- **`'default'` is in `LANGS`.** That config is every language merged together, so drop it.
- **`data/flores_plus/devtest` is empty.** The `hf download` call fetched nothing, which usually means the gated-access agreement on the FLORES+ page hasn't been accepted yet, or you're not logged in.

Install the extra packages you'll need:

```powershell
uv add transformers accelerate lm-eval
```

**Which model:** with your 16 GB RTX A5000, `allenai/OLMoE-1B-7B-0924` (64 experts, top-8) is a good fit. In bf16 it takes about 14 GB, so keep batch size and sequence length small. Mixtral and Qwen-MoE won't fit without quantization.

## 1. Routing statistics (FLORES+ dev)

```python
import json, pathlib, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "allenai/OLMoE-1B-7B-0924"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()

cfg = model.config
E = getattr(cfg, "num_experts", None) or cfg.num_local_experts
K = cfg.num_experts_per_tok
NL = cfg.num_hidden_layers

@torch.no_grad()
def route_stats(texts, bs=8, max_len=256):
    sel = torch.zeros(NL, E, dtype=torch.float64)   # how often each expert is chosen
    mass = torch.zeros_like(sel)                    # summed gate probability
    ntok = 0
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to("cuda")
        out = model(**enc, output_router_logits=True, use_cache=False)
        m = enc.attention_mask.flatten().bool()            # skip padding tokens
        for l, lg in enumerate(out.router_logits):         # (batch*seq, E)
            p = lg[m].float().softmax(-1)
            v, idx = p.topk(K, dim=-1)
            sel[l] += torch.bincount(idx.flatten(), minlength=E).double().cpu()
            mass[l].index_add_(0, idx.flatten().cpu(), v.flatten().double().cpu())
        ntok += int(m.sum())
    return sel / ntok, mass / ntok

LANGS = ["eng_Latn", "ita_Latn", "spa_Latn", "por_Latn", "rus_Cyrl", "ukr_Cyrl",
         "cmn_Hans", "arb_Arab", "hin_Deva", "swh_Latn", "yor_Latn"]
F = []
for lang in LANGS:
    texts = json.loads(pathlib.Path(f"data/flores_dev/{lang}.json").read_text(encoding="utf-8"))
    sel, _ = route_stats(texts)
    F.append(sel)
    print(lang, "done")
F = torch.stack(F)                                   # [N_lang, NL, E]
torch.save({"langs": LANGS, "F": F}, "data/routing_flores_dev.pt")
```

## 2. Specialization metrics (no model needed)

```python
d = torch.load("data/routing_flores_dev.pt"); F, LANGS = d["F"], d["langs"]
P = F / F.sum(-1, keepdim=True)                # p(e | L, layer)
avg = P.mean(0, keepdim=True)                  # p(e | layer), uniform over languages
ratio = P / avg.clamp_min(1e-12)               # specialization ratio
pLe = P / P.sum(0, keepdim=True)               # p(L | e)
H = -(pLe * pLe.clamp_min(1e-12).log()).sum(0) # [NL, E]: low = language-specific
MI = (P * (P.clamp_min(1e-12) / avg.clamp_min(1e-12)).log()).sum(-1).mean(0)  # [NL]: I(E;L) per layer

def language_experts(lang, thr=2.0, min_p=1.0 / E):
    li = LANGS.index(lang)
    return {l: torch.nonzero((ratio[li, l] > thr) & (P[li, l] > min_p)).flatten().tolist()
            for l in range(NL)}

print("MI per layer:", MI.numpy().round(3))
print("ita experts:", language_experts("ita_Latn"))
```

Plot `MI` against layer and a heatmap of `ratio[:, l, :]` for a few layers. Related languages (es/pt/it, ru/uk) should share experts.

## 3. Ablation (FLORES+ devtest)

To mask experts, set their router logits to `-inf` with a hook. The other experts are then picked in their place.

```python
import math, torch.nn.functional as Fn

def mask_experts(masked):                      # masked: {layer: [expert ids]}
    gates = [m for n, m in model.named_modules()
             if n.endswith(("mlp.gate", "block_sparse_moe.gate")) and isinstance(m, torch.nn.Linear)]
    assert len(gates) == NL, f"found {len(gates)} gates: check the router module names for this model"
    handles = []
    for l, ids in masked.items():
        if not ids: continue
        idx = torch.tensor(ids, device="cuda")
        def hook(mod, inp, out, idx=idx):
            out = out.clone(); out[..., idx] = float("-inf"); return out
        handles.append(gates[l].register_forward_hook(hook))
    return handles                              # call h.remove() on each to undo

@torch.no_grad()
def ppl(texts, bs=8, max_len=256):
    nll, n = 0.0, 0
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to("cuda")
        logits = model(**enc, use_cache=False).logits[:, :-1].float()
        tgt, m = enc.input_ids[:, 1:], enc.attention_mask[:, 1:].bool()
        loss = Fn.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        nll += loss[m].sum().item(); n += int(m.sum())
    return math.exp(nll / n)

test = {l: json.loads(pathlib.Path(f"data/flores_devtest/{l}.json").read_text(encoding="utf-8")) for l in LANGS}
base = {l: ppl(t) for l, t in test.items()}

target = language_experts("ita_Latn")
hs = mask_experts(target)
abl = {l: ppl(t) for l, t in test.items()}
for h in hs: h.remove()

for l in LANGS:
    print(f"{l:10s} base={base[l]:8.2f}  ablated={abl[l]:8.2f}  rel. change={abl[l]/base[l]-1:+.1%}")
```

How to read the results:
- **Compare each language only with itself.** Absolute perplexity differs between languages because of tokenization, so look at the relative change per language.
- **Run a control.** Mask the same number of **random** experts in each layer, or experts with matching overall frequency. A real language expert hurts its own language much more than the random set does, and hurts other languages much less.
- **The "experts to prune" answer is the reverse view.** Experts whose ablation barely changes the languages you keep are the ones you can prune.

## 4. Downstream tasks (lm-eval)

`lm-eval` downloads and formats Belebele, XNLI, XCOPA, XStoryCloze, PAWS-X and MGSM itself, so you don't need to load those datasets yourself. Pass it your in-memory model and the masking hooks stay active:

```python
import lm_eval
from lm_eval.models.huggingface import HFLM

lm = HFLM(pretrained=model, tokenizer=tok, batch_size=8)
tasks = ["belebele_ita_Latn", "belebele_eng_Latn", "xnli_it", "xcopa_it"]

base_res = lm_eval.simple_evaluate(model=lm, tasks=tasks)["results"]
hs = mask_experts(target)
abl_res = lm_eval.simple_evaluate(model=lm, tasks=tasks)["results"]
for h in hs: h.remove()
```

To check the exact task names, run:

```powershell
lm-eval ls tasks
```

## Notes

- **FineWeb-2:** use it in place of FLORES in step 1 or 3 when you want more tokens or more natural text. Feed the list from `sample_fineweb(lang)` to `route_stats` or `ppl` in the same way.
- **Router module names:** the hook in step 3 matches router modules named `mlp.gate` (OLMoE, Qwen-MoE) or `block_sparse_moe.gate` (Mixtral). The `assert` fails loudly if your `transformers` version or model names them differently. If it does, print `model.named_modules()` to find the router.