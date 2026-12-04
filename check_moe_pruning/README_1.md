The usual approach has three steps. First, record which experts the router picks for text in each language. Second, score how concentrated each expert is on one language. Third, confirm with an ablation that the expert actually matters for that language. The cleanest dataset is a parallel corpus such as FLORES-200, where every language says the same thing.

## 1. Collect routing statistics per language

Run the model over text in each language and record the router's top-k choices for every token at every layer. You get a count tensor `C[layer, expert, language]`.

In HF `transformers`, Mixtral, Qwen-MoE, OLMoE, DeepSeek and others accept `output_router_logits=True`:

```python
import torch
from collections import defaultdict

@torch.no_grad()
def routing_counts(model, tok, texts, top_k, n_layers, n_experts, device="cuda"):
    counts = torch.zeros(n_layers, n_experts)          # selection counts
    gate_mass = torch.zeros(n_layers, n_experts)       # sum of gate probabilities
    n_tokens = 0
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=512).to(device)
        out = model(**enc, output_router_logits=True)
        mask = enc["attention_mask"].flatten().bool()
        for l, logits in enumerate(out.router_logits):  # (batch*seq, n_experts)
            logits = logits[mask].float()
            probs = logits.softmax(-1)
            topv, topi = probs.topk(top_k, dim=-1)
            counts[l] += torch.bincount(topi.flatten(), minlength=n_experts).cpu()
            gate_mass[l].index_add_(0, topi.flatten().cpu(), topv.flatten().cpu())
        n_tokens += int(mask.sum())
    return counts / n_tokens, gate_mass / n_tokens    # per-token frequencies
```

Some models don't expose router logits this way, for example DeepSeek-V2/V3 with custom code, or vLLM. For those, register a forward hook on each `gate`/`router` module.

## 2. Score how specialized each expert is

Let `f(e|L)` be expert *e*'s selection frequency on language *L* at a given layer, and `f(e)` its frequency over all languages.

| Metric | Formula | Meaning |
|---|---|---|
| **Specialization ratio** | `f(e|L) / f(e)` | Above 1 means the expert is used more on L than on average; ≥2–3 is a strong signal |
| **Language entropy of an expert** | `H(p(L|e))`, with `p(L|e) ∝ f(e|L)` | Low means the expert serves few languages; `log(#langs)` means it is fully shared |
| **Expert-distribution divergence** | `JS(f(·|L1) ‖ f(·|L2))` per layer | How differently two languages are routed; a heatmap shows language families clustering |
| **Mutual information** | `I(Expert; Language)` per layer | One number per layer showing where language specialization lives |
| **Statistical significance** | Permutation test: shuffle language labels across sentences and recompute the ratio | Rules out noise, especially for low-resource languages with few tokens |

Report both selection counts and gate-probability mass. An expert that is selected often with a tiny gate weight matters less.

Two things to expect:
- **Layer pattern.** Language-specific routing is usually strongest in the early layers (lexical and script level) and the last layers (generation). Middle layers tend to be more language-agnostic and shared.
- **Script is a confound.** "Russian expert" vs. "Cyrillic expert" is hard to tell apart. Include languages that share a script (es/pt/it, ru/uk/bg) and languages written in more than one script (Serbian Latin/Cyrillic, Hindi vs. romanized Hindi) to separate the two.

## 3. Check causally with ablation

High routing frequency does not prove an expert is needed. To check, mask an expert or a set of experts: set its router logit to `-inf` so the top-k picks the next best. Then measure per-language **perplexity** on held-out text, or accuracy on a task.

An expert is language-specific for L if:

```
ΔPPL(L) ≫ 0   and   ΔPPL(other languages) ≈ 0
```

This is exactly the signal a pruning decision needs. Experts with high specialization for languages you don't need, plus a small ΔPPL on the languages you keep, are the pruning candidates. You can also go the other way and keep only the top-N experts by `f(e|L)` for your target languages, then measure the retained quality.

## 4. Which datasets to use

**For routing analysis, use parallel data.** It holds content constant, so differences in routing come from the language and not from the topic:

- **FLORES-200** (`facebook/flores` or `openlanguagedata/flores_plus`): 204 languages, about 2,000 professionally translated sentences each. This is the standard choice.
- **NTREX-128**: 128 languages, translated news.
- **Tatoeba / OPUS-100**: more sentences per pair, but noisier.

**For natural, longer monolingual text,** which makes the statistics more realistic and gives more tokens for low-resource languages:

- **FineWeb-2**, **CulturaX**, **MADLAD-400**, **mC4**: web text in hundreds of languages.
- **Wikipedia** (`wikimedia/wikipedia`, one config per language): clean, but encyclopedic in style.

**For task-level evaluation in the ablation step,** where perplexity alone may miss damage:

- **Belebele**: reading comprehension in 122 language variants, built on FLORES passages, so it pairs naturally with FLORES routing statistics.
- **XNLI**, **XCOPA**, **XStoryCloze**, **PAWS-X**: classification and reasoning.
- **MGSM**: math in 10 languages. It checks whether removing "language experts" also hurts reasoning in that language.
- **FLORES translation** scored with chrF or COMET: a generation-quality check.

**Practical recipe:**
1. Use FLORES-200 `dev` (about 1,000 sentences per language) to compute routing statistics.
2. Use FLORES-200 `devtest`, or a FineWeb-2 slice, as held-out text for ablation perplexity, so you don't select and evaluate on the same data.
3. Use Belebele and MGSM as downstream checks.
4. Include English, a few high-resource languages (zh, es, ru, ar, hi), same-script pairs, and a couple of low-resource languages. Add a source-code language (from The Stack) to see whether the "language" experts are really code-versus-natural-language experts.

One caveat about prior work: the Mixtral paper found little *topic or domain* specialization (measured on The Pile), while routing that follows syntax and tokens was clear. Language specialization is generally stronger than domain specialization. Still, validate with ablation rather than relying on routing frequency alone.
