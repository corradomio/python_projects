"""Shared helpers: model loading, router discovery, routing capture, expert masking, perplexity."""

from __future__ import annotations

import json
import math
import pathlib
import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

# DEFAULT_MODEL = "allenai/OLMoE-1B-7B-0924"
DEFAULT_MODEL = "arcee-ai/Trinity-Mini"

DEFAULT_LANGS = [
    "eng_Latn", "ita_Latn", "spa_Latn", "por_Latn", "fra_Latn", "deu_Latn",
    "rus_Cyrl", "ukr_Cyrl", "cmn_Hans", "arb_Arab", "hin_Deva", "swh_Latn", "yor_Latn",
]
DATA_DIR = pathlib.Path("data")


# ----------------------------------------------------------------------------- io

def model_tag(model_name: str) -> str:
    """Filesystem-safe short name for a model id or path."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.rstrip("/\\").split("/")[-1])


def load_texts(split: str, lang: str, limit: int | None = None, data_dir: pathlib.Path = DATA_DIR) -> list[str]:
    """Texts exported by prepare_flores: data/flores_<split>/<lang>.json."""
    path = data_dir / f"flores_{split}" / f"{lang}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m check_moe_pruning.prepare_flores` first")
    texts = json.loads(path.read_text(encoding="utf-8"))
    return texts[:limit] if limit else texts


def split_csv(value: str | None, default: list[str]) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else list(default)


# -------------------------------------------------------------------------- model

def load_model(model_name: str, device: str = "cuda", dtype: str = "bfloat16"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # use_kernels=False: transformers 5 otherwise swaps in fused Hub kernels, which need Triton
    # (not available on Windows) and may replace the router modules the hooks attach to.
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=getattr(torch, dtype), device_map=device, use_kernels=False
    ).eval()
    return model, tok

def unload_model(model: nn.Module):
    import torch
    import gc
    model.to(device="cpu")
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return None


def find_routers(model: nn.Module) -> list[nn.Module]:
    """The per-layer router modules, in layer order.

    transformers 5 implements the router of OLMoE, Mixtral, Qwen2/3-MoE, ... as a
    `*TopKRouter` module returning (router_logits, top_k_scores, top_k_indices).
    """
    routers = [m for _, m in model.named_modules() if type(m).__name__.endswith("TopKRouter")]
    if not routers:
        routers = [m for _, m in model.named_modules() if type(m).__name__.endswith("TopkRouter")]
    if not routers:
        names = sorted({type(m).__name__ for m in model.modules() if "router" in type(m).__name__.lower()
                        or "gate" in type(m).__name__.lower()})
        raise RuntimeError(f"no *TopKRouter modules found in {type(model).__name__}; router-like classes: {names}")
    return routers


def moe_shape(model: nn.Module) -> tuple[int, int, int]:
    """(n_moe_layers, n_experts, top_k)."""
    routers = find_routers(model)
    r = routers[0]
    return len(routers), int(r.weight.shape[0]), int(r.top_k)


# ------------------------------------------------------------------ routing capture

class RoutingRecorder:
    """Accumulates, per MoE layer and expert, how often the expert is selected and its gate weight.

    Uses the router's own top-k output, so it reflects exactly what the model computes
    (including any expert mask applied with `mask_experts`).
    """

    def __init__(self, model: nn.Module):
        self.routers = find_routers(model)
        self.n_layers, self.n_experts, self.top_k = len(self.routers), *moe_shape(model)[1:]
        self.token_mask: torch.Tensor | None = None  # flattened attention mask of the current batch
        self.reset()

    def reset(self):
        self.selected = torch.zeros(self.n_layers, self.n_experts, dtype=torch.float64)
        self.gate_mass = torch.zeros_like(self.selected)
        self.n_tokens = 0

    def _hook(self, layer: int):
        def hook(_mod, _inp, out):
            _, scores, indices = out
            if self.token_mask is not None:
                scores, indices = scores[self.token_mask], indices[self.token_mask]
            idx = indices.flatten().cpu()
            self.selected[layer] += torch.bincount(idx, minlength=self.n_experts).double()
            self.gate_mass[layer].index_add_(0, idx, scores.flatten().double().cpu())
        return hook

    @contextmanager
    def attached(self):
        handles = [r.register_forward_hook(self._hook(i)) for i, r in enumerate(self.routers)]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    def frequencies(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token selection frequency and mean gate weight, shape [n_layers, n_experts]."""
        n = max(self.n_tokens, 1)
        return self.selected / n, self.gate_mass / n


@torch.no_grad()
def collect_routing(model, tok, texts: list[str], batch_size: int = 8, max_len: int = 256):
    rec = RoutingRecorder(model)
    device = next(model.parameters()).device
    with rec.attached():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(device)
            rec.token_mask = enc["attention_mask"].flatten().bool()
            model(**enc, use_cache=False)
            rec.n_tokens += int(rec.token_mask.sum())
    rec.token_mask = None
    selected, gate_mass = rec.frequencies()
    return selected, gate_mass, rec.n_tokens


# ------------------------------------------------------------------ expert masking

def _masked_router_hook(expert_ids: torch.Tensor):
    """Recompute the softmax/top-k selection with some experts' logits set to -inf."""

    def hook(mod, _inp, out):
        logits, scores, _ = out
        masked = logits.clone()
        masked[..., expert_ids.to(masked.device)] = float("-inf")
        probs = torch.softmax(masked.float(), dim=-1)
        top_v, top_i = torch.topk(probs, mod.top_k, dim=-1)
        # Mixtral always renormalizes the top-k weights; OLMoE/Qwen do it only if configured.
        if getattr(mod, "norm_topk_prob", type(mod).__name__.startswith("Mixtral")):
            top_v = top_v / top_v.sum(dim=-1, keepdim=True)
        return masked, top_v.to(scores.dtype), top_i

    return hook


SUPPORTED_ROUTERS = ("Olmoe", "Mixtral", "Qwen2Moe", "Qwen3Moe")


@contextmanager
def mask_experts(model: nn.Module, masked: dict[int, list[int]]):
    """Disable experts: `masked` maps MoE-layer index -> expert ids. The router picks the next best."""
    routers = find_routers(model)
    name = type(routers[0]).__name__
    if not name.startswith(SUPPORTED_ROUTERS):
        raise NotImplementedError(f"masking is implemented for softmax-top-k routers {SUPPORTED_ROUTERS}, not {name}")
    handles = []
    for layer, ids in masked.items():
        layer = int(layer)
        if ids:
            handles.append(routers[layer].register_forward_hook(
                _masked_router_hook(torch.tensor(sorted(set(ids)), dtype=torch.long))))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# -------------------------------------------------------------------- perplexity

@torch.no_grad()
def perplexity(model, tok, texts: list[str], batch_size: int = 8, max_len: int = 256) -> float:
    device = next(model.parameters()).device
    nll, n = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(device)
        logits = model(**enc, use_cache=False).logits[:, :-1].float()
        target = enc["input_ids"][:, 1:]
        valid = enc["attention_mask"][:, 1:].bool()
        loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        nll += loss[valid].sum().item()
        n += int(valid.sum())
    return math.exp(nll / max(n, 1))
