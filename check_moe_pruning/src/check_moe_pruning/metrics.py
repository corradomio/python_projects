"""Step 3: language-specialization metrics from data/routing_<model>.pt (no GPU needed).

For each layer l, expert e and language L, with p(e|L) the routing distribution of L:
  ratio[L,l,e]  = p(e|L) / mean_L' p(e|L')           > thr  -> candidate expert for L
  entropy[l,e]  = H(p(L|e))                           low   -> expert serves few languages
  mi[l]         = I(Expert; Language) at layer l      where language information is concentrated
  js[L1,L2]     = Jensen-Shannon divergence of routing, averaged over layers

Writes data/experts_<model>.json: {lang: {layer: [expert ids]}} and the metrics above.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

from .common import DATA_DIR, DEFAULT_MODEL, model_tag

EPS = 1e-12


def kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (p.clamp_min(EPS) / q.clamp_min(EPS)).log()).sum(-1)


def compute(freq: torch.Tensor) -> dict[str, torch.Tensor]:
    """freq: [n_langs, n_layers, n_experts] (selection frequency or gate mass)."""
    p = freq / freq.sum(-1, keepdim=True).clamp_min(EPS)          # p(e | L, l)
    avg = p.mean(0, keepdim=True)                                   # p(e | l), uniform language prior
    ratio = p / avg.clamp_min(EPS)
    p_lang = p / p.sum(0, keepdim=True).clamp_min(EPS)              # p(L | e, l)
    entropy = -(p_lang * p_lang.clamp_min(EPS).log()).sum(0)        # [n_layers, n_experts]
    mi = kl(p, avg).mean(0)                                         # [n_layers]
    n = p.shape[0]
    js = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            m = (p[i] + p[j]) / 2
            js[i, j] = (0.5 * kl(p[i], m) + 0.5 * kl(p[j], m)).mean()
    return {"p": p, "ratio": ratio, "entropy": entropy, "mi": mi, "js": js}


def language_experts(p: torch.Tensor, ratio: torch.Tensor, li: int, thr: float, min_p: float) -> dict[int, list[int]]:
    return {l: torch.nonzero((ratio[li, l] > thr) & (p[li, l] > min_p)).flatten().tolist()
            for l in range(p.shape[1])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="selects data/routing_<model>.pt")
    ap.add_argument("--weight", choices=["selected", "gate_mass"], default="selected",
                    help="selection counts or gate-weight mass")
    ap.add_argument("--thr", type=float, default=2.0, help="minimum specialization ratio")
    ap.add_argument("--min-p", type=float, help="minimum p(e|L) (default: 1/n_experts, i.e. above uniform)")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    tag = model_tag(args.model)
    d = torch.load(args.data_dir / f"routing_{tag}.pt")
    langs: list[str] = d["langs"]
    m = compute(d[args.weight])
    p, ratio = m["p"], m["ratio"]
    n_experts = p.shape[2]
    min_p = args.min_p if args.min_p is not None else 1.0 / n_experts

    experts = {lang: language_experts(p, ratio, i, args.thr, min_p) for i, lang in enumerate(langs)}

    print(f"I(Expert; Language) per layer ({args.weight}):")
    for l, v in enumerate(m["mi"].tolist()):
        print(f"  layer {l:2d}  {v:.4f}  " + "#" * int(v * 200))
    print(f"\nCandidate language experts (ratio > {args.thr}, p > {min_p:.4f}):")
    for lang in langs:
        per_layer = [len(v) for v in experts[lang].values()]
        print(f"  {lang:10s} total={sum(per_layer):4d}  per layer={per_layer}")
    print("\nMost language-specific experts (lowest entropy of p(L|e)):")
    flat = m["entropy"].flatten().argsort()[:15]
    for k in flat.tolist():
        l, e = divmod(k, n_experts)
        top = ratio[:, l, e].argmax().item()
        print(f"  layer {l:2d} expert {e:3d}  H={m['entropy'][l, e]:.3f}  top={langs[top]} ratio={ratio[top, l, e]:.1f}")
    print("\nRouting JS divergence between languages (mean over layers):")
    print("           " + " ".join(f"{x[:8]:>8s}" for x in langs))
    for i, lang in enumerate(langs):
        print(f"  {lang[:8]:8s} " + " ".join(f"{v:8.4f}" for v in m["js"][i].tolist()))

    out = args.data_dir / f"experts_{tag}.json"
    out.write_text(json.dumps({
        "model": d["model"], "weight": args.weight, "thr": args.thr, "min_p": min_p, "langs": langs,
        "experts": experts,
        "mi_per_layer": m["mi"].tolist(),
        "js": m["js"].tolist(),
        "ratio": ratio.tolist(),
        "entropy": m["entropy"].tolist(),
    }), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
