"""Step 2: per-language expert routing frequencies on FLORES+ dev.

Saves data/routing_<model>.pt with:
  langs      list[str]
  selected   [n_langs, n_layers, n_experts]  fraction of tokens that select the expert (sums to top_k per layer)
  gate_mass  [n_langs, n_layers, n_experts]  mean gate weight given to the expert per token
  n_tokens   [n_langs]
"""

from __future__ import annotations

import argparse
import pathlib

import torch

from .common import (
    DATA_DIR,
    DEFAULT_LANGS,
    DEFAULT_MODEL,
    collect_routing,
    load_model,
    load_texts,
    model_tag,
    moe_shape,
    split_csv,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--langs", help="comma-separated FLORES+ codes")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, help="sentences per language (default: all)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    langs = split_csv(args.langs, DEFAULT_LANGS)
    model, tok = load_model(args.model, args.device)
    n_layers, n_experts, top_k = moe_shape(model)
    print(f"{args.model}: {n_layers} MoE layers, {n_experts} experts, top-{top_k}")

    selected, gate_mass, n_tokens = [], [], []
    for lang in langs:
        texts = load_texts(args.split, lang, args.limit, args.data_dir)
        sel, mass, n_tok = collect_routing(model, tok, texts, args.batch_size, args.max_len)
        selected.append(sel)
        gate_mass.append(mass)
        n_tokens.append(n_tok)
        print(f"{lang}: {len(texts)} sentences, {n_tok} tokens")

    out = args.data_dir / f"routing_{model_tag(args.model)}.pt"
    torch.save({
        "model": args.model, "split": args.split, "langs": langs, "top_k": top_k,
        "selected": torch.stack(selected), "gate_mass": torch.stack(gate_mass),
        "n_tokens": torch.tensor(n_tokens),
    }, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
