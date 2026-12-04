"""Step 4: mask a language's candidate experts and measure perplexity on FLORES+ devtest.

Compares, for every language:
  base     no experts masked
  target   the candidate experts of --lang (from data/experts_<model>.json) masked
  random   the same number of experts per layer, picked at random among the others (--n-random runs)

A real language expert raises its own language's perplexity much more than the random control,
and other languages' perplexity much less. Writes data/ablation_<model>_<lang>.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from .common import (
    DATA_DIR,
    DEFAULT_MODEL,
    load_model,
    load_texts,
    mask_experts,
    model_tag,
    moe_shape,
    perplexity,
    split_csv,
)


def random_like(target: dict[int, list[int]], n_experts: int, rng: random.Random) -> dict[int, list[int]]:
    out = {}
    for layer, ids in target.items():
        pool = [e for e in range(n_experts) if e not in set(ids)]
        out[layer] = rng.sample(pool, min(len(ids), len(pool)))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lang", required=True, help="language whose candidate experts are masked")
    ap.add_argument("--langs", help="languages to evaluate (default: all languages in the experts file)")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--limit", type=int, help="sentences per language (default: all)")
    ap.add_argument("--n-random", type=int, default=3, help="random-control runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    tag = model_tag(args.model)
    info = json.loads((args.data_dir / f"experts_{tag}.json").read_text(encoding="utf-8"))
    target = {int(l): ids for l, ids in info["experts"][args.lang].items()}
    langs = split_csv(args.langs, info["langs"])
    n_masked = sum(len(v) for v in target.values())
    if n_masked == 0:
        raise SystemExit(f"no candidate experts for {args.lang}: lower --thr in the metrics step")

    model, tok = load_model(args.model, args.device)
    _, n_experts, _ = moe_shape(model)
    texts = {lang: load_texts(args.split, lang, args.limit, args.data_dir) for lang in langs}

    def ppl_all() -> dict[str, float]:
        return {lang: perplexity(model, tok, t, args.batch_size, args.max_len) for lang, t in texts.items()}

    print(f"masking {n_masked} experts of {args.lang} over {len(target)} layers")
    base = ppl_all()
    with mask_experts(model, target):
        abl = ppl_all()
    rng = random.Random(args.seed)
    rand_runs = []
    for k in range(args.n_random):
        with mask_experts(model, random_like(target, n_experts, rng)):
            rand_runs.append(ppl_all())
        print(f"random control {k + 1}/{args.n_random} done")
    rand = {lang: sum(r[lang] for r in rand_runs) / len(rand_runs) for lang in langs}

    print(f"\n{'lang':10s} {'base':>9s} {'target':>9s} {'random':>9s} {'d_target':>9s} {'d_random':>9s}")
    rows = {}
    for lang in langs:
        dt, dr = abl[lang] / base[lang] - 1, rand[lang] / base[lang] - 1
        rows[lang] = {"base": base[lang], "target": abl[lang], "random": rand[lang],
                      "rel_target": dt, "rel_random": dr}
        mark = "  <-" if lang == args.lang else ""
        print(f"{lang:10s} {base[lang]:9.2f} {abl[lang]:9.2f} {rand[lang]:9.2f} {dt:+9.1%} {dr:+9.1%}{mark}")

    out = args.data_dir / f"ablation_{tag}_{args.lang}.json"
    out.write_text(json.dumps({"model": args.model, "lang": args.lang, "split": args.split,
                               "n_masked": n_masked, "masked": target, "results": rows,
                               "random_runs": rand_runs}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
