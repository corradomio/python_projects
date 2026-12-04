"""Step 5: downstream accuracy with lm-evaluation-harness, with and without a language's experts.

lm-eval downloads and formats the benchmarks itself. Useful task names:
  belebele_<flores code>   e.g. belebele_ita_Latn, belebele_eng_Latn   (122 language variants)
  xnli_<xx>                ar bg de el en es fr hi ru sw th tr ur vi zh (no Italian)
  xcopa_<xx>               et ht id it qu sw ta th tr vi zh
  xstorycloze_<xx>         ar en es eu hi id my ru sw te zh
  paws_<xx>                de en es fr ja ko zh
  mgsm_direct_<xx>         bn de en es fr ja ru sw te th zh (generation: slow)
List all with: lm-eval ls tasks

Runs base, target (experts of --lang masked) and random (same count per layer) and
writes data/tasks_<model>_<lang>.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

import lm_eval
from lm_eval.models.huggingface import HFLM

from .ablate import random_like
from .common import (
    DATA_DIR,
    DEFAULT_MODEL,
    load_model,
    mask_experts,
    model_tag,
    moe_shape,
    split_csv,
)


def scores(results: dict) -> dict[str, dict[str, float]]:
    """Keep the numeric metrics (acc, acc_norm, exact_match, ...) of each task."""
    return {task: {k: v for k, v in r.items() if isinstance(v, (int, float)) and "stderr" not in k and k != "sample_len"}
            for task, r in results["results"].items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lang", required=True, help="language whose candidate experts are masked")
    ap.add_argument("--tasks", required=True, help="comma-separated lm-eval task names")
    ap.add_argument("--limit", type=int, help="examples per task (for quick runs)")
    ap.add_argument("--num-fewshot", type=int)
    ap.add_argument("--no-random", action="store_true", help="skip the random-expert control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    tag = model_tag(args.model)
    info = json.loads((args.data_dir / f"experts_{tag}.json").read_text(encoding="utf-8"))
    target = {int(l): ids for l, ids in info["experts"][args.lang].items()}
    tasks = split_csv(args.tasks, [])

    model, tok = load_model(args.model, args.device)
    _, n_experts, _ = moe_shape(model)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size)

    def run() -> dict[str, dict[str, float]]:
        return scores(lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=args.limit,
                                              num_fewshot=args.num_fewshot, log_samples=False))

    runs = {"base": run()}
    with mask_experts(model, target):
        runs["target"] = run()
    if not args.no_random:
        with mask_experts(model, random_like(target, n_experts, random.Random(args.seed))):
            runs["random"] = run()

    print(f"\nmasked {sum(len(v) for v in target.values())} experts of {args.lang}")
    for task in runs["base"]:
        for metric in runs["base"][task]:
            cells = "  ".join(f"{name}={runs[name][task][metric]:.4f}" for name in runs)
            print(f"{task:28s} {metric:24s} {cells}")

    out = args.data_dir / f"tasks_{tag}_{args.lang}.json"
    out.write_text(json.dumps({"model": args.model, "lang": args.lang, "tasks": tasks, "limit": args.limit,
                               "runs": runs}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
