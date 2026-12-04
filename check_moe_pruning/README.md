# check-moe-pruning

Find which experts of a Mixture-of-Experts LLM are specialized for specific human languages,
and check whether they can be pruned.

Background notes: `README_1.md` (method), `README_2.md` (datasets), `README_3.md` (pipeline).

## Pipeline

All commands run from the project root. Every step writes its output under `data/`.

| Step | Command | Output |
|---|---|---|
| 1. Export FLORES+ to JSON | `uv run python -m check_moe_pruning.prepare_flores` | `data/flores_dev/*.json`, `data/flores_devtest/*.json` |
| 2. Routing statistics | `uv run python -m check_moe_pruning.routing_stats` | `data/routing_<model>.pt` |
| 3. Specialization metrics | `uv run python -m check_moe_pruning.metrics` | `data/experts_<model>.json`, printed summary |
| 4. Ablation (perplexity) | `uv run python -m check_moe_pruning.ablate --lang ita_Latn` | `data/ablation_<model>_<lang>.json` |
| 5. Downstream tasks | `uv run python -m check_moe_pruning.eval_tasks --lang ita_Latn --tasks belebele_ita_Latn,xcopa_it` | `data/tasks_<model>_<lang>.json` |

Every script accepts `--help`. Common options:

- `--model` (default `allenai/OLMoE-1B-7B-0924`, which fits in 16 GB in bf16)
- `--langs eng_Latn,ita_Latn,...` (FLORES+ codes)
- `--batch-size`, `--max-len`, `--limit` (number of sentences per language, for quick runs)

FLORES+ is gated: accept its terms on https://huggingface.co/datasets/openlanguagedata/flores_plus
and run `hf auth login` once before step 1.

## Reading the results

- **Routing frequency is not enough.** Step 4 masks the candidate experts and measures the
  relative perplexity change per language, next to a control that masks the same number of
  random experts in each layer. A real language expert hurts its own language much more than
  the random control, and hurts other languages much less.
- **Compare a language only with itself.** Absolute perplexity is not comparable across
  languages because of tokenization.
