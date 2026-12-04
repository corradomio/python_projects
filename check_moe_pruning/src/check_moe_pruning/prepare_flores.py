"""Step 1: export FLORES+ dev/devtest sentences to data/flores_<split>/<lang>.json.

FLORES+ is gated: accept its terms on the dataset page and run `hf auth login` first.
Sentences are sorted by `id`, so line i is the same sentence in every language.
"""

from __future__ import annotations

import argparse
import json
import pathlib

from datasets import load_dataset

from .common import DATA_DIR, DEFAULT_LANGS, split_csv

DATASET = "openlanguagedata/flores_plus"


def all_languages() -> list[str]:
    from datasets import get_dataset_config_names
    return [c for c in get_dataset_config_names(DATASET) if c != "default"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", help="comma-separated FLORES+ configs, or 'all' (default: a 13-language sample)")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    langs = all_languages() if args.langs == "all" else split_csv(args.langs, DEFAULT_LANGS)
    for lang in langs:
        ds = load_dataset(DATASET, lang)
        for split in ("dev", "devtest"):
            if split not in ds:
                print(f"{lang}: no {split} split, skipped")
                continue
            rows = sorted(ds[split], key=lambda r: r["id"])
            out = args.data_dir / f"flores_{split}"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{lang}.json").write_text(
                json.dumps([r["text"] for r in rows], ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"{lang}: dev={len(ds['dev']) if 'dev' in ds else 0} devtest={len(ds['devtest']) if 'devtest' in ds else 0}")


if __name__ == "__main__":
    main()
