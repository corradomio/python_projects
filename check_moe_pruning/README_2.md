Almost everything is on the Hugging Face Hub, and you can load it with the `datasets` library. I checked these IDs, config names and splits against the Hub today.

## 1. Setup (one time)

```powershell
pip install -U datasets huggingface_hub
```

```powershell
hf auth login
```

Logging in is needed only for **gated** datasets. On older versions of `huggingface_hub` the command is `huggingface-cli login`.

Optionally, keep the cache on a drive with space; FineWeb-2 and Wikipedia are large:

```powershell
setx HF_HOME "D:\hf_cache"
```

**Gated datasets:** FLORES+ (`openlanguagedata/flores_plus`), CulturaX and The Stack. For each, open its page on huggingface.co while logged in and click **"Agree / Access repository"** once. Access is granted automatically, and after that the code works with your token.

## 2. FLORES+ (routing statistics and ablation perplexity)

Use `openlanguagedata/flores_plus`. The old `facebook/flores` relies on a loading script, which recent `datasets` versions no longer run. Each language is a config (`eng_Latn`, `rus_Cyrl`, …) with `dev` and `devtest` splits. The sentence is in the `text` column, and the `id` column aligns sentences across languages.

```python
from datasets import load_dataset

LANGS = ["eng_Latn", "spa_Latn", "por_Latn", "ita_Latn", "rus_Cyrl", "ukr_Cyrl",
         "zho_Hans", "arb_Arab", "hin_Deva", "swh_Latn", "yor_Latn"]

flores = {
    lang: load_dataset("openlanguagedata/flores_plus", lang)   # DatasetDict: dev / devtest
    for lang in LANGS
}
dev_texts  = {l: d["dev"]["text"]     for l, d in flores.items()}   # for routing statistics
test_texts = {l: d["devtest"]["text"] for l, d in flores.items()}   # held out, for ablation perplexity
```

`load_dataset("openlanguagedata/flores_plus", split="dev")` loads all 200+ languages at once. You can then filter on the `iso_639_3` and `iso_15924` columns.

## 3. Belebele (downstream check, same language codes as FLORES)

```python
bele = load_dataset("facebook/belebele", "ita_Latn", split="test")
# columns: flores_passage, question, mc_answer1..4, correct_answer_num
```

## 4. Monolingual web text: FineWeb-2 (stream it, don't download it all)

FineWeb-2 is terabytes in size, so stream it and take a sample:

```python
from itertools import islice

def sample_fineweb(lang, n=2000):
    ds = load_dataset("HuggingFaceFW/fineweb-2", lang, split="train", streaming=True)
    return [r["text"] for r in islice(ds, n)]

ita_web = sample_fineweb("ita_Latn")
```

English is **not** in FineWeb-2, which covers non-English languages only. For English, use `HuggingFaceFW/fineweb` (with `name="sample-10BT"`, streamed).

## 5. Wikipedia

```python
wiki_it = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)
```

## 6. Task benchmarks

```python
xnli    = load_dataset("facebook/xnli", "it", split="test")            # 15 languages
mgsm    = load_dataset("juletxara/mgsm", "es", split="test")           # 10 languages + en
xcopa   = load_dataset("cambridgeltl/xcopa", "it", split="test")
xstory  = load_dataset("juletxara/xstory_cloze", "ru", split="eval")
pawsx   = load_dataset("google-research-datasets/paws-x", "fr", split="test")
```

These use 2-letter codes (`it`, `fr`), not FLORES codes. If loading fails with a "dataset scripts are no longer supported" error, add `revision="refs/convert/parquet"`.

## 7. Saving locally for offline or repeated runs

Caching happens automatically under `HF_HOME`. To freeze a sample next to your project:

```python
import json, pathlib
out = pathlib.Path("data/flores_dev"); out.mkdir(parents=True, exist_ok=True)
for lang, texts in dev_texts.items():
    (out / f"{lang}.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
```

To download raw files without `datasets`:

```powershell
hf download openlanguagedata/flores_plus --repo-type dataset --include "dev/*" "devtest/*" --local-dir data/flores_plus
```

A few notes:
- **FLORES+ size:** about 1,000 dev sentences per language, which is roughly 25–40k tokens. That's enough for frequency statistics, but use FineWeb-2 samples (say 2,000 documents) if you want tighter confidence intervals for low-resource languages.
- **Check row order:** the FLORES+ files are aligned by `id`. Before comparing languages sentence by sentence, sort by `id`.
- **MADLAD-400:** I couldn't reach its Hub API entry, so I've left it out. FineWeb-2 covers the same need.
- **Datasets I didn't test:** I checked the IDs, configs and splits, but I didn't download or load anything.