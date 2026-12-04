from datasets import load_dataset
import json, pathlib

print("wiki_it")
wiki_it = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)

for lang in ['all_languages', 'ar', 'bg', 'de', 'el', 'en', 'es', 'fr', 'hi', 'ru', 'sw', 'th', 'tr', 'ur', 'vi', 'zh']:
    # xnli    = load_dataset("facebook/xnli", "it", split="test")            # 15 languages
    print("xnli", lang)
    xnli = load_dataset("facebook/xnli", lang, split="test")  # 15 languages

print("mgsm")
mgsm    = load_dataset("juletxara/mgsm", "es", split="test")           # 10 languages + en

print("xcopa")
xcopa   = load_dataset("cambridgeltl/xcopa", "it", split="test")

print("xstory_cloze")
xstory  = load_dataset("juletxara/xstory_cloze", "ru", split="eval")

print("paws-x")
pawsx   = load_dataset("google-research-datasets/paws-x", "fr", split="test")

print("flores_dev")
out = pathlib.Path("data/flores_dev"); out.mkdir(parents=True, exist_ok=True)

print("done")
