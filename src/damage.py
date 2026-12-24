import json
import random

from masking import clean_junctions
from vocab import clean_text


def make_gap(sent, rng, max_len=256, max_gap=10):
    text = clean_text(sent["text"])[:max_len]
    length = rng.randint(1, max_gap)                 # kitne letters gayab
    start = rng.randint(0, len(text) - length)       # kahan se gayab
    end = start + length

    # jod = letter j aur j+1 ke beech. Gap inme se kisi ko chhue toh True
    near_jod = any(start <= j + 1 and j < end for j in clean_junctions(sent))

    return {
        "text": text,
        "start": start,
        "length": length,
        "answer": text[start:end],
        "near_jod": near_jod,
    }


def show(gap):                                       # toota hua text dikhao
    end = gap["start"] + gap["length"]
    return gap["text"][:gap["start"]] + "_" * gap["length"] + gap["text"][end:]


def make_gaps(path, n=2000, min_len=20, seed=42):
    rng = random.Random(seed)                        # har baar same gaps
    with open(path, encoding="utf-8") as f:
        sents = [json.loads(line) for line in f]
    sents = [s for s in sents if len(clean_text(s["text"])) >= min_len]
    return [make_gap(s, rng) for s in rng.sample(sents, n)]


if __name__ == "__main__":
    for split in ["val", "test"]:
        gaps = make_gaps(f"data/processed/{split}.jsonl")
        with open(f"data/processed/{split}_gaps.jsonl", "w", encoding="utf-8") as f:
            for g in gaps:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        print(split, "gaps:", len(gaps), " jod wale:", sum(g["near_jod"] for g in gaps))

        if split == "val":
            for g in gaps[:3]:
                print("  toota:", show(g))
                print("  jawab:", g["answer"])