import json

import torch
from transformers import BertForMaskedLM

from masking import clean_junctions               # also lets us import from data/
from data.prepare import surface_positions
from restore import beam_search, report
from vocab import clean_text, load_vocab

VOWELS = set("aāiīuūṛṝeo")                        # ai and au also start with a


def word_pairs(sent):                             # (left word, right word) for every junction
    pairs = []
    mwt_by_form = {m["form"]: m for m in sent["mwt"]}
    for chunk, _ in surface_positions(sent["text"]):
        if chunk in mwt_by_form:
            m = mwt_by_form[chunk]
            i, j = m["start"] - 1, m["end"]
            subs = [u or w for u, w in zip(sent["unsandhied"][i:j], sent["words"][i:j])]
            pairs += list(zip(subs, subs[1:]))
    return pairs


def sandhi_type(left, right):
    left, right = clean_text(left), clean_text(right)
    if not left or not right:
        return "plain"
    if left[-1] in "ḥsr":                         # tatas and punar behave like tataḥ, punaḥ
        return "visarga"
    if left[-1] not in VOWELS:
        return "consonant"
    return "vowel" if right[0] in VOWELS else "plain"


def gap_type(gap, sent):
    start, end = gap["start"], gap["start"] + gap["length"]
    junctions, pairs = clean_junctions(sent), word_pairs(sent)
    if len(junctions) != len(pairs):
        return "unclear"
    types = {sandhi_type(*p) for j, p in zip(junctions, pairs)
             if start <= j + 1 and j < end}       # same rule as near_jod in damage.py
    return types.pop() if len(types) == 1 else "mixed"


if __name__ == "__main__":
    with open("data/processed/val.jsonl", encoding="utf-8") as f:
        sents = [json.loads(line) for line in f]
    by_text = {clean_text(s["text"])[:256]: s for s in sents}
    with open("data/processed/val_gaps.jsonl", encoding="utf-8") as f:
        gaps = [json.loads(line) for line in f]
    gaps = [g for g in gaps if g["near_jod"]]     # junction gaps only

    lengths = {}
    for g in gaps:
        g["type"] = gap_type(g, by_text[g["text"]])
        lengths.setdefault(g["type"], []).append(g["length"])
    for t, ls in lengths.items():
        print(f"{t:10s} gaps {len(ls):4d}  average length {sum(ls) / len(ls):.1f}")

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    vocab = load_vocab("data/processed/vocab.json")
    for name in ["baseline_1M_250k", "sandhi40_1M_250k", "mix_1M_250k", "mix40_1M_250k"]:
        model = BertForMaskedLM.from_pretrained(f"checkpoints/{name}").to(device).eval()
        groups = {t: [] for t in ["vowel", "visarga", "consonant", "plain", "mixed", "unclear"]}
        for g in gaps:
            guesses = beam_search(model, g["text"], g["start"], g["length"], vocab)
            groups[g["type"]].append((guesses, g["answer"]))
        for t, results in groups.items():
            if results:
                report(name, t, results)