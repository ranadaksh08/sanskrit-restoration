import glob
import os
import json
import random

from conllu import parse_incr


def read_conllu(path):
    sentences = []
    with open(path, encoding="utf-8") as f:
        for tokenlist in parse_incr(f):
            words, unsandhied = [], []
            mwt = []
            for tok in tokenlist:
                if not isinstance(tok["id"], int):
                    mwt.append({
                        "start": tok["id"][0],
                        "end": tok["id"][2],
                        "form": tok["form"]
                    })
                    continue
                words.append(tok["form"])
                misc = tok["misc"] or {}
                unsandhied.append(misc.get("Unsandhied", tok["form"]))
            sentences.append({
                "text": tokenlist.metadata.get("text", ""),
                "words": words,
                "unsandhied": unsandhied,
                "mwt": mwt
            })
    return sentences


def surface_positions(text):
    result = []
    pos = 0
    for s in text.split():
        result.append((s, pos))
        pos += len(s) + 1
    return result


def find_junctions(sent):
    junctions = []
    mwt_by_form = {m["form"]: m for m in sent["mwt"]}
    for tukda, pos in surface_positions(sent["text"]):
        if tukda in mwt_by_form:
            m = mwt_by_form[tukda]
            subs = sent["words"][m["start"] - 1 : m["end"]]
            offset = 0
            for sub in subs[:-1]:
                offset += len(sub)
                junctions.append(pos + offset - 1)
    return junctions


def read_all(root):
    files = glob.glob(os.path.join(root, "*", "*.conllu"))
    print("files:", len(files))
    all_sents = []
    for path in files:
        granth = os.path.basename(os.path.dirname(path))
        for sent in read_conllu(path):
            sent["granth"] = granth
            all_sents.append(sent)
    return all_sents


def remove_duplicates(sents):
    seen = set()
    unique = []
    for sent in sents:
        if sent["text"] in seen:
            continue
        seen.add(sent["text"])
        unique.append(sent)
    return unique


def granth_stats(sentences):
    stats = {}
    for sent in sentences:
        g = sent["granth"]
        s = stats.setdefault(g, {"words": 0, "changed": 0, "sents": 0, "mwt_sents": 0})
        s["sents"] += 1
        if sent["mwt"]:
            s["mwt_sents"] += 1
        for w, u in zip(sent["words"], sent["unsandhied"]):
            s["words"] += 1
            if w != u:
                s["changed"] += 1
    return stats


def granth_percentages(stats):
    rows = []
    for granth, s in stats.items():
        if s["words"] == 0 or s["sents"] == 0:
            continue
        changed_pct = s["changed"] / s["words"] * 100
        mwt_pct = s["mwt_sents"] / s["sents"] * 100
        rows.append((granth, changed_pct, mwt_pct, s["words"]))
    rows.sort(key=lambda x: x[2])
    return rows

def remove_vedic(sents, rows, cutoff=50):
    bad = set()
    for granth, ch, mw, w in rows:
        if mw < cutoff:
            bad.add(granth)
    print("granth hataye:", len(bad))
    kept = [s for s in sents if s["granth"] not in bad]
    return kept


def split_by_granth(sents, seed=42):
    granths = sorted(set(s["granth"] for s in sents))
    random.Random(seed).shuffle(granths)  # seed se har baar same split

    total = len(sents)
    count = {}
    for s in sents:
        count[s["granth"]] = count.get(s["granth"], 0) + 1

    test_g, val_g = set(), set()
    test_n, val_n = 0, 0
    for g in granths:
        if test_n < total * 0.10:
            test_g.add(g)
            test_n += count[g]
        elif val_n < total * 0.10:
            val_g.add(g)
            val_n += count[g]

    train, val, test = [], [], []
    for s in sents:
        if s["granth"] in test_g:
            test.append(s)
        elif s["granth"] in val_g:
            val.append(s)
        else:
            train.append(s)
    return train, val, test
    


def save_jsonl(sents, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sents:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

def make_subset(train, max_words, seed=42):
    shuffled = train[:]
    random.Random(seed).shuffle(shuffled)
    subset, n = [], 0
    for s in shuffled:
        if n >= max_words:
            break
        subset.append(s)
        n += len(s["words"])
    return subset


if __name__ == "__main__":
    root = "data/raw/sanskrit/dcs/data/conllu/files"
    sents = read_all(root)
    print("total:", len(sents))
    sents = remove_duplicates(sents)
    print("unique:", len(sents))

    stats = granth_stats(sents)
    rows = granth_percentages(stats)
    for granth, ch, mw, w in rows[30:50]:
        print(f"{granth:40s} changed={ch:5.1f}%  mwt={mw:5.1f}%  words={w}")
    sents = remove_vedic(sents, rows)
    print("classical bache:", len(sents))
    train, val, test = split_by_granth(sents)
    print("train:", len(train), "val:", len(val), "test:", len(test))
    save_jsonl(train, "data/processed/train.jsonl")
    save_jsonl(val, "data/processed/val.jsonl")
    save_jsonl(test, "data/processed/test.jsonl")

    for size in [1_000_000, 2_500_000]:
        sub = make_subset(train, size)
        print(size, "subset:", len(sub), "sentences")
        save_jsonl(sub, f"data/processed/train_{size // 1_000_000 if size % 1_000_000 == 0 else size / 1_000_000}M.jsonl")