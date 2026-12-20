import json
from collections import Counter


PAD = "[PAD]"    # chhote sentence ko lamba karne ke liye bharai
MASK = "[MASK]"  # chhupaye hue letter ki jagah
UNK = "[UNK]"    # aisa letter jo vocab mein nahi hai

SPECIAL_TOKENS = [PAD, MASK, UNK]

ALLOWED = set("aāiīuūṛṝeokgcjñṭḍṇtdnpbmyrlvśṣshṃḥṅ' ")


def clean_text(text):
    text = text.replace("ṁ", "ṃ")
    text = "".join(ch for ch in text if ch in ALLOWED)
    return " ".join(text.split())   # hatane se bane double space theek

def load_texts(path):
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])
    return texts


def build_vocab(texts):
    chars = set()
    for t in texts:
        chars.update(clean_text(t))   
    tokens = SPECIAL_TOKENS + sorted(chars)
    return {tok: i for i, tok in enumerate(tokens)}

def char_counts(texts):
    c = Counter()
    for t in texts:
        c.update(t)
    return c

def encode(text, vocab):
    unk = vocab[UNK]
    return [vocab.get(ch, unk) for ch in clean_text(text)]


def decode(ids, vocab):
    id_to_tok = {i: tok for tok, i in vocab.items()}   # ulti dictionary: number -> letter
    return "".join(id_to_tok[i] for i in ids)

def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    texts = load_texts("data/processed/train.jsonl")
    vocab = build_vocab(texts)
    print("vocab size:", len(vocab))
    counts = char_counts(texts)
    s = texts[0]
    ids = encode(s, vocab)
    print("text   :", s)
    print("ids    :", ids[:20])
    print("decode :", decode(ids, vocab))
    print("same?  :", decode(ids, vocab) == clean_text(s))

    save_vocab(vocab, "data/processed/vocab.json")
    loaded = load_vocab("data/processed/vocab.json")
    print("saved & loaded same?:", loaded == vocab)