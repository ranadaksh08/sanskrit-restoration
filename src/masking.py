import random
import sys, os
import json
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from data.prepare import find_junctions

from vocab import MASK, SPECIAL_TOKENS, clean_text, encode

def clean_junctions(sent):
    result = []
    for j in find_junctions(sent):
        before = clean_text(sent["text"][:j + 1])   # junction tak ka clean text
        if before:
            result.append(len(before) - 1)          # uska aakhri letter
    return result

def random_mask(ids, vocab, rate=0.15, seed=None):
    rng = random.Random(seed)
    mask_id = vocab[MASK]
    letter_ids = [i for tok, i in vocab.items() if tok not in SPECIAL_TOKENS]

    inp = list(ids)
    labels = [-100] * len(ids)
    for pos in range(len(ids)):
        if rng.random() < rate:
            labels[pos] = ids[pos]          # answer key mein asli letter
            r = rng.random()
            if r < 0.8:
                inp[pos] = mask_id          # 80%: [MASK]
            elif r < 0.9:
                inp[pos] = rng.choice(letter_ids)  # 10%: random letter
            # baaki 10%: waisa hi
    return inp, labels

def sandhi_mask(token_ids, junctions, mask_id, vocab_size,
                prob=0.15, sandhi_ratio=0.7, window=2):
    n = len(token_ids)
    num_mask = max(1, int(prob * n))

    # jod ke aas-paas wali positions (candidates)
    near = set()
    for j in junctions:
        for k in range(j - window, j + window + 1):
            if 0 <= k < n:
                near.add(k)
    near = list(near)

    # kitne sandhi se, kitne random se
    num_sandhi = min(int(sandhi_ratio * num_mask), len(near))
    chosen = set(random.sample(near, num_sandhi))

    rest = [i for i in range(n) if i not in chosen]
    chosen |= set(random.sample(rest, min(num_mask - num_sandhi, len(rest))))

    masked = list(token_ids)
    labels = [-100] * n          # -100 = loss mat lagao
    for i in chosen:
        labels[i] = token_ids[i]  # asli letter yaad rakho
        r = random.random()
        if r < 0.8:
            masked[i] = mask_id                       # 80%: [MASK]
        elif r < 0.9:
            masked[i] = random.randrange(3, vocab_size)  # 10%: random letter
        # 10%: waisa hi chhod do

    return masked, labels

def boundary_positions(sent, window=2):
    text = clean_text(sent["text"])
    jod = clean_junctions(sent)
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    # jod ke paas wale spaces hatao, taaki dono ke ilaake alag rahen
    return [s for s in spaces if all(abs(s - j) > 2 * window for j in jod)]


def boundary_mask(token_ids, boundaries, mask_id, vocab_size):
    # masking bilkul sandhi_mask jaisi, bas jagah alag
    return sandhi_mask(token_ids, boundaries, mask_id, vocab_size)

def chunk_mask(token_ids, junctions, mask_id, vocab_size,
               prob=0.15, sandhi_ratio=0.0, max_gap=10):
    n = len(token_ids)
    masked = list(token_ids)
    labels = [-100] * n                    # -100 = loss mat lagao
    junctions = [j for j in junctions if j < n]

    # kitne tukde: average tukda 5.5 letters ka hai (1 se 10)
    x = prob * n / ((1 + max_gap) / 2)
    num_chunks = int(x) + (random.random() < x - int(x))

    for _ in range(num_chunks):
        length = min(random.randint(1, max_gap), n)
        if junctions and random.random() < sandhi_ratio:
            j = random.choice(junctions)   # tukda is jod ko chhuega
            start = random.randint(j - length + 1, j + 1)
        else:
            start = random.randint(0, n - length)   # kahin bhi
        start = max(0, min(start, n - length))      # sentence ke andar rakho

        r = random.random()                # faisla poore tukde ka ek saath
        for i in range(start, start + length):
            labels[i] = token_ids[i]       # asli letter yaad rakho
            if r < 0.8:
                masked[i] = mask_id                          # 80%: [MASK]
            elif r < 0.9:
                masked[i] = random.randrange(3, vocab_size)  # 10%: random letter
            else:
                masked[i] = token_ids[i]                     # 10%: waisa hi
    return masked, labels

if __name__ == "__main__":
    from vocab import load_vocab, encode, decode

    vocab = load_vocab("data/processed/vocab.json")
    text = "bhagavāñśrāvastyāṃ viharati sma jetavane"
    ids = encode(text, vocab)
    inp, labels = random_mask(ids, vocab, seed=1)
    print("original:", text)
    print("masked  :", decode(inp, vocab).replace(MASK, "_"))
    print("hidden  :", sum(l != -100 for l in labels), "of", len(ids))


    total, shifted = 0, 0
    with open("data/processed/train_1M.jsonl", encoding="utf-8") as f:
        for line in f:
            sent = json.loads(line)
            old, new = find_junctions(sent), clean_junctions(sent)
            total += len(old)
            shifted += sum(a != b for a, b in zip(old, new))
    print("total junctions:", total)
    print("khiske hue:", shifted)