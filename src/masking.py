import random

from vocab import MASK, SPECIAL_TOKENS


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


if __name__ == "__main__":
    from vocab import load_vocab, encode, decode

    vocab = load_vocab("data/processed/vocab.json")
    text = "bhagavāñśrāvastyāṃ viharati sma jetavane"
    ids = encode(text, vocab)
    inp, labels = random_mask(ids, vocab, seed=1)
    print("original:", text)
    print("masked  :", decode(inp, vocab).replace(MASK, "_"))
    print("hidden  :", sum(l != -100 for l in labels), "of", len(ids))