import json
import torch
from transformers import BertForMaskedLM
from elc_bert import ElcBert
from vocab import MASK, SPECIAL_TOKENS, encode, load_vocab


@torch.no_grad()
def beam_search(model, text, start, length, vocab, k=20):
    id_to_tok = {i: tok for tok, i in vocab.items()}
    ids = encode(text, vocab)
    ids[start:start + length] = [vocab[MASK]] * length      # poora gap chhupao

    beams = torch.tensor([ids], device=model.device)        # adhoore guesses
    scores = torch.zeros(1, device=model.device)            # har guess ka score
    for pos in range(start, start + length):
        logits = model(input_ids=beams).logits[:, pos]      # is jagah ke liye guess
        logits[:, :len(SPECIAL_TOKENS)] = -float("inf")     # [PAD], [MASK], [UNK] mana hai
        total = scores[:, None] + logits.log_softmax(-1)    # purana score + naya letter

        scores, best = total.flatten().topk(min(k, total.numel()))
        row = best // len(vocab)                            # kaunsa purana guess
        letter = best % len(vocab)                          # kaunsa naya letter
        beams = beams[row].clone()
        beams[:, pos] = letter

    gaps = beams[:, start:start + length].tolist()
    return ["".join(id_to_tok[i] for i in g) for g in gaps]  # best pehle


def edit_distance(a, b):                        # kitne letters badalne/jodne/hatane padenge
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1,              # hatao
                           cur[j - 1] + 1,           # jodo
                           prev[j - 1] + (x != y)))  # badlo
        prev = cur
    return prev[-1]


def cer(guess, answer):
    return edit_distance(guess, answer) / len(answer)


def report(name, group, results):
    n = len(results)
    avg_cer = sum(cer(guesses[0], ans) for guesses, ans in results) / n
    top = [sum(ans in guesses[:k] for guesses, ans in results) / n * 100 for k in (1, 5, 20)]
    print(f"{name:12s} {group:9s} CER {avg_cer:.3f}  top1 {top[0]:.1f}%  "
          f"top5 {top[1]:.1f}%  top20 {top[2]:.1f}%  gaps {n}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    vocab = load_vocab("data/processed/vocab.json")
    with open("data/processed/val_gaps.jsonl", encoding="utf-8") as f:
        gaps = [json.loads(line) for line in f]

    for name in ["baseline_1M_250k_s1", "baseline_1M_250k_s2", "mix_1M_250k_s1", "mix_1M_250k_s2", "mix40_1M_250k_s1", "mix40_1M_250k_s2"]:
        Model = ElcBert if name.startswith("elc") else BertForMaskedLM
        model = Model.from_pretrained(f"checkpoints/{name}").to(device).eval()
        groups = {"sab": [], "jod": [], "baaki": [], "1-3": [], "4-6": [], "7-10": []}
        for i, g in enumerate(gaps):
            guesses = beam_search(model, g["text"], g["start"], g["length"], vocab)
            result = (guesses, g["answer"])
            groups["sab"].append(result)
            groups["jod" if g["near_jod"] else "baaki"].append(result)
            n = g["length"]
            groups["1-3" if n <= 3 else "4-6" if n <= 6 else "7-10"].append(result)            
            if i < 3:
                print("  jawab:", g["answer"], "| guesses:", guesses[:5])
            if (i + 1) % 500 == 0:
                print("  ", i + 1, "gaps ho gaye")
        for group, results in groups.items():
            report(name, group, results)