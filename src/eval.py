import random
import torch
import torch.nn.functional as F
from transformers import BertForMaskedLM
from elc_bert import ElcBert
from masking import clean_junctions, random_mask, sandhi_mask
from train import collate, load_sents
from vocab import MASK, encode, load_vocab


def make_tests(sents, vocab, window=2, max_len=256):
    random.seed(42)                        # har baar same masks
    mask_id = vocab[MASK]
    tests = {"random": [], "random_jod": [], "sandhi": []}
    for i, sent in enumerate(sents):
        ids = encode(sent["text"], vocab)[:max_len]
        jod = clean_junctions(sent)
        near = {k for j in jod for k in range(j - window, j + window + 1)}

        inp, _ = random_mask(ids, vocab, seed=i)
        hidden = [k for k in range(len(ids)) if inp[k] == mask_id]
        tests["random"].append((inp, ids, hidden))
        tests["random_jod"].append((inp, ids, [k for k in hidden if k in near]))

        inp, _ = sandhi_mask(ids, jod, mask_id, len(vocab))
        hidden = [k for k in range(len(ids)) if inp[k] == mask_id]
        tests["sandhi"].append((inp, ids, hidden))
    return tests


@torch.no_grad()
def score(model, items, batch_size=32):
    model.eval()
    loss, correct, total = 0, 0, 0
    for b in range(0, len(items), batch_size):
        pairs = []
        for inp, ids, hidden in items[b:b + batch_size]:
            labels = [-100] * len(ids)
            for k in hidden:
                labels[k] = ids[k]         # sirf chhupe letters ke marks
            pairs.append((torch.tensor(inp), torch.tensor(labels)))
        batch = {k: v.to(model.device) for k, v in collate(pairs).items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits
        keep = labels != -100
        loss += F.cross_entropy(logits[keep], labels[keep], reduction="sum").item()
        correct += (logits[keep].argmax(-1) == labels[keep]).sum().item()
        total += keep.sum().item()
    return loss / total, correct / total * 100, total


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    vocab = load_vocab("data/processed/vocab.json")
    sents = load_sents("data/processed/val.jsonl")
    sents = random.Random(42).sample(sents, 2000)
    tests = make_tests(sents, vocab)

    for name in ["baseline_1M_250k_s1", "baseline_1M_250k_s2", "mix_1M_250k_s1", "mix_1M_250k_s2", "mix40_1M_250k_s1", "mix40_1M_250k_s2"]:
        Model = ElcBert if name.startswith("elc") else BertForMaskedLM
        model = Model.from_pretrained(f"checkpoints/{name}").to(device).eval()
        for test, items in tests.items():
            loss, acc, n = score(model, items)
            print(f"{name:12s} {test:11s} loss {loss:.3f}  sahi {acc:.1f}%  letters {n}")