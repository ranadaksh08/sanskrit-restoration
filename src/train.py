import torch
import random
import json
import sys
from elc_bert import ElcBert
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import BertConfig, BertForMaskedLM, get_linear_schedule_with_warmup
import wandb
from masking import random_mask, clean_junctions, sandhi_mask, boundary_positions, boundary_mask, chunk_mask
from vocab import encode, load_texts, load_vocab



def build_model(vocab_size, arch="bert", layers=4):
    config = BertConfig(
        vocab_size=vocab_size,         # kitne alag letters hain (40)
        hidden_size=256,               # har letter ke liye 256 numbers
        num_hidden_layers=layers,      # 4 ya 8 layers
        num_attention_heads=4,         # har layer 4 tarah se sentence dekhti hai
        intermediate_size=1024,        # layer ke andar ka bada hissa
        max_position_embeddings=256,   # max 256 letters ka sentence
        pad_token_id=0,                # [PAD] ka number
    )
    if arch == "elc":
        return ElcBert(config)
    return BertForMaskedLM(config)     # khaali model, pretrained nahi

def load_sents(path):                      # poora sentence, junctions ke liye
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class SanskritDataset(Dataset):
    def __init__(self, sents, vocab, masking="random", max_len=256):
        self.sents = sents
        self.vocab = vocab
        self.masking = masking             # "random" ya "sandhi"
        self.max_len = max_len

    def __len__(self):
        return len(self.sents)

    def __getitem__(self, i):
        sent = self.sents[i]
        ids = encode(sent["text"], self.vocab)[:self.max_len]
        masking = self.masking
        if masking == "mix":                   # aadhe bikhre, aadhe tukde
            masking = random.choice(["random", "chunk"])
        elif masking == "mix40":               # wahi, par 40% jod pe
            masking = random.choice(["sandhi40", "chunk40"])

        mask_id, size = self.vocab["[MASK]"], len(self.vocab)
        if masking == "sandhi":
            inp, labels = sandhi_mask(ids, clean_junctions(sent), mask_id, size)
        elif masking == "sandhi40":            # 40% jod pe, 60% random
            inp, labels = sandhi_mask(ids, clean_junctions(sent), mask_id, size,
                                      sandhi_ratio=0.4)
        elif masking == "boundary":
            inp, labels = boundary_mask(ids, boundary_positions(sent), mask_id, size)
        elif masking in ("chunk", "chunk40"):  # poora tukda chhupao
            ratio = 0.4 if masking == "chunk40" else 0.0
            inp, labels = chunk_mask(ids, clean_junctions(sent), mask_id, size,
                                     sandhi_ratio=ratio)
        else:
            inp, labels = random_mask(ids, self.vocab)
        return torch.tensor(inp), torch.tensor(labels)

def collate(batch):
        inputs = [inp for inp, _ in batch]
        labels = [lab for _, lab in batch]
        inputs = pad_sequence(inputs, batch_first=True, padding_value=0)      # 0 = [PAD]
        labels = pad_sequence(labels, batch_first=True, padding_value=-100)   # PAD pe marks nahi
        return {
            "input_ids": inputs,
            "attention_mask": (inputs != 0).long(),   # 1 = asli letter, 0 = PAD
            "labels": labels,
    }

def train(model, loader, max_steps, lr=5e-4):
    if torch.cuda.is_available():
        device = "cuda"                     # Kaggle GPU
    elif torch.backends.mps.is_available():
        device = "mps"                      # Mac GPU
    else:
        device = "cpu"
    print("device:", device)

    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, max_steps // 10, max_steps)

    step = 0
    while step < max_steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss      # 1. guess karo, galti naapo
            optimizer.zero_grad()           # 2. purana hisaab saaf karo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 100 == 0:
                print("step", step, "loss", round(loss.item(), 3))
                wandb.log({"train_loss": loss.item()}, step=step)
            if step >= max_steps:
                break


@torch.no_grad()                        # sirf naapna hai, seekhna nahi
def evaluate(model, loader):
    model.eval()
    total = 0
    for batch in loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        total += model(**batch).loss.item()
    model.train()
    return total / len(loader)          # average loss

if __name__ == "__main__":
    masking = sys.argv[1] if len(sys.argv) > 1 else "random"
    assert masking in ("random", "sandhi", "sandhi40", "boundary", "chunk", "chunk40", "mix", "mix40")
    name = "baseline" if masking == "random" else masking
    arch = sys.argv[3] if len(sys.argv) > 3 else "bert"
    assert arch in ("bert", "elc")
    if arch == "elc":
        name = "elc_" + name
    print("masking:", masking, "arch:", arch)
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    random.seed(seed)              # masking isse chalti hai
    torch.manual_seed(seed)        # model ke shuruaati numbers aur data ka order
    print("seed:", seed)
    size = sys.argv[5] if len(sys.argv) > 5 else "1M"
    print("size:", size)
    layers = int(sys.argv[6]) if len(sys.argv) > 6 else 4      # NEW
    vocab = load_vocab("data/processed/vocab.json")
    model = build_model(len(vocab), arch, layers)              # CHANGED
    print("layers:", layers, "parameters:", model.num_parameters())   # NEW
    sents = load_sents(f"data/processed/train_{size}.jsonl")
    print("sentences:", len(sents))
    loader = DataLoader(SanskritDataset(sents, vocab, masking), batch_size=32,
                        shuffle=True, collate_fn=collate)

    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    run_name = f"{name}_{size}" if max_steps == 20000 else f"{name}_{size}_{max_steps // 1000}k"
    if seed != 0:
        run_name += f"_s{seed}"
    if layers != 4:                                            # NEW
        run_name += f"_L{layers}"                              # NEW
    wandb.init(project="sanskrit-restoration", name=run_name,
            config={"max_steps": max_steps, "batch_size": 32, "lr": 5e-4, "masking": masking, "arch": arch, "seed": seed, "layers": layers})
    train(model, loader, max_steps=max_steps)

    val_sents = load_sents("data/processed/val.jsonl")
    val_sents = random.Random(42).sample(val_sents, 2000)   # har baar same 2000
    for m in ["random", "sandhi"]:                          # dono tarah ka test
        val_loader = DataLoader(SanskritDataset(val_sents, vocab, m), batch_size=32, collate_fn=collate)
        val_loss = evaluate(model, val_loader)
        print("val loss", m, ":", round(val_loss, 3))
        wandb.log({f"val_loss_{m}": val_loss})
    model.save_pretrained(f"checkpoints/{run_name}")
    wandb.finish()