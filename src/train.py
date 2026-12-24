import torch
import random
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import BertConfig, BertForMaskedLM, get_linear_schedule_with_warmup
import wandb
from masking import random_mask
from vocab import encode, load_texts, load_vocab



def build_model(vocab_size):
    config = BertConfig(
        vocab_size=vocab_size,         # kitne alag letters hain (40)
        hidden_size=256,               # har letter ke liye 256 numbers
        num_hidden_layers=4,           # 4 layers
        num_attention_heads=4,         # har layer 4 tarah se sentence dekhti hai
        intermediate_size=1024,        # layer ke andar ka bada hissa
        max_position_embeddings=256,   # max 256 letters ka sentence
        pad_token_id=0,                # [PAD] ka number
    )
    return BertForMaskedLM(config)     # khaali model, pretrained nahi

class SanskritDataset(Dataset):
    def __init__(self, texts, vocab, max_len=256):
        self.texts = texts
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)             # total kitne sentences

    def __getitem__(self, i):              # i number wala sentence do
        ids = encode(self.texts[i], self.vocab)[:self.max_len]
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
    vocab = load_vocab("data/processed/vocab.json")
    model = build_model(len(vocab))
    print("vocab size:", len(vocab))
    print("parameters:", model.num_parameters())
    texts = load_texts("data/processed/train_1M.jsonl")
    data = SanskritDataset(texts, vocab)
    inp, labels = data[0]
    print("sentences:", len(data))
    print("input :", inp[:20])
    print("labels:", labels[:20])
    loader = DataLoader(data, batch_size=32, shuffle=True, collate_fn=collate)
    max_steps = 20000
    wandb.init(project="sanskrit-restoration", name="baseline-1M",
               config={"max_steps": max_steps, "batch_size": 32, "lr": 5e-4, "masking": "random"})
    train(model, loader, max_steps=max_steps)

    val_texts = load_texts("data/processed/val.jsonl")
    val_texts = random.Random(42).sample(val_texts, 2000)   # har baar same 2000
    val_loader = DataLoader(SanskritDataset(val_texts, vocab), batch_size=32, collate_fn=collate)
    val_loss = evaluate(model, val_loader)
    print("val loss:", round(val_loss, 3))
    wandb.log({"val_loss": val_loss})
    model.save_pretrained("checkpoints/baseline_1M")
    wandb.finish()