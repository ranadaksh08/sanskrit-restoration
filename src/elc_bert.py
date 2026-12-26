import torch
from torch import nn
from transformers import BertConfig, BertForMaskedLM
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions


class LayerMix(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scores = nn.Parameter(torch.zeros(n))

    def forward(self, outputs):
        weights = torch.softmax(self.scores, dim=0)
        stacked = torch.stack(outputs)        # (n, batch, letters, 256)
        weights = weights.view(-1, 1, 1, 1)   # (n, 1, 1, 1)
        return (weights * stacked).sum(dim=0)


class ElcEncoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layer = layers                   # BERT ki wahi 4 layers
        self.mix = nn.ModuleList([LayerMix(i + 1) for i in range(len(layers))])

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        outputs = [hidden_states]             # shuru mein sirf embedding
        for layer, mix in zip(self.layer, self.mix):
            x = mix(outputs)                  # pichhle sab ka weighted sum
            outputs.append(layer(x, attention_mask))
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=outputs[-1])


class ElcBert(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        self.bert.encoder = ElcEncoder(self.bert.encoder.layer)


if __name__ == "__main__":
    config = BertConfig(vocab_size=40, hidden_size=256, num_hidden_layers=4,
                        num_attention_heads=4, intermediate_size=1024,
                        max_position_embeddings=256, pad_token_id=0)
    normal = BertForMaskedLM(config)
    elc = ElcBert(config)
    print("normal BERT:", sum(p.numel() for p in normal.parameters()))
    print("ELC-BERT:   ", sum(p.numel() for p in elc.parameters()))

    ids = torch.randint(3, 40, (2, 50))       # 2 nakli sentences, 50 letters
    out = elc(input_ids=ids, labels=ids)
    print(out.logits.shape, "loss", round(out.loss.item(), 2))