# Restoring Damaged Sanskrit Texts with Data-Efficient Language Models

DSG BYOP project (Open Track)

## About

Small character-level language models that fill in missing letters in damaged Sanskrit text.
I use ideas from the **BabyLM Challenge** (training on small data) and test them on the **Digital Corpus of Sanskrit** (DCS), which is only ~5.5M words.

I compare three models:

1. A standard BERT-style model (baseline)
2. ELC-BERT (BabyLM 2023 winner) with normal random masking
3. ELC-BERT with **sandhi-aware masking**: my idea, where more of the hidden letters are at sandhi junctions (where two words join and the sounds change, e.g. atha + ataḥ → athātaḥ)

## Folder structure

```
sanskrit-restoration/
├── data/
│   └── prepare.py      # parse DCS: raw text + junctions, splits, subsets
├── src/
│   ├── masking.py      # random / sandhi-aware / word-boundary masking (15%)
│   ├── damage.py       # hide 1-10 chars, save fixed test set
│   ├── train.py        # training loop, checkpoints, W&B logging
│   ├── eval.py         # CER, Top-1/5/20, junction accuracy
│   └── vocab.py
├── configs/            # model sizes and run settings
├── notebooks/          # exploration and Kaggle runs
├── app/                # Gradio demo (week 4)
└── README.md
```

## Flow

DCS files -> `prepare.py` -> clean splits + junctions -> `masking.py` during training (`train.py`) -> trained models -> `damage.py` test set -> `eval.py` -> results table and plots -> demo

## Status 

- [ ] Week 1: data pipeline, masking, damage generator, baseline structure
- [ ] Week 2: trained baseline, ELC-BERT running, first sandhi vs random ablation (mid-eval)
- [ ] Week 3: word-boundary control, 3 seeds, 2.5M and full-data runs
- [ ] Week 4: error analysis, plots, Gradio demo, final report

## Data

[Digital Corpus of Sanskrit](https://github.com/OliverHellwig/sanskrit) (CC BY 4.0), CoNLL-U files in IAST.
