# CARE: A Framework for Correcting Numerical Hallucinations in LLM-Generated Financial Texts

Official implementation of **CARE** (IEEE CAI 2025). [[Paper]](https://doi.org/10.1109/CAI64502.2025.00018)

> Jian Kim and Woohwan Jung
> Department of Applied Artificial Intelligence, Hanyang University

LLMs are widely used to write financial texts from filings, but they often get the numbers wrong. For example, they may report a net loss of *$11.1 million* when the 10-Q says *12,577 (in thousands)*. **CARE** fixes these **numerical hallucinations** by replacing only the wrong numbers with the correct values from the source document. The rest of the generated text stays as it is. Methods such as Self-Refine or CoVe rewrite the whole text instead.

## Overview

CARE has two modules:

1. **Number Matching Module.** A LongT5 encoder reads `[source filing] </s> [generated article]`. Each number span is represented by the mean of its token embeddings. For each number in the article, the module scores every candidate number in the filing, plus a special *no answer* candidate, by inner product. It then picks the candidate with the highest softmax probability.
2. **Number Formatting Module.** This module finds the filing's unit (e.g. *in thousands*, `단위: 백만원`) and applies it to the matched number. It then converts the result to the number format the article uses (`1.3 million`, `5.3B`, `750K`, `22억 5000만`, dates, quarters, …). If the formatted value differs from the article's number, CARE treats it as a hallucination and replaces it.

<img width="1543" height="677" alt="overall care framework" src="https://github.com/user-attachments/assets/59360888-72cf-4224-b7e4-f6c8b18eca32" />


### Semi-supervised training

Number-matching labels are costly to make: annotators need financial knowledge and must cross-check two documents. CARE therefore trains in three steps:

| Step | Mode | Data |
|---|---|---|
| 1 | `teacher` | Train on the small strongly labeled set, then pseudo-label the unlabeled set (weak labels) |
| 2 | `student` | Train on strong + weak labels (`weak_ratio` × the number of strong samples) |
| 3 | `final` | Fine-tune the student on strong labels only |

## Repository Structure

```
.
├── preprocess.py             # Build training inputs (train/valid) from labeled raw data
├── non_label_preprocess.py   # Build inputs for the unlabeled data (train_weak)
├── weakly_labeling.py        # Pseudo-label unlabeled data with the teacher model
├── train.py                  # Train teacher / student / final model (DDP)
├── correction.py             # Correct numbers in generated articles on the test set
├── evaluation.py             # Precision / Recall / F1 before and after correction
├── model.py                  # NumberClassifier (LongT5 encoder + span matching)
├── dataset.py                # Dataset and collate function
├── utils.py                  # Number span extraction (EN: spaCy, KO: KoNLPy Kkma + regex)
├── num_convert.py            # Number formatting module (EN / KO)
└── requirements.txt
```

## Installation

```bash
conda create -n care python=3.10 -y
conda activate care

pip install torch

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Supported backbones (`--model_name`)

| Name | Hugging Face checkpoint |
|---|---|
| `longt5` | `google/long-t5-local-base` |
| `multi-longt5` (default) | `agemagician/mlong-t5-tglobal-base` |
| `ko-longt5` | `KETI-AIR/long-ke-t5-base` |

## Data

We collected filings from **EDGAR** (US, `filings`) and **DART** (Korea, `ko-filings`). We used GPT-3.5 Turbo to write news-style articles from them. Annotators blanked out each number in an article and filled it in from the original filing. If the filing had no matching number, they marked it *No answer*.

Place the raw data as follows:

```
data/raw/
├── SEC/                      # --task filings
│   ├── train.json            # strongly labeled
│   ├── valid.json
│   ├── train_weak.json       # unlabeled
│   └── test.json
└── DART/                     # --task ko-filings
    └── (same files)
```

Each file is a JSON list of samples:

```jsonc
{
  "num_index": 0,                    // index
  "company": "AAA Corp.",            // company name
  "filing_date": "2023-08-02",       // filing date of the source document
  "filing_content": "… source filing text …",
  "generated_article": "… LLM-generated article …",
  "article_numbers": [
    {
      "number": "$11.1 million",     // number string as it appears in the article
      "span": [123, 136],            // character span in the article
      "label": "12,577",             // matching number string in the filing (or "no answer"/"답없음")
      "hallucination": "Yes",        // "Yes" / "No"
      "need_calculation": "No",      // SEC only; numbers requiring calculation are excluded
      "gold_label": "$12.6 million"  // test only: correct number in article format, used for evaluation
    },
    ...
  ]
}
```

For `train_weak.json`, each item in `article_numbers` only needs `number` and `span`. `label` and `label_class` are filled in by `weakly_labeling.py`.

## Usage

All examples use the English dataset. Use `--task ko-filings` for Korean.

### 1. Preprocess labeled data

```bash
python preprocess.py --task filings --model_name multi-longt5
# -> data/filings/multi-longt5/{train,valid}.json
```

### 2. Train the teacher model

```bash
python train.py --task filings --model_name multi-longt5 --mode teacher --version 1 \
    --epochs 30 --batch_size 1 --lr 3e-5
```

### 3. Preprocess unlabeled data and generate weak labels

```bash
python non_label_preprocess.py --task filings --model_name multi-longt5
# -> data/filings/multi-longt5/train_weak.json

python weakly_labeling.py --task filings --model_name multi-longt5 --version 1 \
    [--threshold 0.9]
# overwrites train_weak.json with teacher predictions
```

`--threshold` (optional): a prediction whose top softmax probability is below this value is not given a confident label.

### 4. Train the student model (strong + weak)

```bash
python train.py --task filings --model_name multi-longt5 --mode student --version 1 \
    --weak_ratio 10.0 --epochs 30
```

`--weak_ratio` sets how many weakly labeled samples to add per strongly labeled sample (we tried 0.5, 1.0, 2.0, 5.0 and 10.0).

### 5. Final fine-tuning (strong only)

```bash
python train.py --task filings --model_name multi-longt5 --mode final --version 1 \
    --weak_ratio 10.0 --epochs 30
# loads checkpoints/filings/student/multi-longt5/train_v1/weak_ratio=10.0/best_loss.ckpt
```

### 6. Correct articles

```bash
python correction.py --task filings --model_name multi-longt5 --mode final --version 1 \
    --weak_ratio 10.0
# -> result/filings/final/multi-longt5/train_v1/weak_ratio=10.0/evaluate_article.json
```

### 7. Evaluate

```bash
python evaluation.py --task filings --model_name multi-longt5 --mode final --version 1 \
    --weak_ratio 10.0
# -> result/.../evaluation_scores.csv
```

The evaluation compares the set of number strings in each article with the gold set. It reports **Precision / Recall / F1** for the articles before correction (`not_corrected`) and after correction (`corrected`).

### Outputs

| Path | Contents |
|---|---|
| `checkpoints/{task}/{mode}/{model}/train_v{v}/…/best_loss.ckpt`, `last.ckpt` | Model checkpoints |
| `log/…/train_log.log` | Training logs |
| `runs/…` | TensorBoard logs |
| `result/…/evaluate_article.json` | Original and corrected articles |
| `result/…/evaluation_scores.csv` | Evaluation scores |

## Notes

- `train.py` runs with `DistributedDataParallel` on **2 GPUs** (`ngpus_per_node = 2`, NCCL, `tcp://127.0.0.1:2266`). Change these values in `train.py` to match your machine.
- The input is capped at 4,096 tokens. The filing is truncated so the full article always fits. For SEC filings, only the first 10,000 characters are used.
- To resume training, use `--ckpt_path <last.ckpt>` and `--tb_logs <tensorboard dir>`.

## Citation

```bibtex
@INPROCEEDINGS{11050486,
  author={Kim, Jian and Jung, Woohwan},
  booktitle={2025 IEEE Conference on Artificial Intelligence (CAI)},
  title={CARE: A Framework for Correcting Numerical Hallucinations in LLM-Generated Financial Texts},
  year={2025},
  pages={69-74},
  doi={10.1109/CAI64502.2025.00018}}
```
