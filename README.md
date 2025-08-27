# TextKD — P1 Clean&Prep

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A tiny, clean **baseline for text preprocessing + linear classification** with Python and scikit-learn.  
It compares **raw vs cleaned (lemmatized)** text using **TF-IDF + Logistic Regression**, then saves
**metrics** and a **confusion matrix** for quick inspection.

## TL;DR

macOS / Linux
~~~bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Quick demo (few categories)
python src/train.py --fast

# Full run
python src/train.py
~~~

Windows (CMD)
~~~bat
python -m venv .venv && .\.venv\Scripts\activate.bat
pip install -r requirements.txt
python -m spacy download en_core_web_sm

REM Quick demo (few categories)
python src\train.py --fast

REM Full run
python src\train.py
~~~

## Data

- Uses **20 Newsgroups** from scikit-learn (auto-downloaded on first use). No manual data handling.
- `--fast` trains on 4 categories for quick iteration (changeable in `configs/default.yaml`).

## Outputs

- `results/metrics.json` → key metrics (**accuracy**, **macro-F1**) for *raw* vs *clean* pipelines.
- `results/plots/confusion_matrix.png` → confusion matrix of the better pipeline (by macro-F1).

## Acceptance (MVP)

- One command that runs end-to-end in < 10 min on a subset.
- Clear README with steps and outputs.
- Reproducible `metrics.json` and one plot under `results/plots/`.

## Results (example)

Your numbers will differ depending on categories and hardware.

| Pipeline                    | Accuracy | Macro-F1 |
|----------------------------|---------:|---------:|
| Raw TF-IDF + LogReg        |    0.86  |    0.84  |
| Clean (lemma) TF-IDF + LR  |    0.88  |    0.86  |

![Confusion Matrix](results/plots/confusion_matrix.png)

## Project structure

~~~text
repo/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ configs/
│  └─ default.yaml
├─ src/
│  ├─ data.py
│  ├─ utils.py
│  └─ train.py
└─ results/
   └─ plots/
~~~

## License

MIT — see `LICENSE`.
