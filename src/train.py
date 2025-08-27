from __future__ import annotations
import argparse
import time
from pathlib import Path
import yaml
import spacy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline

from utils import save_json, plot_confusion_matrix
from data import load_20newsgroups


def build_cleaner(nlp):
    # Returns a function that cleans and lemmatizes text with spaCy
    def cleaner(text: str) -> str:
        doc = nlp(text)
        tokens = [
            t.lemma_.lower()
            for t in doc
            if t.is_alpha and not t.is_stop and len(t) >= 3
        ]
        return " ".join(tokens)
    return cleaner


def train_and_eval(df_train: pd.DataFrame, df_test: pd.DataFrame, cfg: dict, use_clean: bool, nlp=None):
    X_train = df_train["text"].tolist()
    y_train = df_train["label_id"].values
    X_test = df_test["text"].tolist()
    y_test = df_test["label_id"].values

    if use_clean:
        assert nlp is not None, "nlp (spaCy) is required for 'clean' mode"
        cleaner = build_cleaner(nlp)
        X_train = [cleaner(x) for x in X_train]
        X_test = [cleaner(x) for x in X_test]
        stop_words = None
        lowercase = False
    else:
        stop_words = cfg.get("stop_words", "english")
        lowercase = True

    vectorizer = TfidfVectorizer(
        max_features=cfg.get("max_features", 20000),
        ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
        stop_words=stop_words,
        lowercase=lowercase,
    )

    clf = LogisticRegression(
        C=cfg.get("C", 2.0),
        max_iter=2000,
        solver="liblinear",  # robust for small/medium datasets
        multi_class="ovr",
        n_jobs=None,
    )

    pipe = make_pipeline(vectorizer, clf)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    dt = time.time() - t0

    y_pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    f1m = float(f1_score(y_test, y_pred, average="macro"))

    return {
        "accuracy": acc,
        "f1_macro": f1m,
        "seconds": dt,
    }, y_test, y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--fast", action="store_true", help="Quick run: fewer categories for fast debugging")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    categories = cfg.get("categories")
    if args.fast and categories is None:
        categories = ["sci.space", "rec.sport.baseball", "talk.politics.mideast", "comp.graphics"]

    df_train, df_test, target_names = load_20newsgroups(categories)

    # Model 1: raw text
    raw_metrics, y_true_raw, y_pred_raw = train_and_eval(df_train, df_test, cfg, use_clean=False, nlp=None)

    # Model 2: cleaned + lemmatized text
    nlp = spacy.load("en_core_web_sm")
    clean_metrics, y_true_clean, y_pred_clean = train_and_eval(df_train, df_test, cfg, use_clean=True, nlp=nlp)

    # Save aggregated metrics
    results = {
        "dataset": "20_newsgroups",
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "raw_tfidf_logreg": raw_metrics,
        "clean_lemma_tfidf_logreg": clean_metrics,
    }
    save_json(results, Path("results/metrics.json"))

    # Confusion matrix of the better model (by macro-F1)
    if cfg.get("plot_cm", True):
        if clean_metrics["f1_macro"] >= raw_metrics["f1_macro"]:
            cm = confusion_matrix(y_true_clean, y_pred_clean)
            title = "Confusion Matrix — clean/lemma"
        else:
            cm = confusion_matrix(y_true_raw, y_pred_raw)
            title = "Confusion Matrix — raw"
        plot_confusion_matrix(cm, target_names, Path("results/plots/confusion_matrix.png"), title)

    print("Done. Metrics saved to results/metrics.json")


if __name__ == "__main__":
    main()