"""
train_model.py
Trains the TruthLens fake-news classifier on a real news dataset
(6335 articles, title + text, labeled REAL/FAKE).

DESIGN NOTES (read before changing anything)
----------------------------------------------------------------------
1. Leakage-free split: the ORIGINAL articles are deduplicated and split
   into train/test FIRST. Short-text augmentation (sentence/word-chunk
   snippets) is only ever generated FROM THE TRAIN ARTICLES and only
   ever added TO THE TRAIN SET. The held-out test set always contains
   only original, unmodified, never-augmented articles.

   The previous version of this script augmented the *entire* dataset
   with snippets and only THEN split into train/test. Because a
   snippet is highly similar (often near-identical substrings) to its
   parent article, that let snippets of a "test" article end up in
   train (or vice-versa) — classic data leakage. It made the reported
   test accuracy look better than the model's real generalization.

2. Deduplication: exact-duplicate and near-duplicate (same body text,
   different title casing/whitespace) articles are collapsed before
   the split so the same article can't land in both train and test.
   Contradictory duplicates (identical text, different label) are
   dropped entirely rather than trained on.

3. Reproducibility: a fixed random_state is used for both the
   article-level split and augmentation sampling.

4. Honest evaluation: metrics (accuracy, precision, recall, F1,
   confusion matrix) are computed on the untouched, original-length
   test articles, AND separately on short snippets carved from those
   same held-out test articles (generated only for evaluation, never
   used in training) so short-text performance is reported honestly
   rather than assumed. Both reports are written to
   model/evaluation_report.txt / model/metrics.json.

Run once before starting the app: python train_model.py
"""

import json
import re
import random
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
import joblib
import os

DATA_PATH = os.path.join("data", "news_dataset.csv")
INDIA_AUGMENT_PATH = os.path.join("data", "indian_news_augment.csv")
MODEL_PATH = os.path.join("model", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")
METRICS_JSON_PATH = os.path.join("model", "metrics.json")
METRICS_TXT_PATH = os.path.join("model", "evaluation_report.txt")

RANDOM_STATE = 42

# How many times to repeat the small hand-curated Indian-topic dataset so its
# vocabulary (cricket, ISRO, RBI, BCCI, IMD, startups, etc.) has enough
# weight to matter next to the much larger base dataset (US political news).
# This dataset is independent of news_dataset.csv (no overlapping content),
# so using all of it for training carries no leakage risk.
INDIA_AUGMENT_REPEATS = 40

random.seed(RANDOM_STATE)


# -----------------------------
# Loading & cleaning
# -----------------------------
def load_and_clean_dataset():
    df = pd.read_csv(DATA_PATH)
    df.dropna(subset=["text", "label"], inplace=True)

    # Combine title + text for a stronger signal (the same combination is
    # used at prediction time in app.py when both are available, so
    # training and prediction stay on the same preprocessing pipeline).
    df["content"] = (df.get("title", "").fillna("") + " " + df["text"].fillna("")).str.strip()

    # Normalize labels: REAL/FAKE (any case) -> 0/1
    df["label"] = df["label"].astype(str).str.upper().map({"REAL": 0, "FAKE": 1})
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)

    before = len(df)

    # Normalize text for duplicate detection (case/whitespace-insensitive)
    df["_norm"] = df["content"].str.lower().str.strip()
    df["_norm"] = df["_norm"].apply(lambda s: re.sub(r"\s+", " ", s))
    df = df[df["_norm"].str.len() > 0]

    # Contradictory duplicates: same normalized text, different label.
    # The dataset disagrees with itself for that text, so it isn't safe
    # to train on either label for it — drop both sides.
    grp = df.groupby("_norm")["label"].nunique()
    contradictory = grp[grp > 1]
    n_contradictory_groups = len(contradictory)
    if n_contradictory_groups:
        df = df[~df["_norm"].isin(contradictory.index)]

    # Duplicate/near-duplicate articles: keep first occurrence only
    n_dupes = df["_norm"].duplicated().sum()
    df = df.drop_duplicates(subset="_norm", keep="first")

    df = df.drop(columns=["_norm"]).reset_index(drop=True)

    print(f"Loaded {before} raw rows.")
    print(f"Removed {n_contradictory_groups} contradictory duplicate group(s) "
          f"(same text, different label).")
    print(f"Removed {n_dupes} duplicate/near-duplicate row(s).")
    print(f"{len(df)} clean, unique articles remain.")

    return df


def load_india_augment_data():
    """Load the small hand-curated Indian cricket/tech/general news dataset
    and expand it: repeat individual sentences, and stitch random same-label
    sentences together into short 'paragraphs' so the model sees both short
    and long Indian-topic examples, not just political US articles.
    Train-only: independent of news_dataset.csv, so no leakage."""
    if not os.path.exists(INDIA_AUGMENT_PATH):
        return pd.DataFrame(columns=["content", "label"])

    india_df = pd.read_csv(INDIA_AUGMENT_PATH)
    india_df["label"] = india_df["label"].astype(str).str.upper().map({"REAL": 0, "FAKE": 1})
    india_df.dropna(subset=["label"], inplace=True)
    india_df["label"] = india_df["label"].astype(int)

    rows = []
    for _ in range(INDIA_AUGMENT_REPEATS):
        for _, r in india_df.iterrows():
            rows.append({"content": r["content"], "label": r["label"]})

    for label_val in [0, 1]:
        subset = india_df[india_df["label"] == label_val]["content"].tolist()
        if len(subset) < 3:
            continue
        for _ in range(150):
            k = random.choice([2, 3])
            combo = " ".join(random.sample(subset, k))
            rows.append({"content": combo, "label": label_val})

    return pd.DataFrame(rows)


# -----------------------------
# Short-text augmentation (TRAIN ONLY)
# -----------------------------
def split_sentences(text):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 15]


def augment_with_short_texts(df, max_snippets_per_article=4, seed=RANDOM_STATE):
    """Create short (1-3 sentence) and short (8-20 word) training examples
    from each article so the model learns short-text patterns too, not just
    full-article patterns. Must only ever be called on articles that are
    ALREADY confined to one split (train), never on the full dataset before
    splitting — otherwise a snippet of a test article can leak into train."""
    rng = random.Random(seed)
    extra_rows = []
    for content, label in zip(df["content"], df["label"]):
        sents = split_sentences(content)
        if not sents:
            continue

        n = min(max_snippets_per_article, len(sents))
        chosen_idx = rng.sample(range(len(sents)), n)

        for idx in chosen_idx:
            extra_rows.append({"content": sents[idx], "label": label})

            if idx + 1 < len(sents):
                span = " ".join(sents[idx: idx + rng.choice([2, 3])])
                extra_rows.append({"content": span, "label": label})

        words = content.split()
        if len(words) > 20:
            start = rng.randint(0, len(words) - 20)
            snippet = " ".join(words[start:start + rng.randint(8, 20)])
            extra_rows.append({"content": snippet, "label": label})

    return pd.DataFrame(extra_rows)


# -----------------------------
# Evaluation helpers
# -----------------------------
def evaluate(model, vectorizer, X, y, name):
    X_vec = vectorizer.transform(X)
    preds = model.predict(X_vec)

    acc = accuracy_score(y, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(y, preds, labels=[0, 1])
    report = classification_report(y, preds, target_names=["Real", "Fake"], zero_division=0)

    print(f"\n=== Evaluation: {name} ({len(y)} examples) ===")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision (macro): {precision:.3f}")
    print(f"Recall (macro):    {recall:.3f}")
    print(f"F1 (macro):        {f1:.3f}")
    print("Confusion matrix (rows=actual, cols=predicted) [Real, Fake]:")
    print(cm)
    print(report)

    return {
        "name": name,
        "n_examples": int(len(y)),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "confusion_matrix": {
            "labels": ["Real", "Fake"],
            "matrix": cm.tolist(),
        },
        "classification_report": report,
    }


# -----------------------------
# Main
# -----------------------------
def train():
    print("Loading and cleaning dataset (dedup + contradiction check)...")
    df = load_and_clean_dataset()

    X = df["content"]
    y = df["label"]

    print(f"\nSplitting {len(df)} ORIGINAL articles into train/test "
          f"(80/20, stratified, random_state={RANDOM_STATE}) BEFORE any augmentation...")
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    train_df = pd.DataFrame({"content": X_train_raw, "label": y_train_raw}).reset_index(drop=True)
    test_df = pd.DataFrame({"content": X_test_raw, "label": y_test_raw}).reset_index(drop=True)

    print(f"Train articles: {len(train_df)} | Test articles (held out, untouched): {len(test_df)}")

    print("\nAugmenting the TRAIN split only with short snippets (one-liners, short paragraphs)...")
    augmented = augment_with_short_texts(train_df, max_snippets_per_article=4)
    print(f"Augmented short snippets (train-only): {len(augmented)}")

    print("Loading and expanding Indian cricket/tech/general news examples (train-only)...")
    india_augment = load_india_augment_data()
    print(f"Indian-topic augmented rows (train-only): {len(india_augment)}")

    full_train_df = pd.concat(
        [train_df[["content", "label"]], augmented, india_augment], ignore_index=True
    )
    full_train_df.dropna(subset=["content"], inplace=True)
    full_train_df = full_train_df[full_train_df["content"].str.strip().str.len() > 0]

    X_train = full_train_df["content"]
    y_train = full_train_df["label"]

    print(f"\nFinal training set size (original + augmented, train-only): {len(X_train)}")

    # ngram_range=(1,2) + lower min_df helps catch short-text signal
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        min_df=2,
        ngram_range=(1, 2),
        max_features=15000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)

    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X_train_vec, y_train)

    # ---- Evaluation 1: held-out, ORIGINAL, full-length test articles ----
    # This is the number that matters: real generalization to unseen,
    # untouched articles, with zero leakage from train.
    full_length_metrics = evaluate(model, vectorizer, test_df["content"], test_df["label"],
                                    "Held-out test articles (original length, never augmented or trained on)")

    # ---- Evaluation 2: short snippets carved from the SAME held-out test
    # articles, generated only now (never seen in training) — reports
    # short-text performance honestly instead of assuming it. ----
    test_short_df = augment_with_short_texts(test_df, max_snippets_per_article=2, seed=RANDOM_STATE + 1)
    short_text_metrics = None
    if len(test_short_df) > 0:
        short_text_metrics = evaluate(model, vectorizer, test_short_df["content"], test_short_df["label"],
                                       "Held-out short snippets (derived from test articles only, never trained on)")

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nSaved model -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")

    metrics = {
        "random_state": RANDOM_STATE,
        "dataset_articles_after_cleaning": int(len(df)),
        "train_articles": int(len(train_df)),
        "test_articles": int(len(test_df)),
        "final_training_examples_with_augmentation": int(len(X_train)),
        "full_length_test": full_length_metrics,
        "short_text_test": short_text_metrics,
    }
    with open(METRICS_JSON_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    with open(METRICS_TXT_PATH, "w") as f:
        f.write("TruthLens model evaluation report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Clean, deduplicated dataset articles: {len(df)}\n")
        f.write(f"Train articles: {len(train_df)} | Test articles (held out): {len(test_df)}\n")
        f.write(f"Final training examples (incl. augmentation): {len(X_train)}\n\n")
        f.write("--- Full-length held-out test articles ---\n")
        f.write(f"Accuracy: {full_length_metrics['accuracy']*100:.2f}%\n")
        f.write(full_length_metrics["classification_report"] + "\n")
        f.write(f"Confusion matrix [Real, Fake]: {full_length_metrics['confusion_matrix']['matrix']}\n\n")
        if short_text_metrics:
            f.write("--- Short snippets from held-out test articles (never trained on) ---\n")
            f.write(f"Accuracy: {short_text_metrics['accuracy']*100:.2f}%\n")
            f.write(short_text_metrics["classification_report"] + "\n")
            f.write(f"Confusion matrix [Real, Fake]: {short_text_metrics['confusion_matrix']['matrix']}\n")

    print(f"Saved metrics -> {METRICS_JSON_PATH}, {METRICS_TXT_PATH}")


if __name__ == "__main__":
    train()
