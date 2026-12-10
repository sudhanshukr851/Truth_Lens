import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report

datasets = []

# 1. Load news_dataset.csv (combine title + text, plus add standalone titles for short-headline accuracy)
if os.path.exists("data/news_dataset.csv"):
    df1 = pd.read_csv("data/news_dataset.csv")
    if "title" in df1.columns and "text" in df1.columns and "label" in df1.columns:
        combined = df1[["label"]].copy()
        combined["text"] = df1["title"].fillna("") + " " + df1["text"].fillna("")
        titles_only = df1[["title", "label"]].rename(columns={"title": "text"}).dropna()
        datasets.extend([combined, titles_only])
        print(f"Loaded news_dataset.csv: {len(df1)} articles + standalone titles")

# 2. Load indian_news_augment.csv (uses 'content' column)
if os.path.exists("data/indian_news_augment.csv"):
    df2 = pd.read_csv("data/indian_news_augment.csv")
    if "content" in df2.columns and "label" in df2.columns:
        df2 = df2.rename(columns={"content": "text"})
        datasets.append(df2[["text", "label"]])
        print(f"Loaded indian_news_augment.csv: {len(df2)} rows")

data = pd.concat(datasets, ignore_index=True)

# 3. Normalize labels to 0 (FAKE) and 1 (REAL)
label_map = {"FAKE": 0, "FAKE NEWS": 0, "0": 0, 0: 0, "REAL": 1, "TRUE": 1, "1": 1, 1: 1}
data["label"] = data["label"].astype(str).str.strip().str.upper().map(label_map)
data = data.dropna(subset=["label"])
data["label"] = data["label"].astype(int)

# 4. Clean text and remove duplicates
data["text"] = data["text"].astype(str).str.strip()
data = data[data["text"].str.len() > 15]
data = data.drop_duplicates(subset=["text"]).reset_index(drop=True)
print(f"Total unique training samples: {len(data)}")

# 5. Stratified Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# 6. Tuned TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=40000,
    sublinear_tf=True,
    strip_accents="unicode",
    min_df=2,
    max_df=0.95
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 7. Soft-Voting Ensemble Classifier
lr = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
svm = CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), cv=3)
nb = ComplementNB(alpha=0.3)

ensemble_model = VotingClassifier(
    estimators=[("lr", lr), ("svm", svm), ("nb", nb)],
    voting="soft",
    weights=[2, 2, 1],
    n_jobs=-1
)

ensemble_model.fit(X_train_vec, y_train)

# 8. Evaluate and Save
y_pred = ensemble_model.predict(X_test_vec)
acc = round(accuracy_score(y_test, y_pred) * 100, 2)
report = classification_report(y_test, y_pred)

print(f"New Ensemble Test Accuracy: {acc}%")
print(report)

os.makedirs("model", exist_ok=True)
joblib.dump(ensemble_model, "model/fake_news_model.pkl", compress=3)
joblib.dump(vectorizer, "model/vectorizer.pkl", compress=3)

with open("model/evaluation_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Model: Soft-Voting Ensemble (LR + Calibrated LinearSVC + ComplementNB)\n")
    f.write(f"Unique Samples: {len(data)}\n")
    f.write(f"Test Accuracy: {acc}%\n\n")
    f.write(report)

with open("model/metrics.json", "w", encoding="utf-8") as f:
    json.dump({"accuracy": acc, "unique_samples": len(data)}, f, indent=2)