"""
add_data.py - merge an extra news dataset into data/news_dataset.csv

Output format stays exactly what train_model.py expects: id, title, text, label (REAL/FAKE)

Examples (run from the TruthLens folder):

  # WELFake (columns: title,text,label ; 0 = FAKE, 1 = REAL)
  python add_data.py --file data/extra/WELFake_Dataset.csv --title-col title --text-col text --label-col label --real-values 1 --fake-values 0 --max-per-class 8000

  # ISOT (two separate files, no label column)
  python add_data.py --file data/extra/True.csv --title-col title --text-col text --fixed-label REAL --max-per-class 8000
  python add_data.py --file data/extra/Fake.csv --title-col title --text-col text --fixed-label FAKE --max-per-class 8000

  # Indian dataset with a label column of True/False text
  python add_data.py --file data/extra/IFND.csv --text-col Statement --label-col Label --real-values TRUE --fake-values FALSE
"""
import argparse
import os
import pandas as pd

TARGET = os.path.join("data", "news_dataset.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True)
    p.add_argument("--text-col", required=True)
    p.add_argument("--title-col", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--real-values", nargs="+", default=[])
    p.add_argument("--fake-values", nargs="+", default=[])
    p.add_argument("--fixed-label", choices=["REAL", "FAKE"], default=None)
    p.add_argument("--max-per-class", type=int, default=None)
    p.add_argument("--encoding", default="utf-8")
    a = p.parse_args()

    try:
        df = pd.read_csv(a.file, encoding=a.encoding, on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(a.file, encoding="latin-1", on_bad_lines="skip")
    print(f"Read {len(df)} rows. Columns: {list(df.columns)}")

    if a.text_col not in df.columns:
        raise SystemExit(f"Column '{a.text_col}' not found. Pick one of: {list(df.columns)}")

    out = pd.DataFrame()
    out["title"] = df[a.title_col].fillna("") if a.title_col else ""
    out["text"] = df[a.text_col]

    if a.fixed_label:
        out["label"] = a.fixed_label
    else:
        if not a.label_col or a.label_col not in df.columns:
            raise SystemExit("Give --label-col (or --fixed-label).")
        if not a.real_values or not a.fake_values:
            raise SystemExit("Give --real-values and --fake-values.")
        real = {v.strip().lower() for v in a.real_values}
        fake = {v.strip().lower() for v in a.fake_values}
        lab = df[a.label_col].astype(str).str.strip().str.lower()
        out["label"] = lab.map(lambda v: "REAL" if v in real else ("FAKE" if v in fake else None))

    out = out.dropna(subset=["text", "label"])
    out = out[out["text"].astype(str).str.split().str.len() >= 5]

    if a.max_per_class:
        out = (out.groupby("label", group_keys=False)
                  .apply(lambda g: g.sample(min(len(g), a.max_per_class), random_state=42)))

    print("Rows to add:", out["label"].value_counts().to_dict())

    base = pd.read_csv(TARGET)
    start = int(base["id"].max()) + 1 if "id" in base.columns and len(base) else 0
    out.insert(0, "id", range(start, start + len(out)))
    merged = pd.concat([base[["id", "title", "text", "label"]], out], ignore_index=True)
    merged.to_csv(TARGET, index=False)
    print(f"Done. {TARGET} now has {len(merged)} rows.")
    print(merged["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
