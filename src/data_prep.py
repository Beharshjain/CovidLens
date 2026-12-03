"""Build the stratified 80/10/10 split from data/raw/<Class>/ folders.

Run from the repo root:
    python -m src.data_prep

Reads every image under data/raw/COVID-19, data/raw/Normal,
data/raw/Pneumonia and data/raw/TB, splits each class separately
(stratified, so every split keeps the same class balance) and writes
three CSVs to data/splits/ with columns: filepath, label, split.
No image is copied or moved - the CSVs just point at the files.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, RANDOM_STATE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
EXTS = {".png", ".jpg", ".jpeg"}


def collect_rows():
    rows = []
    for label in CLASSES:
        folder = RAW / label
        if not folder.is_dir():
            print(f"missing folder, skipped: {folder}")
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in EXTS:
                rows.append({"filepath": str(path), "label": label})
    return pd.DataFrame(rows)


def main():
    df = collect_rows()
    if df.empty:
        raise SystemExit("no images found under data/raw/ - see data/README.md first")
    print("images found per class:")
    print(df["label"].value_counts().to_string())

    # test first (10%), then split the rest into train/val 88.9/11.1
    # which works out to 80/10/10 overall.
    train_val, test = train_test_split(
        df, test_size=0.10, stratify=df["label"], random_state=RANDOM_STATE
    )
    train, val = train_test_split(
        train_val, test_size=0.1112, stratify=train_val["label"],
        random_state=RANDOM_STATE,
    )
    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        out = SPLITS / f"{name}.csv"
        part.to_csv(out, index=False)
        print(f"\n{name}: {len(part)} images -> {out}")
        print(part["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
