
"""Clean the Somali sentiment dataset."""

from pathlib import Path
import pandas as pd
import re
import string


# 1. Project paths

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "dataset" / "raw"
    / "somali_sentiment_analysis_corpus.csv"
)

OUTPUT_PATH = (
    PROJECT_DIR / "dataset" / "processed"
    / "cleaned_somali_sentiment_analysis_corpus.csv"
)

CONFLICT_PATH = (
    PROJECT_DIR / "results"
    / "duplicate_label_conflicts.csv"
)

CLASSES = ["Negative", "Neutral", "Positive", "Unclear"]


# 2. Clean text

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = text.strip()

    punctuation = string.punctuation + "“”‘’«»"

    text = text.translate(
        str.maketrans({
            char: " " for char in punctuation
        })
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# 3. Load dataset

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = ["Somali", "label"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError(
            "Dataset must contain Somali and label columns."
        )

    return df


# 4. Main preprocessing process

def main():

    df = load_data()

    print("\n=== 1. INITIAL DATASET ===")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nMissing values:")
    print(df[["Somali", "label"]].isnull().sum())

    # Keep only the columns needed for this project
    df = df[["Somali", "label"]].copy()

    # Remove missing values
    df = df.dropna(subset=["Somali", "label"])

    # 5. Clean text

    df["clean_text"] = df["Somali"].apply(clean_text)

    print("\n=== 2. TEXT CLEANING ===")

    for i in range(min(5, len(df))):
        print("Original:", df["Somali"].iloc[i])
        print("Cleaned: ", df["clean_text"].iloc[i])
        print("-" * 40)

    # 6. Remove empty texts

    before = len(df)

    df = df[df["clean_text"] != ""].copy()

    print("\n=== 3. EMPTY TEXTS ===")
    print("Empty texts removed:", before - len(df))

    # 7. Check valid labels

    df["label"] = df["label"].astype(str).str.strip()

    invalid_labels = df[~df["label"].isin(CLASSES)]

    if not invalid_labels.empty:
        print("\nInvalid labels found:")
        print(invalid_labels["label"].value_counts())

        raise ValueError(
            "Please review invalid labels before training."
        )

    # 8. Check duplicate texts and conflicting labels

    print("\n=== 4. DUPLICATE CHECK ===")

    duplicate_count = df.duplicated(
        subset=["clean_text"]
    ).sum()

    label_counts = (
        df.groupby("clean_text")["label"].nunique()
    )

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    print("Duplicate texts:", duplicate_count)
    print("Conflicting texts:", len(conflicting_texts))

    if len(conflicting_texts) > 0:

        conflicts = df[
            df["clean_text"].isin(conflicting_texts)
        ]

        CONFLICT_PATH.parent.mkdir(
            parents=True, exist_ok=True
        )

        conflicts.to_csv(
            CONFLICT_PATH,
            index=False
        )

        print("\nConflicting labels saved to:")
        print(CONFLICT_PATH)

        raise ValueError(
            "Conflicting labels found. Review the conflict file "
            "before removing duplicates."
        )

    # Remove duplicates when their labels agree
    before = len(df)

    df = df.drop_duplicates(
        subset=["clean_text"],
        keep="first"
    ).copy()

    print("Duplicates removed:", before - len(df))

    # 9. Final dataset

    df = df.rename(columns={
        "clean_text": "text",
        "label": "sentiment"
    })

    df = df[["text", "sentiment"]]

    print("\n=== 5. FINAL DATASET ===")

    print("Final rows:", len(df))
    print("Missing values:")
    print(df.isnull().sum())

    print("\nDuplicate texts:")
    print(df["text"].duplicated().sum())

    print("\nClass distribution:")
    print(df["sentiment"].value_counts())

    word_counts = df["text"].str.split().str.len()

    print("\nMedian words:", word_counts.median())
    print("Mean words:", round(word_counts.mean(), 2))

    # 10. Save cleaned dataset

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved successfully!")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()

