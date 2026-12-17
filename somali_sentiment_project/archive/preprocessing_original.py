# Somali Sentiment Analysis - Data Processing
# Cleans dataset/somali_sentiment_analysis_corpus
# Run: python preprocessing.py

import pandas as pd
import re
import string



# --------------------------------
# 1) Load + initial snapshot
# One row = one Somali text document.
# "Somali" contains the text.
# "label" contains the reviewed sentiment label.
# --------------------------------

df = pd.read_csv("somali_sentiment_analysis_corpus.csv")

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print(df.head())

# --------------------------------
# 2) Missing values
# --------------------------------

print("\n=== 2) MISSING VALUES ===")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())


# --------------------------------
# 3) Clean text
# Remove unnecessary punctuation and quotation marks.
# Preserve spaces between words.
# --------------------------------

def clean_text(text):

    if not isinstance(text, str):
        return ""

    # Remove spaces at the beginning and end
    text = text.strip()

    # Replace punctuation with spaces
    punctuation = string.punctuation + "“”‘’«»"

    text = text.translate(
        str.maketrans(
            {char: " " for char in punctuation}
        )
    )

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["clean_text"] = df["Somali"].apply(clean_text)

print("\n=== 3) TEXT CLEANING ===")

for i in range(5):
    print("Original:", df["Somali"].iloc[i])
    print("Cleaned: ", df["clean_text"].iloc[i])
    print("-" * 50)




# --------------------------------
# 4) Normalize whitespace
# split() separates words regardless of how many spaces exist.
# join() puts exactly one space between words.
# --------------------------------

extra_spaces = (
    df["clean_text"] !=
    df["clean_text"].str.split().str.join(" ")
).sum()

df["clean_text"] = df["clean_text"].str.split().str.join(" ")

print("\n=== 4) NORMALIZE WHITESPACE ===")
print("Texts with extra spaces fixed:", extra_spaces)

remaining_spaces = df["clean_text"].str.contains(
    r"\s{2,}", regex=True
).sum()

print("Texts still having extra spaces:", remaining_spaces)

# --------------------------------
# 5) Drop empty texts
# Texts that become empty after cleaning
# cannot provide useful information to the model.
# --------------------------------

before = len(df)

# Remove rows where clean_text is empty
df = df[df["clean_text"] != ""]

after = len(df)

print("\n=== 5) DROP EMPTY TEXTS ===")
print("Rows before:", before)
print("Rows after:", after)
print("Empty texts removed:", before - after)



# --------------------------------
# 6) Check and remove duplicates
# Check whether identical cleaned texts have different labels.
# We must investigate conflicting labels before removing them.
# --------------------------------

print("\n=== 6) CHECK DUPLICATES ===")

before = len(df)

# Count duplicated cleaned texts
duplicate_count = df.duplicated(
    subset=["clean_text"]
).sum()

print("Duplicate texts:", duplicate_count)

# Find texts that have more than one distinct label
label_counts = df.groupby("clean_text")["label"].nunique()

conflicting_texts = label_counts[label_counts > 1]

print("Texts with conflicting labels:", len(conflicting_texts))

# Remove duplicates only after checking label conflicts
if len(conflicting_texts) == 0:

    df = df.drop_duplicates(
        subset=["clean_text"],
        keep="first"
    )

    print("Duplicate removal: Completed")

else:

    print("Duplicate removal: Not performed")
    print("Reason: Some identical texts have different labels.")

    print("\nExamples of conflicting labels:")

    examples = df[
        df["clean_text"].isin(conflicting_texts.index)
    ]

    print(examples[["clean_text", "label"]].head(10))

after = len(df)

print("\nRows before:", before)
print("Rows after:", after)
print("Rows removed:", before - after)

# --------------------------------
# 7) Final snapshot + save
# --------------------------------

print("\n=== 7) FINAL SNAPSHOT ===")

print("Final rows:", len(df))

print("Missing cleaned texts:",
      df["clean_text"].isna().sum())

print("Empty cleaned texts:",
      (df["clean_text"] == "").sum())

print("Duplicate cleaned texts:",
      df["clean_text"].duplicated().sum())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nMedian words per text:",
      df["clean_text"].str.split().str.len().median())

print("\nMean words per text:",
      round(df["clean_text"].str.split().str.len().mean(), 2))


# Select final columns
df = df[["clean_text", "label"]]

# Rename columns
df = df.rename(columns={
    "clean_text": "text",
    "label": "sentiment"
})

# Save cleaned dataset
df.to_csv("cleaned_somali_sentiment_analysis_corpus.csv", index=False)

print("\nSaved:", "cleaned_somali_sentiment_analysis_corpus.csv")