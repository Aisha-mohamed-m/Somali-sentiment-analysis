# Project organization and readiness notes

## Current folder layout

- `dataset/raw/`: supplied original CSV.
- `dataset/processed/`: supplied cleaned CSV.
- `src/data_processing.py`: reproducible cleaning script.
- `src/train.py`: organized training, evaluation, validation tuning and export script.
- `models/`: saved sklearn Pipeline (`TF-IDF vectorizer + Logistic Regression`).
- `results/`: evaluation outputs will be written here when `src/train.py` runs.
- `results/figures/`: supplied confusion-matrix image.
- `archive/`: original exploratory scripts preserved for reference.
- `requirements.txt`: Python dependencies.

## Verified facts from the supplied files

- Raw CSV: 4,985 rows; columns are `Somali`, `sentiment`, `label`, `text_length`, `word_count`.
- The supplied cleaned CSV: 4,984 rows; columns are `text`, `sentiment`.
- Cleaned class counts: Neutral 2,139; Unclear 1,057; Negative 938; Positive 850.
- Cleaned file has no missing text/labels, empty texts, or duplicate texts.
- The cleaned target corresponds to the raw CSV's `label` column, not its `sentiment` column. The two raw columns differ substantially (3,678 rows differ). The preprocessing script therefore intentionally uses `label` as the reviewed target.
- Saved model file is present. It is a scikit-learn Pipeline that includes the fitted character TF-IDF vectorizer and classifier.

## Important items to resolve before submission

1. **Dataset source and license are not present in the supplied ZIP.** Add the original source URL and exact license only after confirming them. Do not guess.
2. The previous `train.py` used the test set repeatedly for exploratory model comparisons. The final configuration was chosen on validation, but the test set is not a completely untouched holdout. This limitation must be disclosed in the paper.
3. Run the reorganized scripts from a fresh environment and compare their newly generated results with the previously recorded metrics. The reorganized training script is intended to make the workflow reproducible; small metric differences may occur if library versions or input data differ.
4. The three sanity-check texts previously used were supplied as examples during tutoring. The assignment specifically asks for three new texts written by the student. Rewrite/create three original Somali texts yourself and rerun the saved model before submission.
5. Review the final error examples and describe at least one recurring pattern. Do not publish private or sensitive text.
6. Add the final README and 3–5 page project paper after these folder/code checks.

## Run commands

From the project root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/data_processing.py
python src/train.py
```

The training script saves the selected pipeline to `models/somali_sentiment_model.pkl` and writes reports/CSVs to `results/`.
