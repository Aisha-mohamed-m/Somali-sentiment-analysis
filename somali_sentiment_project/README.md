# Somali Sentiment Analysis

A machine-learning project for classifying Somali-language text into four sentiment-related categories: **Negative, Neutral, Positive, and Unclear**.

## 1. Project overview

This project explores whether traditional machine-learning methods can identify sentiment categories in Somali text. It includes data cleaning, exploratory analysis, text representation with TF-IDF, model comparison, validation-based model selection, evaluation, and a saved prediction pipeline.

**Task:** Multiclass text classification  
**Language:** Somali  
**Target classes:** Negative, Neutral, Positive, Unclear  
**Processed dataset size:** 4,984 rows  
**Main model:** Character-level TF-IDF + Logistic Regression

## 2. Dataset source and license

The original corpus is published on Hugging Face:

- **Dataset:** [Somali Sentiment Corpus](https://huggingface.co/datasets/michsethowusu/somali-sentiments-corpus)
- **Author:** Mich-Seth Owusu
- **Year:** 2025
- **License shown on the dataset card:** MIT License
- **Original size:** 1,500,000 rows
- **Original fields:** `Somali` (text) and `sentiment` (Positive/Negative)

The dataset card explains that its original binary sentiment labels were generated from the English meanings of sentences using `distilbert-base-uncased-finetuned-sst-2-english`. It reports 789,486 Positive and 710,514 Negative examples.

### Important note about this project version

The local files supplied for this project are a smaller corpus version. The raw local CSV contains 4,985 rows and includes `Somali`, `sentiment`, and `label` columns. The cleaned project CSV contains 4,984 rows with `text` and `sentiment` columns. The cleaned target labels correspond to the local raw file's `label` column, not its `sentiment` column; those two raw columns differ in 3,678 rows.

The four-class labels used in this project are therefore **not the same label scheme described for the original Hugging Face dataset**, which is binary. The exact provenance and transformation history that produced the local 4,985-row file should be documented separately if available. This project does not claim that the original Hugging Face release itself contains four classes.

## 3. Project structure

```text
somali_sentiment_project/
├── dataset/
│   ├── raw/
│   │   └── somali_sentiment_analysis_corpus.csv
│   └── processed/
│       └── cleaned_somali_sentiment_analysis_corpus.csv
├── src/
│   ├── data_processing.py
│   ├── train.py
│   └── predict.py
├── models/
│   └── somali_sentiment_model.pkl
├── results/
│   ├── figures/
│   ├── model_comparison_recorded.csv
│   └── final_confusion_matrix_recorded.csv
├── archive/
├── requirements.txt
├── PROJECT_STATUS.md
├── README.md
├── project_paper.md
├── project_report.pdf
└── project_paper.md
```

## 4. Data preparation

The processed dataset has 4,984 rows and two columns:

- `text`: Somali-language text.
- `sentiment`: target category.

The cleaned data has no missing text/labels, empty text entries, or duplicate texts.

Class distribution:

| Class | Rows | Percentage |
|---|---:|---:|
| Neutral | 2,139 | 42.90% |
| Unclear | 1,057 | 21.20% |
| Negative | 938 | 18.82% |
| Positive | 850 | 17.05% |
| **Total** | **4,984** | **100%** |

The preprocessing script uses the local raw file's `label` column as the target because that is the column represented by the supplied cleaned file. It cleans text and removes invalid/duplicate records. Duplicates are removed before the train/test split.

## 5. Modeling approach

The project compares multiple machine-learning approaches using the same stratified train/test split where recorded:

- Word-level TF-IDF with unigrams and bigrams.
- Character-level TF-IDF.
- Logistic Regression.
- Linear Support Vector Classifier (LinearSVC).
- Multinomial Naive Bayes.
- A Dummy Classifier baseline.
- Class-weighting and sampling experiments.

Character-level TF-IDF performed better than the tested word-level TF-IDF configurations in the recorded experiments. Character n-grams can represent partial word patterns and may be useful when spelling, morphology, and word forms vary.

The selected pipeline uses:

- Character TF-IDF: `analyzer="char"`, `ngram_range=(2, 5)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`.
- Logistic Regression: `C=3`, `class_weight="balanced"`, `max_iter=2000`.

The final configuration was selected using validation Macro F1 rather than choosing the highest test score.

## 6. Recorded results

The selected model's recorded test performance:

| Metric | Score |
|---|---:|
| Accuracy | 0.521 |
| Macro F1 | 0.496 |

Per-class test results:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.43 | 0.44 | 0.44 | 282 |
| Neutral | 0.61 | 0.59 | 0.60 | 642 |
| Positive | 0.44 | 0.46 | 0.45 | 255 |
| Unclear | 0.49 | 0.51 | 0.50 | 317 |

The confusion matrix is stored in `results/final_confusion_matrix_recorded.csv`.

**Evaluation limitation:** The test set was used repeatedly during earlier exploratory model experiments. Although the final configuration was selected using validation results, the test set was not a completely untouched final holdout. Treat the reported test score as an estimate with this limitation, not as a fully independent final benchmark.

The reorganized `src/train.py` is intended to reproduce the workflow. Run it and compare its newly generated results with the recorded results before claiming exact reproducibility; software versions and implementation details may cause differences.

## 7. Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Run the project

From the project root:

```bash
python src/data_processing.py
python src/train.py
```

The training script is designed to train and evaluate the approaches, select a configuration using validation data, and save the fitted pipeline in `models/somali_sentiment_model.pkl`.

## 9. Make a prediction

Run:

```bash
python src/predict.py "Qoraalka Soomaaliga aad rabto in la falanqeeyo"
```

The saved pipeline contains the fitted text vectorizer and classifier, so the input text can be transformed and classified by the same pipeline.

## 10. Limitations and next steps

- The dataset is relatively small in its local project form (4,984 processed rows) compared with the 1.5-million-row original release.
- The original Hugging Face dataset card describes binary labels, while the local project version uses four classes. The local file's transformation history needs a clear provenance note.
- Somali spelling variation, dialect, context, sarcasm, negation, and mixed-language text can make sentiment difficult to classify.
- The recorded test set was reused during exploratory comparisons.
- Three new Somali texts written by the student must be tested as final sanity checks before submission.
- Re-run the organized scripts in a clean environment and verify the generated outputs before final submission.

## 11. Citation

```bibtex
@dataset{somali_sentiments_corpus,
  title={Somali Sentiment Corpus},
  author={Mich-Seth Owusu},
  year={2025},
  url={https://huggingface.co/datasets/michsethowusu/somali-sentiments-corpus}
}
```

Dataset card: https://huggingface.co/datasets/michsethowusu/somali-sentiments-corpus
