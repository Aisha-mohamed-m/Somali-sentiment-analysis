
"""Train and evaluate Somali sentiment classifiers."""

from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Paths and settings

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "dataset" / "processed"
    / "cleaned_somali_sentiment_analysis_corpus.csv"
)

MODEL_PATH = PROJECT_DIR / "models" / "somali_sentiment_model.pkl"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RANDOM_STATE = 42

CLASSES = ["Negative", "Neutral", "Positive", "Unclear"]


# 2. Load the cleaned dataset

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = ["text", "sentiment"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Dataset must contain text and sentiment columns.")

    df = df.dropna(subset=required_columns)
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()

    df = df[df["text"] != ""]
    df = df[df["sentiment"].isin(CLASSES)]
    df = df.drop_duplicates(subset="text")

    X = df["text"]
    y = df["sentiment"]

    print("Dataset rows:", len(df))
    print("\nClass distribution:\n", y.value_counts())

    return X, y


# 3. Create machine learning models

def make_model(model_type, analyzer="word", ngram=(1, 2), C=1.0):

    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram,
        min_df=2,
        max_features=50000 if analyzer == "char" else None,
        sublinear_tf=(analyzer == "char")
    )

    if model_type == "Logistic Regression":
        classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=C,
            random_state=RANDOM_STATE
        )

    elif model_type == "Naive Bayes":
        classifier = MultinomialNB()

    elif model_type == "Linear SVM":
        classifier = LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    else:
        raise ValueError(f"Unknown model: {model_type}")

    return Pipeline([
        ("tfidf", vectorizer),
        ("model", classifier)
    ])


# 4. Evaluate a model

def evaluate(model, X_train, y_train, X_valid, y_valid):

    model.fit(X_train, y_train)
    predictions = model.predict(X_valid)

    return {
        "accuracy": accuracy_score(y_valid, predictions),
        "macro_f1": f1_score(
            y_valid, predictions, average="macro"
        )
    }


# 5. Main training process

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Split training data into training and validation
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    print("\nTraining:", len(X_fit))
    print("Validation:", len(X_valid))
    print("Testing:", len(X_test))

    # Models to compare
    experiments = [
        ("Word TF-IDF + Logistic Regression",
         "Logistic Regression", "word", (1, 2), 1.0),

        ("Word TF-IDF + Naive Bayes",
         "Naive Bayes", "word", (1, 2), 1.0),

        ("Word TF-IDF + Linear SVM",
         "Linear SVM", "word", (1, 2), 1.0),

        ("Character TF-IDF + Logistic Regression",
         "Logistic Regression", "char", (2, 5), 3.0),

        ("Character TF-IDF + Linear SVM",
         "Linear SVM", "char", (2, 5), 1.0)
    ]

    results = []

    for name, model_type, analyzer, ngram, c_value in experiments:

        model = make_model(
            model_type, analyzer, ngram, c_value
        )

        scores = evaluate(
            model, X_fit, y_fit, X_valid, y_valid
        )

        results.append({
            "Approach": name,
            "Model": model_type,
            "Analyzer": analyzer,
            "Ngram": str(ngram),
            "C": c_value,
            "Validation Accuracy": scores["accuracy"],
            "Validation Macro F1": scores["macro_f1"]
        })

        print(
            f"\n{name}"
            f"\nAccuracy: {scores['accuracy']:.3f}"
            f"\nMacro F1: {scores['macro_f1']:.3f}"
        )

    # Compare all models
    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "Validation Macro F1",
        ascending=False
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    # Select the best model using validation Macro F1
    best = comparison.iloc[0]

    print("\nBEST MODEL:", best["Approach"])

    best_ngram = eval(best["Ngram"])

    best_model = make_model(
        best["Model"],
        best["Analyzer"],
        best_ngram,
        best["C"]
    )

    # Train the selected model on all training data
    best_model.fit(X_train, y_train)

    # 6. Final test evaluation
    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    print("\nFINAL TEST RESULTS")
    print("Accuracy:", round(accuracy, 3))
    print("Macro F1:", round(macro_f1, 3))

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT\n")
    print(report)

    # Save classification report
    with open(
        RESULTS_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    # 7. Confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=CLASSES
    )

    print("\nCONFUSION MATRIX\n", cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    display.plot(values_format="d", xticks_rotation=30)
    plt.title("Somali Sentiment Analysis")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # 8. Error analysis
    errors = pd.DataFrame({
        "text": X_test.reset_index(drop=True),
        "actual": y_test.reset_index(drop=True),
        "predicted": predictions
    })

    errors = errors[
        errors["actual"] != errors["predicted"]
    ]

    print("\nFIVE INCORRECT PREDICTIONS")
    print(errors.head(5).to_string(index=False))

    errors.head(5).to_csv(
        RESULTS_DIR / "error_examples.csv",
        index=False
    )

    # 9. Save the complete model
    joblib.dump(best_model, MODEL_PATH)

    print("\nModel saved successfully:", MODEL_PATH)


if __name__ == "__main__":
    main()


