import pandas as pd

DATA_PATH = "cleaned_somali_sentiment_analysis_corpus.csv"

df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())

print("\n=== LABEL DISTRIBUTION ===")
print(df["sentiment"].value_counts())

print("\nNumber of classes:", df["sentiment"].nunique())
print("Class names:", df["sentiment"].unique())

# --------------------------------
# 2) The target: classification
# The model predicts one of four sentiment classes.
# --------------------------------

X = df["text"]
y = df["sentiment"]

print("\n=== 2) THE TARGET: CLASSIFICATION ===")

print("Input feature:", X.name)
print("Target variable:", y.name)

print("Number of classes:", y.nunique())

print("\nTarget classes:")
print(y.unique())

print("\nTarget distribution:")
print(y.value_counts())

# --------------------------------
# 3) Train/test split
# 70% training and 30% testing.
# Stratify preserves the class distribution.
# --------------------------------

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["sentiment"],
    test_size=0.3,
    random_state=RANDOM_STATE,
    stratify=df["sentiment"]
)

print("\n=== 3) TRAIN/TEST SPLIT ===")

print("Training texts:", len(X_train))
print("Testing texts: ", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# --------------------------------
# 4) Baseline: always predict the most frequent class
# The baseline predicts the majority class for every text.
# A useful model should perform better than this baseline.
# --------------------------------

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

baseline_model = DummyClassifier(strategy="most_frequent")

baseline_model.fit(
    X_train,
    y_train
)

baseline_predictions = baseline_model.predict(X_test)

print("\n=== 4) BASELINE MODEL ===")

print("Baseline prediction:", baseline_model.classes_[
    baseline_model.class_prior_.argmax()
])

print("Baseline Accuracy:",
      round(accuracy_score(y_test, baseline_predictions), 3))

# --------------------------------
# 5) TF-IDF + Logistic Regression
# TF-IDF converts text into numerical features.
# Logistic Regression learns to classify the four sentiment classes.
# --------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

logistic_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

# Train the model
logistic_model.fit(X_train, y_train)

# Predict test labels
logistic_predictions = logistic_model.predict(X_test)

print("\n=== 5) TF-IDF + LOGISTIC REGRESSION ===")

print(
    "Vocabulary size:",
    len(logistic_model.named_steps["tfidf"].vocabulary_)
)

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, logistic_predictions), 3)
)

print(
    "Macro F1-score:",
    round(f1_score(y_test, logistic_predictions, average="macro"), 3)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    logistic_predictions,
    zero_division=0
))



# --------------------------------
# 6) TF-IDF + Multinomial Naive Bayes
# Naive Bayes uses probabilities to classify text.
# We use the same training and testing split.
# --------------------------------

from sklearn.naive_bayes import MultinomialNB

naive_bayes_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", MultinomialNB())
])

# Train the model
naive_bayes_model.fit(X_train, y_train)

# Predict test labels
nb_predictions = naive_bayes_model.predict(X_test)

print("\n=== 6) TF-IDF + MULTINOMIAL NAIVE BAYES ===")

print(
    "Vocabulary size:",
    len(naive_bayes_model.named_steps["tfidf"].vocabulary_)
)

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, nb_predictions), 3)
)

print(
    "Macro F1-score:",
    round(f1_score(y_test, nb_predictions, average="macro"), 3)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    nb_predictions,
    zero_division=0
))

# --------------------------------
# 7) TF-IDF + Linear SVM
# Linear SVM learns decision boundaries
# to separate the four sentiment classes.
# --------------------------------

from sklearn.svm import LinearSVC

svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

# Train the model
svm_model.fit(X_train, y_train)

# Predict test labels
svm_predictions = svm_model.predict(X_test)

print("\n=== 7) TF-IDF + LINEAR SVM ===")

print(
    "Vocabulary size:",
    len(svm_model.named_steps["tfidf"].vocabulary_)
)

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, svm_predictions), 3)
)

print(
    "Macro F1-score:",
    round(f1_score(y_test, svm_predictions, average="macro"), 3)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))

# --------------------------------
# 8) Compare TF-IDF preprocessing choices
# Experiment A: Unigrams only
# Experiment B: Unigrams + Bigrams
# Use the same Logistic Regression model and same split.
# --------------------------------

experiments = {
    "Unigrams (1,1)": (1, 1),
    "Unigrams + Bigrams (1,2)": (1, 2)
}

print("\n=== 8) TF-IDF PREPROCESSING COMPARISON ===")

for experiment_name, ngram in experiments.items():

    experiment_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=ngram,
            min_df=2
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    experiment_model.fit(X_train, y_train)

    predictions = experiment_model.predict(X_test)

    print("\nExperiment:", experiment_name)

    print(
        "Vocabulary size:",
        len(experiment_model.named_steps["tfidf"].vocabulary_)
    )

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions), 3)
    )

    print(
        "Macro F1:",
        round(f1_score(y_test, predictions, average="macro"), 3)
    )

    # 9) COMPARE CLASS WEIGHT

class_weight_options = {
    "Without class_weight": None,
    "With balanced class_weight": "balanced"
}

print("\n=== 9) CLASS WEIGHT COMPARISON ===")

for experiment_name, weight in class_weight_options.items():

    experiment_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2
        )),

        ("model", LogisticRegression(
            max_iter=1000,
            class_weight=weight,
            random_state=RANDOM_STATE
        ))
    ])

    experiment_model.fit(X_train, y_train)

    predictions = experiment_model.predict(X_test)

    print("\nExperiment:", experiment_name)

    print("Accuracy:",
          round(accuracy_score(y_test, predictions), 3))

    print("Macro F1:",
          round(f1_score(y_test, predictions, average="macro"), 3))


# 10) CONFUSION MATRIX

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Use the best current model: Balanced Logistic Regression
best_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

best_model.fit(X_train, y_train)

best_predictions = best_model.predict(X_test)

# Create confusion matrix
class_names = ["Negative", "Neutral", "Positive", "Unclear"]

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=class_names
)

print("\n=== 10) CONFUSION MATRIX ===")
print(cm)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Somali Sentiment Analysis - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()



# 12) RANDOM OVERSAMPLING

from imblearn.over_sampling import RandomOverSampler
from collections import Counter

print("\n=== 12) RANDOM OVERSAMPLING ===")

print("Before oversampling:")
print(Counter(y_train))

# Apply oversampling to training data only
oversampler = RandomOverSampler(random_state=42)

X_train_resampled, y_train_resampled = oversampler.fit_resample(
    X_train.to_frame(),
    y_train
)

# Convert text column back to Series
X_train_resampled = X_train_resampled["text"]

print("\nAfter oversampling:")
print(Counter(y_train_resampled))

print("\nOriginal training size:", len(X_train))
print("New training size:", len(X_train_resampled))
print("Testing size (unchanged):", len(X_test))



# 13) TF-IDF + LOGISTIC REGRESSION WITH OVERSAMPLING

print("\n=== 13) LOGISTIC REGRESSION WITH OVERSAMPLING ===")

oversampled_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("model", LogisticRegression(
        max_iter=1000,
        class_weight=None,
        random_state=RANDOM_STATE
    ))
])

# Train using oversampled training data
oversampled_model.fit(
    X_train_resampled,
    y_train_resampled
)

# Predict using original test data
oversampled_predictions = oversampled_model.predict(X_test)

# Evaluate
oversampled_accuracy = accuracy_score(
    y_test,
    oversampled_predictions
)

oversampled_f1 = f1_score(
    y_test,
    oversampled_predictions,
    average="macro"
)

print("Vocabulary size:",
      len(oversampled_model.named_steps["tfidf"].vocabulary_))

print("Oversampled Accuracy:",
      round(oversampled_accuracy, 3))

print("Oversampled Macro F1:",
      round(oversampled_f1, 3))

print("\nClassification Report:")
print(classification_report(
    y_test,
    oversampled_predictions,
    zero_division=0
))

# 14) RANDOM UNDERSAMPLING

from imblearn.under_sampling import RandomUnderSampler

print("\n=== 14) RANDOM UNDERSAMPLING ===")

print("Before undersampling:")
print(Counter(y_train))

undersampler = RandomUnderSampler(random_state=42)

X_train_under, y_train_under = undersampler.fit_resample(
    X_train.to_frame(),
    y_train
)

X_train_under = X_train_under["text"]

print("\nAfter undersampling:")
print(Counter(y_train_under))

print("\nOriginal training size:", len(X_train))
print("New training size:", len(X_train_under))


# 15) LOGISTIC REGRESSION WITH UNDERSAMPLING

print("\n=== 15) LOGISTIC REGRESSION WITH UNDERSAMPLING ===")

undersampled_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("model", LogisticRegression(
        max_iter=1000,
        class_weight=None,
        random_state=RANDOM_STATE
    ))
])

# Train using undersampled data
undersampled_model.fit(
    X_train_under,
    y_train_under
)

# Predict on the original test data
undersampled_predictions = undersampled_model.predict(X_test)

# Evaluate
undersampled_accuracy = accuracy_score(
    y_test,
    undersampled_predictions
)

undersampled_f1 = f1_score(
    y_test,
    undersampled_predictions,
    average="macro"
)

print("Vocabulary size:",
      len(undersampled_model.named_steps["tfidf"].vocabulary_))

print("Undersampled Accuracy:",
      round(undersampled_accuracy, 3))

print("Undersampled Macro F1:",
      round(undersampled_f1, 3))

print("\nClassification Report:")
print(classification_report(
    y_test,
    undersampled_predictions,
    zero_division=0
))



# 16) ERROR ANALYSIS - 20 EXAMPLES

error_analysis = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": best_predictions
})

errors = error_analysis[
    error_analysis["actual"] != error_analysis["predicted"]
]

print("\n=== 16) ERROR ANALYSIS ===")
print("Total errors:", len(errors))

print("\n=== 20 INCORRECT PREDICTIONS ===")

for i, (_, row) in enumerate(errors.head(20).iterrows(), 1):
    print(f"\nExample {i}")
    print("Text:", row["text"])
    print("Actual:", row["actual"])
    print("Predicted:", row["predicted"])




# 17) CHARACTER-LEVEL TF-IDF + LOGISTIC REGRESSION

print("\n=== 17) CHARACTER TF-IDF ===")

char_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True
    )),

    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=1.0,
        random_state=RANDOM_STATE
    ))
])

# Train model
char_model.fit(X_train, y_train)

# Predict on test data
char_predictions = char_model.predict(X_test)

# Evaluate
char_accuracy = accuracy_score(
    y_test,
    char_predictions
)

char_f1 = f1_score(
    y_test,
    char_predictions,
    average="macro"
)

print("Vocabulary size:",
      len(char_model.named_steps["tfidf"].vocabulary_))

print("Character TF-IDF Accuracy:",
      round(char_accuracy, 3))

print("Character TF-IDF Macro F1:",
      round(char_f1, 3))

print("\nClassification Report:")

print(classification_report(
    y_test,
    char_predictions,
    zero_division=0
))



# 18) CHARACTER TF-IDF + LINEAR SVM

print("\n=== 18) CHARACTER TF-IDF + LINEAR SVM ===")

char_svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True
    )),

    ("model", LinearSVC(
        class_weight="balanced",
        C=1.0,
        random_state=RANDOM_STATE
    ))
])

# Train
char_svm_model.fit(X_train, y_train)

# Predict
char_svm_predictions = char_svm_model.predict(X_test)

# Evaluate
print("Accuracy:",
      round(accuracy_score(y_test, char_svm_predictions), 3))

print("Macro F1:",
      round(f1_score(
          y_test,
          char_svm_predictions,
          average="macro"
      ), 3))

print("\nClassification Report:")
print(classification_report(
    y_test,
    char_svm_predictions,
    zero_division=0
))





# 19) CREATE TRAINING AND VALIDATION SET

from sklearn.model_selection import train_test_split

X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("\n=== 19) TRAIN / VALIDATION SPLIT ===")

print("Training samples:", len(X_train_new))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

# 20) CHARACTER TF-IDF + LOGISTIC REGRESSION
# VALIDATION EVALUATION

char_lr_val_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True
    )),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=1.0,
        random_state=RANDOM_STATE
    ))
])

# Train on training subset
char_lr_val_model.fit(X_train_new, y_train_new)

# Predict validation data
val_predictions = char_lr_val_model.predict(X_val)

print("\n=== 20) CHARACTER LOGISTIC REGRESSION - VALIDATION ===")

print("Accuracy:",
      round(accuracy_score(y_val, val_predictions), 3))

print("Macro F1:",
      round(f1_score(y_val, val_predictions, average="macro"), 3))

print("\nClassification Report:")
print(classification_report(
    y_val,
    val_predictions,
    zero_division=0
))


# 21) TUNE C - CHARACTER LOGISTIC REGRESSION

C_values = [0.1, 0.5, 1.0, 2.0]

best_c = None
best_macro_f1 = 0

print("\n=== 21) TUNING C ===")

for c in C_values:

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=c,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(X_train_new, y_train_new)

    predictions = model.predict(X_val)

    acc = accuracy_score(y_val, predictions)
    macro = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print(f"C={c} | Accuracy={acc:.3f} | Macro F1={macro:.3f}")

    if macro > best_macro_f1:
        best_macro_f1 = macro
        best_c = c

print("\nBest C:", best_c)
print("Best Validation Macro F1:", round(best_macro_f1, 3))


# 22) FURTHER C TUNING

C_values = [3.0, 5.0, 10.0]

best_c_22 = None
best_macro_f1_22 = 0

print("\n=== 22) FURTHER C TUNING ===")

for c in C_values:

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=c,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(X_train_new, y_train_new)

    predictions = model.predict(X_val)

    acc = accuracy_score(y_val, predictions)
    macro = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print(f"C={c} | Accuracy={acc:.3f} | Macro F1={macro:.3f}")

    if macro > best_macro_f1_22:
        best_macro_f1_22 = macro
        best_c_22 = c

print("\nBest C in Step 22:", best_c_22)
print("Best Macro F1:", round(best_macro_f1_22, 3))



# 23) TUNE CHARACTER N-GRAM RANGE

ngram_options = [(2, 5), (3, 5), (3, 6), (2, 6)]

best_ngram = None
best_ngram_f1 = 0

print("\n=== 23) CHARACTER N-GRAM TUNING ===")

for ngram in ngram_options:

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram,
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=3.0,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(X_train_new, y_train_new)

    predictions = model.predict(X_val)

    acc = accuracy_score(y_val, predictions)
    macro = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print(
        f"N-gram={ngram} | "
        f"Accuracy={acc:.3f} | "
        f"Macro F1={macro:.3f}"
    )

    if macro > best_ngram_f1:
        best_ngram_f1 = macro
        best_ngram = ngram

print("\nBest N-gram:", best_ngram)
print("Best Validation Macro F1:", round(best_ngram_f1, 3))


# 24) TUNE MAX FEATURES

feature_options = [30000, 50000, 70000]

best_features = None
best_features_f1 = 0

print("\n=== 24) MAX FEATURES TUNING ===")

for features in feature_options:

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=features,
            sublinear_tf=True
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=3.0,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(X_train_new, y_train_new)

    predictions = model.predict(X_val)

    acc = accuracy_score(y_val, predictions)
    macro = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print(
        f"Features={features} | "
        f"Accuracy={acc:.3f} | "
        f"Macro F1={macro:.3f}"
    )

    if macro > best_features_f1:
        best_features_f1 = macro
        best_features = features

print("\nBest max_features:", best_features)
print("Best Validation Macro F1:", round(best_features_f1, 3))

# 25) BEST CONFIGURATION - VALIDATION EVALUATION

best_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True
    )),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=3.0,
        random_state=RANDOM_STATE
    ))
])

best_model.fit(X_train_new, y_train_new)

best_val_predictions = best_model.predict(X_val)

print("\n=== 25) BEST MODEL VALIDATION REPORT ===")

print("Accuracy:",
      round(accuracy_score(y_val, best_val_predictions), 3))

print("Macro F1:",
      round(f1_score(
          y_val,
          best_val_predictions,
          average="macro"
      ), 3))

print("\nClassification Report:")

print(classification_report(
    y_val,
    best_val_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_val,
    best_val_predictions,
    labels=["Negative", "Neutral", "Positive", "Unclear"]
))


# 26) FINAL MODEL TRAINING AND TEST EVALUATION

print("\n=== 26) FINAL MODEL TEST EVALUATION ===")

final_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True
    )),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=3.0,
        random_state=RANDOM_STATE
    ))
])

# Train using all original training data
final_model.fit(X_train, y_train)

# Predict the untouched test data
final_predictions = final_model.predict(X_test)

print("Test Accuracy:",
      round(accuracy_score(y_test, final_predictions), 3))

print("Test Macro F1:",
      round(f1_score(
          y_test,
          final_predictions,
          average="macro"
      ), 3))

print("\nFinal Classification Report:")

print(classification_report(
    y_test,
    final_predictions,
    zero_division=0
))

print("\nFinal Confusion Matrix:")

print(confusion_matrix(
    y_test,
    final_predictions,
    labels=["Negative", "Neutral", "Positive", "Unclear"]
))


# 27) SAVE FINAL MODEL

import joblib

joblib.dump(final_model, "somali_sentiment_model.pkl")

print("\n=== 27) MODEL SAVED ===")
print("Saved file: somali_sentiment_model.pkl")


# 28) SANITY CHECK - NEW TEXTS

print("\n=== 28) SANITY CHECK ===")

new_texts = [
    "Waxaan aad ugu faraxsanahay horumarka aan sameeyay, dadaalkaygiina wuxuu ii horseeday guul weyn.",

    "Aad ayaan uga xumahay adeegga aan helay maanta, shaqaaluhuna si wanaagsan iima aysan la dhaqmin.",

    "Jaamacaddu waxay maanta qabatay kulan ay ardayda iyo macallimiintu kaga wada hadleen qorshaha waxbarashada."
]

new_predictions = final_model.predict(new_texts)

for text, prediction in zip(new_texts, new_predictions):
    print("\nText:", text)
    print("Predicted sentiment:", prediction)

# 29) FINAL MODEL ERROR ANALYSIS

print("\n=== 29) FINAL MODEL ERROR ANALYSIS ===")

error_df = pd.DataFrame({
    "text": X_test.reset_index(drop=True),
    "actual": y_test.reset_index(drop=True),
    "predicted": final_predictions
})

mistakes = error_df[
    error_df["actual"] != error_df["predicted"]
]

print("Total mistakes:", len(mistakes))

print("\nFirst 10 mistakes:")
print(mistakes.head(10).to_string(index=False))




# 30) MODEL COMPARISON TABLE

print("\n=== 30) MODEL COMPARISON TABLE ===")

import pandas as pd

comparison_data = [
    {
        "Model": "Dummy Classifier",
        "Representation": "None",
        "Evaluation": "Test",
        "Accuracy": 0.429,
        "Macro F1": None
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Word TF-IDF (1,2)",
        "Evaluation": "Test",
        "Accuracy": 0.441,
        "Macro F1": 0.421
    },
    {
        "Model": "Multinomial Naive Bayes",
        "Representation": "Word TF-IDF (1,2)",
        "Evaluation": "Test",
        "Accuracy": 0.450,
        "Macro F1": 0.202
    },
    {
        "Model": "Linear SVC",
        "Representation": "Word TF-IDF (1,2)",
        "Evaluation": "Test",
        "Accuracy": 0.454,
        "Macro F1": 0.415
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Word TF-IDF (1,1)",
        "Evaluation": "Test",
        "Accuracy": 0.437,
        "Macro F1": 0.415
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Word TF-IDF, no class weight",
        "Evaluation": "Test",
        "Accuracy": 0.471,
        "Macro F1": 0.344
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Word TF-IDF + Oversampling",
        "Evaluation": "Test",
        "Accuracy": 0.457,
        "Macro F1": 0.385
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Word TF-IDF + Undersampling",
        "Evaluation": "Test",
        "Accuracy": 0.411,
        "Macro F1": 0.404
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Character TF-IDF (3,5)",
        "Evaluation": "Test",
        "Accuracy": 0.527,
        "Macro F1": 0.510
    },
    {
        "Model": "Linear SVC",
        "Representation": "Character TF-IDF (3,5)",
        "Evaluation": "Test",
        "Accuracy": 0.515,
        "Macro F1": 0.479
    },
    {
        "Model": "Logistic Regression",
        "Representation": "Character TF-IDF (2,5), C=3",
        "Evaluation": "Validation",
        "Accuracy": 0.511,
        "Macro F1": 0.483
    },
    {
        "Model": "Final Logistic Regression",
        "Representation": "Character TF-IDF (2,5), C=3",
        "Evaluation": "Test",
        "Accuracy": 0.521,
        "Macro F1": 0.496
    }
]

comparison_df = pd.DataFrame(comparison_data)

print(
    comparison_df.sort_values(
        by="Macro F1",
        ascending=False,
        na_position="last"
    ).to_string(index=False)
)












