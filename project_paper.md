# Somali Sentiment Analysis: A Four-Class Text Classification Study

## Abstract

This project investigates machine-learning methods for classifying Somali-language text into four categories: Negative, Neutral, Positive, and Unclear. The processed local corpus contains 4,984 text records. After data preparation and exploratory analysis, word-level and character-level TF-IDF representations were evaluated with several classical classifiers. The selected model is a Logistic Regression classifier using character-level TF-IDF features. Its recorded test accuracy is 0.521 and its Macro F1-score is 0.496. The results indicate that character n-grams were more effective than the tested word-level representations, but performance remains moderate. The study discusses class-level results, common error patterns, dataset provenance, and evaluation limitations.

## 1. Problem and motivation

Sentiment analysis is a natural language processing task that attempts to identify the expressed attitude or polarity in text. It can be useful for understanding opinions, feedback, and public discussion. However, building sentiment-analysis systems for Somali presents challenges, including spelling variation, morphology, dialect differences, context dependence, and limited labeled resources.

The objective of this project is to build and evaluate a model that assigns one of four labels to a Somali text:

- **Negative**
- **Neutral**
- **Positive**
- **Unclear**

This is a supervised multiclass text-classification problem. The goal is not to claim that a model understands every Somali expression, but to evaluate how well classical machine-learning methods learn patterns from the available labeled examples.

## 2. Dataset and preprocessing

### 2.1 Dataset source

The original source identified for the corpus is the Hugging Face dataset **Somali Sentiment Corpus** by Mich-Seth Owusu (2025):

https://huggingface.co/datasets/michsethowusu/somali-sentiments-corpus

The dataset card reports 1,500,000 examples, two original fields (`Somali` and `sentiment`), and two original sentiment classes (Positive and Negative). It states that labels were generated from English meanings using `distilbert-base-uncased-finetuned-sst-2-english`. The card lists the MIT License.

### 2.2 Local project data

The local raw CSV supplied for this project contains 4,985 rows and the columns `Somali`, `sentiment`, `label`, `text_length`, and `word_count`. The processed CSV contains 4,984 rows and the columns `text` and `sentiment`.

An important provenance distinction must be preserved: the local cleaned target corresponds to the raw file's `label` column, not its `sentiment` column. The two raw columns differ in 3,678 rows. The local processed corpus contains four classes, whereas the original Hugging Face dataset card documents only Positive and Negative. The exact intermediate steps by which the local four-class version was derived are not fully recorded in the available project files. Consequently, the four-class corpus is described here as the local project version, not as the original dataset's label scheme.

### 2.3 Data quality and class distribution

The processed file contains 4,984 rows. The supplied checks found no missing text or labels, no empty text records, and no duplicate texts.

| Class | Count | Percentage |
|---|---:|---:|
| Neutral | 2,139 | 42.90% |
| Unclear | 1,057 | 21.20% |
| Negative | 938 | 18.82% |
| Positive | 850 | 17.05% |

The class distribution is not perfectly balanced. Neutral is the largest class, while Positive is the smallest. This matters when interpreting overall accuracy, so Macro F1 and per-class precision and recall are also reported.

### 2.4 Preprocessing and split

The organized preprocessing script reads Somali text from the raw `Somali` field and uses `label` as the target. It applies text cleaning, removes invalid records and duplicates, and saves a processed file. Duplicate removal takes place before the train/test split.

The recorded stratified split uses 70% training data and 30% test data, with `random_state=42`. This produced 3,488 training examples and 1,496 test examples. A validation subset of 698 examples was later separated from the training portion for model and hyperparameter selection. The vectorizer is fitted on training data rather than on the full dataset to avoid fitting text features using test examples.

## 3. Modeling approaches

The experiments compare a baseline and several traditional machine-learning approaches. Text was represented using TF-IDF, which assigns weights to terms or character sequences according to their importance in the corpus.

The tested approaches included:

1. Dummy Classifier baseline.
2. Word-level TF-IDF with unigrams and bigrams, paired with Logistic Regression.
3. Word-level TF-IDF with Multinomial Naive Bayes.
4. Word-level TF-IDF with LinearSVC.
5. Character-level TF-IDF with Logistic Regression.
6. Character-level TF-IDF with LinearSVC.
7. Additional Logistic Regression experiments using class weighting, oversampling, undersampling, and different n-gram settings.

Character-level TF-IDF was useful because it can represent subword patterns rather than depending only on exact whole-word matches. This may help when Somali text contains spelling variation or different word forms.

The selected pipeline uses character TF-IDF with `ngram_range=(2, 5)`, `min_df=2`, `max_features=50000`, and `sublinear_tf=True`, followed by Logistic Regression with `C=3`, `class_weight="balanced"`, and `max_iter=2000`.

The final configuration was selected using validation Macro F1. It was not selected simply because it had the highest recorded test score.

## 4. Results and discussion

### 4.1 Model comparison

The recorded experiments showed that character-level TF-IDF performed better than the tested word-level TF-IDF configurations. Selected recorded comparisons are shown below.

| Model | Representation | Evaluation | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Logistic Regression | Character TF-IDF (3,5) | Test | 0.527 | 0.510 |
| **Final Logistic Regression** | **Character TF-IDF (2,5), C=3** | **Test** | **0.521** | **0.496** |
| Final configuration | Character TF-IDF (2,5), C=3 | Validation | 0.511 | 0.483 |
| LinearSVC | Character TF-IDF (3,5) | Test | 0.515 | 0.479 |
| Logistic Regression | Word TF-IDF (1,2) | Test | 0.441 | 0.421 |
| LinearSVC | Word TF-IDF (1,2) | Test | 0.454 | 0.415 |
| Multinomial Naive Bayes | Word TF-IDF (1,2) | Test | 0.450 | 0.202 |
| Dummy Classifier | None | Test | 0.429 | — |

These rows summarize previously recorded experiments. They are not a perfectly controlled comparison of one frozen pipeline because some exploratory runs varied preprocessing and class-handling choices. The final model was chosen using validation results.

### 4.2 Final model metrics

The selected model's recorded test accuracy is **0.521**, with a **Macro F1-score of 0.496**.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.43 | 0.44 | 0.44 | 282 |
| Neutral | 0.61 | 0.59 | 0.60 | 642 |
| Positive | 0.44 | 0.46 | 0.45 | 255 |
| Unclear | 0.49 | 0.51 | 0.50 | 317 |

The model performs best on Neutral examples. Performance is lower for Negative and Positive. The difference between accuracy and Macro F1 also shows why a single overall accuracy value is not enough to describe a four-class model.

The recorded confusion matrix is:

| Actual \ Predicted | Negative | Neutral | Positive | Unclear |
|---|---:|---:|---:|---:|
| Negative | 123 | 86 | 36 | 37 |
| Neutral | 88 | 376 | 75 | 103 |
| Positive | 32 | 74 | 117 | 32 |
| Unclear | 40 | 77 | 37 | 163 |

## 5. Error analysis

The final evaluation recorded 717 incorrect predictions out of 1,496 test examples. Reviewing the recorded examples suggests several recurring sources of difficulty:

- **Context dependence:** A phrase can appear positive or negative in isolation but communicate a different meaning in its full context.
- **News and factual reporting:** A sentence may describe an event without expressing the writer's personal sentiment. The model may still associate particular words with a sentiment class.
- **Negation and complex sentence structure:** The presence of a positive or negative word does not always determine the polarity of the complete sentence.
- **Ambiguous or incomplete text:** Headlines, fragments, and short expressions can be difficult to assign confidently to one of the four classes.
- **Topic words versus sentiment:** Words associated with a topic may influence the prediction even when the sentence's actual sentiment is different.

Examples observed among the recorded errors include a factual report about a meeting being predicted as Positive, and a text containing the phrase “bisha barakaysan” being predicted as Positive even though its broader function was neutral reporting. These examples illustrate how a model can learn lexical associations without fully interpreting communicative intent.

The error analysis is descriptive. It does not establish that every error has the same cause, and individual examples should be interpreted in their full linguistic context.

## 6. Limitations and lessons learned

Several limitations affect the interpretation of this work.

First, the local processed dataset has 4,984 examples, much fewer than the 1.5 million examples reported by the original Hugging Face dataset card. Second, the original source describes a binary label scheme, while the local project file has four classes. The precise provenance of the local four-class labels should be documented more fully. Third, Somali spelling, dialect, morphology, code-switching, sarcasm, and context create challenges that character n-grams alone cannot solve.

A further evaluation limitation is that the test set was used repeatedly during earlier exploratory experiments. Although the final configuration was selected using validation Macro F1, the test set was not a completely untouched holdout. The reported test performance should therefore be interpreted with caution. A future experiment should reserve a new independent test set and use validation data only for model selection.

The project demonstrates that character-level TF-IDF with Logistic Regression can provide a useful baseline for Somali multiclass sentiment classification. However, the moderate Macro F1 indicates substantial room for improvement. Future work could include a larger, carefully documented four-class dataset, stronger annotation guidelines, language-specific normalization, and contextual Somali or multilingual transformer models.

## References

Owusu, M.-S. (2025). *Somali Sentiment Corpus* [Dataset]. Hugging Face. https://huggingface.co/datasets/michsethowusu/somali-sentiments-corpus

Dataset card license: MIT.
