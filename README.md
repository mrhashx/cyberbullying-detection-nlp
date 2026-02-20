# Cyberbullying and Offensive Language Detection using Advanced NLP

[cite_start]This repository contains an end-to-end **Natural Language Processing (NLP)** and Machine Learning pipeline designed to detect cyberbullying, hate speech, and offensive language within social media comments[cite: 38, 39, 40]. [cite_start]Built upon a curated textual dataset, this architecture implements semantic text normalization, high-dimensional TF-IDF feature engineering, and robust classification filtering[cite: 57, 59, 68, 73].

[cite_start]The project explicitly benchmarks probabilistic and maximum-margin classifiers to deliver highly accurate sentiment-based content moderation[cite: 48, 81].

---

## 🚀 Pipeline Architecture & Methodology

### 1. Text Preprocessing & Cleaning
[cite_start]To handle noisy, informal, and unformatted social media text, an optimized text-cleaning pipeline was deployed[cite: 37, 38, 68]:
- [cite_start]**Case Standardization:** Converted all text data to lowercase to avoid redundant vocabulary weights[cite: 68, 291].
- [cite_start]**Noise Stripping:** Utilized Regular Expressions (Regex) to purge digits, URLs, and special characters, alongside high-speed punctuation stripping[cite: 68, 295].
- [cite_start]**Stopword Pruning:** Removed common English stopwords via NLTK to retain only dense, informative keywords[cite: 59, 69, 293].
- [cite_start]**Morphological Stemming:** Deployed the **Porter Stemmer** to reduce modified words back to their base semantic forms, significantly shrinking the feature space dimension[cite: 59, 70, 294].

### 2. Feature Engineering: Bigram TF-IDF
[cite_start]Cleaned textual tokens were mapped into a structured mathematical space via a finely tuned **TfidfVectorizer**[cite: 57, 73, 298]:
- [cite_start]**N-gram Range:** Configured to `(1, 2)` to extract both individual words (unigrams) and adjacent word pairs (bigrams), which is critical for capturing toxic context[cite: 76].
- [cite_start]**Sublinear TF Scaling:** Applied sublinear scaling ($1 + \log(tf)$) to normalize word frequency and prevent exceptionally long comments from biasing the classification boundaries[cite: 78].
- [cite_start]**Dimensionality Constraint:** Configured to capture the top 20,000 features for computational efficiency[cite: 75].

---

## 📊 Performance Benchmarking & Evaluation

[cite_start]The feature matrix was rigorously evaluated across three classic machine learning architectures: **Multinomial Naive Bayes (NB)**, **Logistic Regression (LR)**, and **Linear Support Vector Machine (Linear SVM)**[cite: 48, 57, 81].

### Model Metrics Summary
- [cite_start]**Linear SVM** emerged as the top-performing model, achieving a dominant **Accuracy of 86.54%** alongside well-balanced Precision, Recall, and F1-Scores[cite: 50, 84, 93].
- [cite_start]**Logistic Regression** delivered highly competitive results (**85.80% Accuracy**), showcasing excellent calibration in high-dimensional sparse text vectors[cite: 83, 93].
- [cite_start]**Multinomial Naive Bayes** functioned as an ultra-fast probabilistic baseline, achieving a reliable score of **82.52%**[cite: 82].

<p align="center">
  <img src="images/model_comparison.png" width="80%" alt="Model Evaluation Metrics" />
</p>

---

## 📈 Error Analysis & Visualizations

### Confusion Matrices & Classification Behavior
[cite_start]The detailed confusion matrices computed across the models demonstrate the pipeline's high true-positive rate in distinguishing safe text from toxic text[cite: 60, 97]. [cite_start]Minor errors typically involve mixed sentiment indicators or subtle sarcasm, where words overlap heavily across both classes[cite: 98].

<p align="center">
  <img src="images/confusion_matrices.png" width="85%" alt="Confusion Matrices Benchmarking" />
</p>

---

## 💻 How to Run This Project

Follow these steps to clone the repository and execute the classification suite locally:

### 1. Clone the Repository
```bash
git clone [https://github.com/mrhashx/cyberbullying-detection-nlp.git](https://github.com/mrhashx/cyberbullying-detection-nlp.git)
cd cyberbullying-detection-nlp
```

### 2. Install Required Dependencies
```Bash
pip install numpy pandas matplotlib seaborn nltk scikit-learn
```
### 3. Run the Detection Pipeline
Execute the main script to process the dataset, train all three models, and output evaluation reports:

```Bash
python final.py
```

## 🛠️ Tech Stack & Frameworks
Language: Python 3.x

Data Structuring: Pandas, NumPy

NLP Engine: NLTK (Stopwords, PorterStemmer)

Machine Learning Suite: Scikit-Learn (TfidfVectorizer, LinearSVC, LogisticRegression, MultinomialNB)

Visual Analytics: Matplotlib, Seaborn

Note: This cyberbullying prevention pipeline was successfully designed, tested, and cataloged in February 2026.