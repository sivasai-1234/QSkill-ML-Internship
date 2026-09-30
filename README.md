<div align="center">

# 🌱 QSkill AI & Machine Learning Internship

**Two end-to-end ML pipelines, built, evaluated, and documented from scratch.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-2E8B57?style=flat-square)
![Duration](https://img.shields.io/badge/Duration-May–Jul%202026-9C6F00?style=flat-square)
![Certificate](https://img.shields.io/badge/Certificate-qsai2026061761-6A4C93?style=flat-square)

</div>

---

### 👤 Intern

| | |
|---|---|
| **Name** | Moddolla Siva Sai |
| **Role** | AI/ML Intern |
| **Duration** | 1 May 2026 – 1 July 2026 (2 months, on-site) |
| **Organization** | QSkill — a program of SR India, run by Squarcell Resource India Pvt. Ltd. |
| **Certificate ID** | `qsai2026061761` |
| **Repo** | [`QSkill-ML-Internship`](https://github.com/sivasai-1234/QSkill-ML-Internship) |

---

## 📑 Table of Contents

- [About QSkill / SR India](#-about-qskill--sr-india)
- [Internship Overview](#-internship-overview)
- [Task 1 — Iris Flower Classification](#-task-1-iris-flower-classification)
- [Task 2 — Spam Mail Detector](#-task-2-spam-mail-detector)
- [Key Learnings](#-key-learnings)
- [Certification](#-certification)
- [Next Steps](#-next-steps)
- [References](#-references)

---

## 🏢 About QSkill / SR India

> QSkill is the skill-development and internship arm of **SR India** — *"Empowering Workforces, Elevating Success"* — operated by **Squarcell Resource India Pvt. Ltd.**, an **ISO 9001:2015** certified company recognised under **Startup India**. QSkill runs on-site internship programs, including AI/ML, and issues a certificate and letter of recommendation on completion.

| 🌐 Web | ✉️ Email | 📍 Offices |
|---|---|---|
| [qskill.in](https://qskill.in) · [srindia.co](https://srindia.co) | career@squarcell.com | Kolkata · Navi Mumbai · New Delhi |

---

## 🚀 Internship Overview

Over two months, two complete, end-to-end machine learning pipelines were built, evaluated and documented:

| # | Project | Type | Best Result |
|:-:|---|---|---|
| 1️⃣ | **Iris Flower Classification** | Multi-class classification | 🎯 **93.3%** test accuracy (28/30 correct) |
| 2️⃣ | **Spam Mail Detector** | Binary text classification | 📈 **0.992 ROC AUC** (Naive Bayes) |

Both projects follow the same workflow:

```
Data Loading → EDA → Preprocessing → Train/Test Split → Model Training
→ Cross-Validated Evaluation → Best-Model Selection → Prediction on New Data
```

**🛠️ Tech stack:** `Python 3` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn`

Notebooks were later upgraded to portfolio quality with **XGBoost**, `GridSearchCV`, scikit-learn `Pipeline`s, and advanced TF-IDF, and pushed to the [`QSkill-ML-Internship`](https://github.com/sivasai-1234/QSkill-ML-Internship) GitHub repository.

---

## 🌸 Task 1: Iris Flower Classification

**Goal:** Predict the species (*Setosa*, *Versicolor*, *Virginica*) from sepal and petal measurements.

<details>
<summary><strong>📂 Dataset & Approach</strong> (click to expand)</summary>

- **Dataset:** UCI Iris dataset (via scikit-learn) — 150 samples, 4 features, 3 balanced classes
- **EDA:** scatter plots (petal/sepal length vs width), feature distribution histograms, correlation heatmap
- **Preprocessing:** stratified 80/20 train-test split, `StandardScaler`
- **Models compared:** Logistic Regression · K-Nearest Neighbors · Decision Tree · Random Forest
- **Evaluation:** accuracy, precision, recall, F1-score, 5-fold stratified cross-validation, confusion matrix, Random Forest feature importance

</details>

**📊 Results**

| Model | Test Accuracy |
|---|:-:|
| Logistic Regression | 93.3% |
| K-Nearest Neighbors | 93.3% |
| Decision Tree | 93.3% |
| Random Forest | 90.0% |

> ✅ The best model misclassified only **2 of 30** test samples (one Versicolor↔Virginica pair) — Setosa was perfectly separated.

**🖼️ Generated outputs:** `iris_scatter_plots.png` · `iris_feature_distributions.png` · `iris_correlation_heatmap.png` · `iris_model_comparison.png` · `iris_cv_comparison.png` · `iris_confusion_matrix.png` · `iris_feature_importance.png`

---

## 📩 Task 2: Spam Mail Detector

**Goal:** Classify SMS messages as **spam** or **ham** (legitimate).

<details>
<summary><strong>📂 Dataset & Approach</strong> (click to expand)</summary>

- **Dataset:** UCI SMS Spam Collection v1.0
- **EDA:** class balance (spam vs ham), message-length distribution
- **Preprocessing:** lowercasing, punctuation/digit removal, whitespace collapsing
- **Feature extraction:** TF-IDF — 3,000 terms, unigrams + bigrams, sublinear term frequency
- **Models compared:** Multinomial Naive Bayes · Logistic Regression · Linear SVC (calibrated for probabilities)
- **Evaluation:** accuracy, precision, recall, F1-score (primary metric — spam is the minority class), 5-fold cross-validation, confusion matrix, ROC curves, top spam-indicator words

</details>

**📊 Results**

| Model | ROC AUC |
|---|:-:|
| 🥇 Naive Bayes | **0.992** |
| 🥈 Linear SVC | 0.987 |
| 🥉 Logistic Regression | 0.985 |

> ✅ All three models separated spam from ham very well.

**🖼️ Generated outputs:** `spam_eda.png` · `spam_model_comparison.png` · `spam_cv_comparison.png` · `spam_confusion_matrix.png` · `spam_roc_curves.png` · `spam_top_words.png`

---

## 💡 Key Learnings

- 🔄 Running a complete ML workflow end to end: EDA → preprocessing → training → evaluation → prediction on new data
- ⚖️ Comparing models fairly using cross-validation rather than a single test split
- 🎯 Picking the right metric for the problem (F1 over accuracy for imbalanced spam data)
- ✏️ Turning text into numeric features with TF-IDF, and why `LinearSVC` scales better than an RBF-kernel SVM on sparse text data
- 📈 Communicating results with confusion matrices, ROC curves, and feature-importance plots

---

## 🎓 Certification

- 🏆 **Certificate of Completion** — QSkill On-Site Internship Program in AI/ML, ID `qsai2026061761`, issued 5 July 2026
- ✉️ **Letter of Recommendation**, signed by Subhajit Roy, Co-founder, SR India

---

## 🔭 Next Steps

- [ ] Hyperparameter tuning (`GridSearchCV`) across both projects
- [ ] Testing on larger, real-world datasets
- [ ] Exploring deep learning approaches
- [ ] Deploying a model as a web app (e.g., Streamlit) for live predictions

---

## 📚 References

1. Almeida, T. & Hidalgo, J. — *SMS Spam Collection v.1*, UCI Machine Learning Repository
2. Kaggle — *SMS Spam Collection Dataset* (`uciml/sms-spam-collection-dataset`)
3. Fisher, R.A. — Iris dataset, UCI Machine Learning Repository
4. Pedregosa et al. — *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011
5. [scikit-learn documentation](https://scikit-learn.org) — `TfidfVectorizer`, `MultinomialNB`, `LinearSVC`

---

<div align="center">

*Prepared by **Moddolla Siva Sai** — QSkill AI/ML Internship, May–July 2026*

</div>
