# ===============================================================================
# TASK 2: SPAM MAIL DETECTOR (IMPROVED)
# Dataset: SMS Spam Collection v1.0 — UCI Machine Learning Repository
# QSkill Internship - Artificial Intelligence & Machine Learning
# ===============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import os
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC          # <-- faster than SVC for text
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc
)

# ── Style ──────────────────────────────────────────────────────────────────────
for style in ["seaborn-v0_8", "seaborn", "default"]:
    try:
        plt.style.use(style)
        break
    except OSError:
        continue

PALETTE = "husl"

print("=" * 70)
print("TASK 2: SPAM MAIL DETECTOR")
print("Dataset: SMS Spam Collection — UCI Machine Learning Repository")
print("=" * 70)

# ── STEP 0: Load dataset ───────────────────────────────────────────────────────
print("\n[STEP 0] LOADING DATASET...")

# Search current directory and script directory
search_paths = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "SMS_SPAM_COLLECTION.csv"),
    "SMS_SPAM_COLLECTION.csv",
    "spam.csv",
]

df = None
for path in search_paths:
    if os.path.exists(path):
        print(f"✓ Found dataset: {path}")
        raw = pd.read_csv(path, encoding="latin-1")
        # Keep only the first two meaningful columns
        raw = raw.iloc[:, :2]
        raw.columns = ["label", "message"]
        df = raw.copy()
        print(f"✓ Loaded {len(df)} messages")
        break

if df is None:
    print("⚠️  Dataset file not found.")
    print("   Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    print("   Save as 'SMS_SPAM_COLLECTION.csv' alongside this script, then re-run.")
    print("\n   Running on built-in sample data for demonstration …\n")

    # Minimal but structurally representative sample
    sample = [
        ("ham",  "Ok I'll be there in 10 minutes"),
        ("ham",  "Are you free this evening?"),
        ("ham",  "Can we reschedule to Thursday?"),
        ("ham",  "Thanks for the help yesterday"),
        ("ham",  "Let me know when you're done"),
        ("ham",  "I'll call you after lunch"),
        ("ham",  "Happy birthday! Hope you have a great day"),
        ("ham",  "The meeting starts at 3 pm"),
        ("ham",  "Could you send me the file please"),
        ("ham",  "On my way, stuck in traffic"),
        ("spam", "WINNER!! You have been selected. Call 09061743810 now"),
        ("spam", "FREE entry 2 a weekly comp to win FA Cup final tkts. Text FA to 87121"),
        ("spam", "Urgent! Your mobile number has won £2000. Call 09066368327"),
        ("spam", "Congratulations! Claim your free iPhone. Click now www.prize.com"),
        ("spam", "IMPORTANT: You have 1 free message. Txt STOP to end"),
        ("spam", "You have been selected for a cash prize. Call 08000930705"),
        ("spam", "LIMITED TIME OFFER! 50% off all calls. Text YES to 85023"),
        ("spam", "Your account has been suspended. Call immediately 08001110110"),
        ("spam", "FREE ringtones! Txt TONE to 81303"),
        ("spam", "SIX chances to win CASH! From 100 to 20000 pounds txt CSH11 to 87575"),
    ] * 15  # 300 messages

    df = pd.DataFrame(sample, columns=["label", "message"])
    print(f"   Sample size: {len(df)} messages")

# ── STEP 1: EDA ───────────────────────────────────────────────────────────────
print("\n[STEP 1] EXPLORATORY DATA ANALYSIS...")

# Normalise label casing
df["label"] = df["label"].str.strip().str.lower()
df = df.dropna(subset=["label", "message"])
df["message"] = df["message"].astype(str)

spam_count = (df["label"] == "spam").sum()
ham_count  = (df["label"] == "ham").sum()
total      = len(df)

print(f"Total messages : {total}")
print(f"Ham            : {ham_count} ({ham_count/total*100:.1f}%)")
print(f"Spam           : {spam_count} ({spam_count/total*100:.1f}%)")
print(f"\nFirst 5 rows:\n{df.head()}")

# Add message length column for EDA
df["msg_length"] = df["message"].apply(len)

# Plot 1 — class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(["Ham", "Spam"], [ham_count, spam_count],
            color=sns.color_palette(PALETTE, 2), edgecolor="black")
axes[0].set_title("Class Distribution", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Count")
axes[0].grid(alpha=0.3, axis="y")
for i, v in enumerate([ham_count, spam_count]):
    axes[0].text(i, v + 5, str(v), ha="center", fontweight="bold")

# Message length distribution
for label, color in zip(["ham", "spam"], sns.color_palette(PALETTE, 2)):
    axes[1].hist(df[df["label"] == label]["msg_length"],
                 bins=40, alpha=0.6, label=label.title(),
                 color=color, edgecolor="black")
axes[1].set_title("Message Length Distribution", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Character count")
axes[1].set_ylabel("Frequency")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("spam_eda.png", dpi=150, bbox_inches="tight")
print("✓ EDA plot saved")

# ── STEP 2: Text Preprocessing ────────────────────────────────────────────────
print("\n[STEP 2] TEXT PREPROCESSING...")

def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation and digits, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned"] = df["message"].apply(preprocess_text)
df = df[df["cleaned"].str.strip() != ""]   # drop empties

print("Sample before/after cleaning:")
for _, row in df.head(3).iterrows():
    print(f"  Original : {row['message']}")
    print(f"  Cleaned  : {row['cleaned']}\n")

# Binary label
df["label_bin"] = df["label"].map({"ham": 0, "spam": 1})
print(f"✓ Labels encoded: ham=0, spam=1 | {len(df)} messages remaining")

# ── STEP 3: TF-IDF Feature Extraction ────────────────────────────────────────
print("\n[STEP 3] FEATURE EXTRACTION — TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=3000,       # more vocabulary = better recall
    stop_words="english",
    ngram_range=(1, 2),      # unigrams + bigrams
    sublinear_tf=True,       # log(1+tf) dampens very frequent terms
)

X = tfidf.fit_transform(df["cleaned"])
y = df["label_bin"]

print(f"Vocabulary size : {X.shape[1]} terms")
print(f"Feature matrix  : {X.shape}")

# ── STEP 4: Train / test split ────────────────────────────────────────────────
print("\n[STEP 4] SPLITTING DATA (80 / 20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train : {X_train.shape[0]} | Test : {X_test.shape[0]}")

# ── STEP 5: Train models ──────────────────────────────────────────────────────
print("\n[STEP 5] TRAINING MODELS...")

# LinearSVC is much faster than SVC(kernel='rbf') on sparse TF-IDF matrices
# and usually matches or beats it for text classification.
# We wrap it in CalibratedClassifierCV to get predict_proba().
_lsvc = LinearSVC(max_iter=2000, random_state=42)
svc_calibrated = CalibratedClassifierCV(_lsvc, cv=3)

models = {
    "Naive Bayes"        : MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Linear SVC"         : svc_calibrated,
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring="f1", n_jobs=-1)

    results[name] = {
        "model"      : model,
        "predictions": y_pred,
        "accuracy"   : accuracy_score(y_test, y_pred),
        "precision"  : precision_score(y_test, y_pred, zero_division=0),
        "recall"     : recall_score(y_test, y_pred, zero_division=0),
        "f1"         : f1_score(y_test, y_pred, zero_division=0),
        "cv_f1_mean" : cv_scores.mean(),
        "cv_f1_std"  : cv_scores.std(),
    }

    r = results[name]
    print(f"\n  {name}")
    print(f"    Accuracy  : {r['accuracy']:.4f}")
    print(f"    Precision : {r['precision']:.4f}")
    print(f"    Recall    : {r['recall']:.4f}")
    print(f"    F1-Score  : {r['f1']:.4f}")
    print(f"    CV F1     : {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}")

# ── STEP 6: Comparison charts ─────────────────────────────────────────────────
names    = list(results.keys())
metrics  = ["accuracy", "precision", "recall", "f1"]
labels   = ["Accuracy", "Precision", "Recall", "F1-Score"]
x        = np.arange(len(names))
width    = 0.2
colors   = sns.color_palette(PALETTE, 4)

fig, ax = plt.subplots(figsize=(13, 6))
for i, (metric, label) in enumerate(zip(metrics, labels)):
    vals = [results[n][metric] * 100 for n in names]
    bars = ax.bar(x + i * width, vals, width,
                  label=label, color=colors[i], edgecolor="black", alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 112)
ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("spam_model_comparison.png", dpi=150, bbox_inches="tight")
print("\n✓ Model comparison chart saved")

# CV F1 with error bars
fig, ax = plt.subplots(figsize=(10, 5))
cv_means = [results[n]["cv_f1_mean"] * 100 for n in names]
cv_stds  = [results[n]["cv_f1_std"]  * 100 for n in names]
bars = ax.bar(names, cv_means, yerr=cv_stds, capsize=6,
              color=sns.color_palette(PALETTE, len(names)),
              edgecolor="black", alpha=0.85,
              error_kw={"linewidth": 1.5})
for bar, m, s in zip(bars, cv_means, cv_stds):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + s + 0.5,
            f"{m:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("CV F1-Score (%)")
ax.set_ylim(0, 112)
ax.set_title("5-Fold Cross-Validation F1-Score (± Std Dev)", fontsize=13, fontweight="bold")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("spam_cv_comparison.png", dpi=150, bbox_inches="tight")
print("✓ CV comparison chart saved")

# ── STEP 7: Best model ────────────────────────────────────────────────────────
# For spam detection, F1 is the primary metric (balances precision + recall).
# A spam filter that's 99% precise but misses 40% of spam is not good.
best_name  = max(results, key=lambda n: (results[n]["cv_f1_mean"], results[n]["f1"]))
best       = results[best_name]
best_model = best["model"]

print("\n" + "=" * 70)
print(f"🏆 BEST MODEL : {best_name}")
print(f"   Accuracy   : {best['accuracy']:.4f}")
print(f"   Precision  : {best['precision']:.4f}")
print(f"   Recall     : {best['recall']:.4f}")
print(f"   F1-Score   : {best['f1']:.4f}")
print(f"   CV F1      : {best['cv_f1_mean']:.4f} ± {best['cv_f1_std']:.4f}")
print("=" * 70)

print("\n[STEP 7] CLASSIFICATION REPORT:")
print(classification_report(y_test, best["predictions"],
                             target_names=["Ham", "Spam"], digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, best["predictions"])
tn, fp, fn, tp = cm.ravel()
print(f"True Negatives  (Ham  → Ham)  : {tn}")
print(f"False Positives (Ham  → Spam) : {fp}  ← legitimate mail marked as spam")
print(f"False Negatives (Spam → Ham)  : {fn}  ← spam that slipped through")
print(f"True Positives  (Spam → Spam) : {tp}")

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
            linewidths=1, ax=ax,
            annot_kws={"size": 14})
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("spam_confusion_matrix.png", dpi=150, bbox_inches="tight")
print("\n✓ Confusion matrix saved")

# ROC curve (all models)
fig, ax = plt.subplots(figsize=(8, 6))
for name, r in results.items():
    proba = r["model"].predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Spam Detector", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("spam_roc_curves.png", dpi=150, bbox_inches="tight")
print("✓ ROC curves saved")

# Top TF-IDF spam words
print("\n[STEP 8] TOP 15 SPAM INDICATOR WORDS (TF-IDF vocabulary)...")
if hasattr(best_model, "feature_log_prob_"):
    # Naive Bayes: log probability difference
    feature_names = tfidf.get_feature_names_out()
    spam_log_prob  = best_model.feature_log_prob_[1]
    ham_log_prob   = best_model.feature_log_prob_[0]
    diff = spam_log_prob - ham_log_prob
    top_idx = diff.argsort()[-15:][::-1]
    top_words = [(feature_names[i], diff[i]) for i in top_idx]
    print("  (log-prob difference: spam vs ham)")
    for word, score in top_words:
        print(f"  {word:25s} {score:.3f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    words, scores = zip(*top_words)
    ax.barh(words[::-1], scores[::-1],
            color=sns.color_palette("Reds_r", len(words)), edgecolor="black")
    ax.set_xlabel("Log-probability difference (spam − ham)")
    ax.set_title("Top 15 Spam Indicator Words", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig("spam_top_words.png", dpi=150, bbox_inches="tight")
    print("✓ Top spam words chart saved")
else:
    print("  (word importance plot available only for Naive Bayes best model)")

# ── STEP 9: Real-message predictions ─────────────────────────────────────────
print("\n[STEP 9] PREDICTING NEW MESSAGES...")

test_messages = [
    "Hey how are you doing today?",
    "URGENT! You won $1,000,000 — call now!",
    "Thanks for the help yesterday, much appreciated",
    "FREE iPhone 15!!! Click here → www.fake-prize.com",
    "Can we meet tomorrow at 5 pm for coffee?",
    "Congratulations! Claim your free prize — text NOW to 12345",
    "What's up? Need to talk about the project",
    "LIMITED OFFER: Free money — click link now, act fast!!!",
]

print(f"\n{'Message':<50} {'Result':<6} {'HAM':>6} {'SPAM':>6}")
print("-" * 72)
for msg in test_messages:
    cleaned  = preprocess_text(msg)
    features = tfidf.transform([cleaned])
    pred     = best_model.predict(features)[0]
    proba    = best_model.predict_proba(features)[0]
    label    = "SPAM" if pred == 1 else "HAM"
    short    = (msg[:47] + "...") if len(msg) > 50 else msg
    print(f"{short:<50} {label:<6} {proba[0]:>5.1%} {proba[1]:>6.1%}")

# ── Summary ───────────────────────────────────────────────────────────────────
is_real = len(df) >= 5000
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
Dataset      : SMS Spam Collection v1.0 {'(REAL)' if is_real else '(sample demo)'}
Source       : https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
Total msgs   : {len(df)}  (Ham: {ham_count}, Spam: {spam_count})
Split        : 80/20 stratified
Preprocessing: Lowercase, remove punctuation/digits, collapse whitespace
Features     : TF-IDF — 3000 terms, unigrams + bigrams, sublinear TF
Models       : Naive Bayes, Logistic Regression, Linear SVC (calibrated)
Evaluation   : Accuracy / Precision / Recall / F1 + 5-fold CV
Primary KPI  : F1-Score (balances spam recall with ham precision)
Best model   : {best_name}
  Accuracy   : {best['accuracy']*100:.2f}%
  Precision  : {best['precision']*100:.2f}%
  Recall     : {best['recall']*100:.2f}%
  F1-Score   : {best['f1']*100:.2f}%
  CV F1      : {best['cv_f1_mean']*100:.2f}% ± {best['cv_f1_std']*100:.2f}%

Outputs saved:
  spam_eda.png
  spam_model_comparison.png
  spam_cv_comparison.png
  spam_confusion_matrix.png
  spam_roc_curves.png
  spam_top_words.png  (if Naive Bayes is best model)
""")
print("=" * 70)
print("✅ TASK 2: SPAM MAIL DETECTOR — COMPLETE")
print("=" * 70)