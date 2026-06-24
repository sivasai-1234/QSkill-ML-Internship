# ===============================================================================
# TASK 1: IRIS FLOWER CLASSIFICATION (IMPROVED)
# Dataset: UCI Iris Dataset (via scikit-learn)
# QSkill Internship - Artificial Intelligence & Machine Learning
# ===============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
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
print("TASK 1: IRIS FLOWER CLASSIFICATION")
print("Dataset: UCI Iris Dataset (scikit-learn)")
print("=" * 70)

# ── STEP 1: Load dataset ───────────────────────────────────────────────────────
print("\n[STEP 1] LOADING DATASET...")
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species_name"] = iris.target_names[df["species"]]

print(f"Shape       : {df.shape}")
print(f"Features    : {iris.feature_names}")
print(f"Species     : {list(iris.target_names)}")
print(f"\nClass distribution:\n{df['species_name'].value_counts()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nStatistics:\n{df.describe().round(2)}")

# ── STEP 2: Visualisations ─────────────────────────────────────────────────────
print("\n[STEP 2] CREATING VISUALISATIONS...")

# 2a. Scatter plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (x_col, y_col, title) in zip(axes, [
    ("petal length (cm)", "petal width (cm)",  "Petal Length vs Width"),
    ("sepal length (cm)", "sepal width (cm)",  "Sepal Length vs Width"),
]):
    sns.scatterplot(x=x_col, y=y_col, hue="species_name",
                    data=df, s=80, edgecolor="black",
                    palette=PALETTE, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("iris_scatter_plots.png", dpi=150, bbox_inches="tight")
print("✓ Scatter plots saved")

# 2b. Feature distributions
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, feature in zip(axes, iris.feature_names):
    for species_idx, color in zip(range(3), sns.color_palette(PALETTE, 3)):
        ax.hist(df[feature][df["species"] == species_idx],
                alpha=0.6, bins=15, label=iris.target_names[species_idx],
                edgecolor="black", color=color)
    ax.set_title(feature, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("iris_feature_distributions.png", dpi=150, bbox_inches="tight")
print("✓ Feature distributions saved")

# 2c. Correlation heatmap
plt.figure(figsize=(8, 6))
corr = df.drop(["species", "species_name"], axis=1).corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0,
            fmt=".2f", linewidths=1)
plt.title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("iris_correlation_heatmap.png", dpi=150, bbox_inches="tight")
print("✓ Correlation heatmap saved")

# ── STEP 3: Train / test split ────────────────────────────────────────────────
print("\n[STEP 3] SPLITTING DATA (80 / 20, stratified)...")
X = df.drop(["species", "species_name"], axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train : {len(X_train)} samples | Test : {len(X_test)} samples")

# ── STEP 4: Scaling ───────────────────────────────────────────────────────────
print("\n[STEP 4] SCALING with StandardScaler...")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("✓ Scaling done")

# ── STEP 5: Train & evaluate models ──────────────────────────────────────────
print("\n[STEP 5] TRAINING MODELS...")

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    "K-Nearest Neighbors" : KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"       : DecisionTreeClassifier(random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)

    # Cross-validation accuracy (5-fold)
    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring="accuracy")

    results[name] = {
        "model"      : model,
        "accuracy"   : accuracy_score(y_test, y_pred),
        "precision"  : precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall"     : recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1"         : f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "cv_mean"    : cv_scores.mean(),
        "cv_std"     : cv_scores.std(),
        "predictions": y_pred,
    }

    r = results[name]
    print(f"\n  {name}")
    print(f"    Test Accuracy  : {r['accuracy']:.4f}")
    print(f"    CV Accuracy    : {r['cv_mean']:.4f} ± {r['cv_std']:.4f}")
    print(f"    Precision (W)  : {r['precision']:.4f}")
    print(f"    Recall (W)     : {r['recall']:.4f}")
    print(f"    F1-Score (W)   : {r['f1']:.4f}")

# ── STEP 6: Comparison plots ──────────────────────────────────────────────────
names       = list(results.keys())
acc_values  = [results[n]["accuracy"] * 100 for n in names]
cv_means    = [results[n]["cv_mean"] * 100  for n in names]
cv_stds     = [results[n]["cv_std"]  * 100  for n in names]

# 6a. Grouped metric bar chart
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(names))
width = 0.2
colors = sns.color_palette(PALETTE, 4)

for i, (metric, label) in enumerate([
    ("accuracy",  "Accuracy"),
    ("precision", "Precision"),
    ("recall",    "Recall"),
    ("f1",        "F1-Score"),
]):
    vals = [results[n][metric] * 100 for n in names]
    bars = ax.bar(x + i * width, vals, width, label=label,
                  color=colors[i], edgecolor="black", alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)
ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("iris_model_comparison.png", dpi=150, bbox_inches="tight")
print("\n✓ Model comparison chart saved")

# 6b. CV accuracy with error bars
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(names, cv_means, yerr=cv_stds, capsize=5,
              color=sns.color_palette(PALETTE, len(names)),
              edgecolor="black", alpha=0.85, error_kw={"linewidth": 1.5})
for bar, m, s in zip(bars, cv_means, cv_stds):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + s + 0.5,
            f"{m:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("CV Accuracy (%)")
ax.set_ylim(0, 110)
ax.set_title("5-Fold Cross-Validation Accuracy (± Std Dev)", fontsize=13, fontweight="bold")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("iris_cv_comparison.png", dpi=150, bbox_inches="tight")
print("✓ CV comparison chart saved")

# ── STEP 7: Best model ────────────────────────────────────────────────────────
# Rank by CV mean (more reliable than single test accuracy)
best_name  = max(results, key=lambda n: (results[n]["cv_mean"], results[n]["accuracy"]))
best       = results[best_name]
best_model = best["model"]

print("\n" + "=" * 70)
print(f"🏆 BEST MODEL : {best_name}")
print(f"   Test Accuracy : {best['accuracy']:.4f}")
print(f"   CV Accuracy   : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
print(f"   F1-Score (W)  : {best['f1']:.4f}")
print("=" * 70)

print("\n[STEP 7] CLASSIFICATION REPORT (best model):")
print(classification_report(y_test, best["predictions"],
                             target_names=iris.target_names, digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, best["predictions"])
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            linewidths=1, ax=ax)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("iris_confusion_matrix.png", dpi=150, bbox_inches="tight")
print("✓ Confusion matrix saved")

# ── STEP 8: Feature importance (Random Forest) ───────────────────────────────
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=iris.feature_names)
importances_sorted = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
colors_imp = sns.color_palette("coolwarm", len(importances_sorted))
importances_sorted.plot(kind="barh", ax=ax, color=colors_imp, edgecolor="black")
ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
ax.grid(alpha=0.3, axis="x")
for i, v in enumerate(importances_sorted):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("iris_feature_importance.png", dpi=150, bbox_inches="tight")
print("✓ Feature importance plot saved")

print("\nFeature importances (Random Forest):")
print(importances.sort_values(ascending=False).round(4))

# ── STEP 9: Predict on new samples ───────────────────────────────────────────
print("\n[STEP 9] PREDICTING NEW SAMPLES...")
new_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # Typical Setosa
    [7.0, 3.2, 4.7, 1.4],   # Typical Versicolor
    [6.3, 3.3, 6.0, 2.5],   # Typical Virginica
    [4.9, 3.0, 1.4, 0.2],   # Another Setosa
    [6.4, 2.8, 5.6, 2.2],   # Another Virginica
])
new_scaled = scaler.transform(new_samples)
predictions = best_model.predict(new_scaled)
probabilities = best_model.predict_proba(new_scaled)

for i, (sample, pred, probs) in enumerate(zip(new_samples, predictions, probabilities), 1):
    species = iris.target_names[pred]
    confidence = probs[pred] * 100
    print(f"  Sample {i}: Sepal=({sample[0]},{sample[1]}) Petal=({sample[2]},{sample[3]}) "
          f"→ {species:12s} ({confidence:.1f}% confidence)")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
Dataset       : UCI Iris — 150 samples, 4 features, 3 species
Split         : 80/20 stratified (120 train / 30 test)
Preprocessing : StandardScaler
Models        : Logistic Regression, KNN, Decision Tree, Random Forest
Evaluation    : Test accuracy + 5-fold cross-validation + F1 / Precision / Recall
Best model    : {best_name}
  Test acc    : {best['accuracy']*100:.2f}%
  CV acc      : {best['cv_mean']*100:.2f}% ± {best['cv_std']*100:.2f}%
  F1 (W)      : {best['f1']*100:.2f}%

Outputs saved :
  iris_scatter_plots.png
  iris_feature_distributions.png
  iris_correlation_heatmap.png
  iris_model_comparison.png
  iris_cv_comparison.png
  iris_confusion_matrix.png
  iris_feature_importance.png
""")

print("=" * 70)
print("✅ TASK 1: IRIS FLOWER CLASSIFICATION — COMPLETE")
print("=" * 70)