# ============================================================
# FinRisk AI — Credit Risk Classification using ML Algorithms
# FILE: train_models.py
# ALGORITHMS (strictly BAI602 syllabus):
#   Module 3 → Weighted KNN, Logistic Regression
#   Module 4 → Decision Tree + Pruning, Naïve Bayes (Gaussian)
#   Module 5 → K-Means Clustering
# BAI602 Machine Learning | VTU Semester 6
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.neighbors    import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree         import DecisionTreeClassifier, export_text
from sklearn.naive_bayes  import GaussianNB
from sklearn.cluster      import KMeans
from sklearn.metrics      import (
    accuracy_score, confusion_matrix,
    classification_report, roc_curve, auc
)

os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ── Load Data ────────────────────────────────────────────────
print("=" * 60)
print("  Loading train/val/test splits...")
print("=" * 60)
X_train = pd.read_csv("data/X_train.csv")
X_val   = pd.read_csv("data/X_val.csv")
X_test  = pd.read_csv("data/X_test.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()
y_val   = pd.read_csv("data/y_val.csv").squeeze()
y_test  = pd.read_csv("data/y_test.csv").squeeze()
print(f"  Train:{len(X_train)} | Val:{len(X_val)} | Test:{len(X_test)}")

results = {}

# ─────────────────────────────────────────────────────────────
# MODEL 1: Weighted KNN [BAI602 Module 3]
# ─────────────────────────────────────────────────────────────
print("\n[Module 3] Weighted KNN")
best_k, best_acc = 3, 0
for k in [3, 5, 7, 9, 11]:
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_val, knn.predict(X_val))
    print(f"  k={k} → val acc: {acc:.4f}")
    if acc > best_acc:
        best_acc, best_k = acc, k

knn = KNeighborsClassifier(n_neighbors=best_k, weights='distance')
knn.fit(X_train, y_train)
results['Weighted KNN'] = accuracy_score(y_test, knn.predict(X_test))
print(f"  Best k={best_k} | Test Acc: {results['Weighted KNN']:.4f}")
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, knn.predict(X_test))}")
joblib.dump(knn, "models/knn.pkl")

# ─────────────────────────────────────────────────────────────
# MODEL 2: Logistic Regression [BAI602 Module 3]
# ─────────────────────────────────────────────────────────────
print("\n[Module 3] Logistic Regression")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train, y_train)
results['Logistic Regression'] = accuracy_score(y_test, lr.predict(X_test))
print(f"  Test Acc: {results['Logistic Regression']:.4f}")
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, lr.predict(X_test))}")
print(classification_report(y_test, lr.predict(X_test), target_names=['Rejected','Approved']))
joblib.dump(lr, "models/logistic.pkl")

# ─────────────────────────────────────────────────────────────
# MODEL 3: Decision Tree + Pruning [BAI602 Module 4]
# ─────────────────────────────────────────────────────────────
print("\n[Module 4] Decision Tree + Pruning")
best_depth, best_acc = 3, 0
for depth in [3, 4, 5, 6, 7]:
    dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=42)
    dt.fit(X_train, y_train)
    acc = accuracy_score(y_val, dt.predict(X_val))
    print(f"  depth={depth} → val acc: {acc:.4f}")
    if acc > best_acc:
        best_acc, best_depth = acc, depth

dt = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=5, random_state=42)
dt.fit(X_train, y_train)
results['Decision Tree'] = accuracy_score(y_test, dt.predict(X_test))
print(f"  Best depth={best_depth} | Test Acc: {results['Decision Tree']:.4f}")
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, dt.predict(X_test))}")
print("  Top Rules:\n", export_text(dt, feature_names=list(X_train.columns), max_depth=2))
joblib.dump(dt, "models/decision_tree.pkl")

# ─────────────────────────────────────────────────────────────
# MODEL 4: Naïve Bayes Gaussian [BAI602 Module 4]
# ─────────────────────────────────────────────────────────────
print("\n[Module 4] Naïve Bayes (Gaussian)")
nb = GaussianNB()
nb.fit(X_train, y_train)
results['Naive Bayes'] = accuracy_score(y_test, nb.predict(X_test))
print(f"  Test Acc: {results['Naive Bayes']:.4f}")
print(f"  Priors: Rejected={nb.class_prior_[0]:.3f} | Approved={nb.class_prior_[1]:.3f}")
print(f"  Confusion Matrix:\n{confusion_matrix(y_test, nb.predict(X_test))}")
joblib.dump(nb, "models/naive_bayes.pkl")

# ─────────────────────────────────────────────────────────────
# MODEL 5: K-Means Clustering [BAI602 Module 5]
# ─────────────────────────────────────────────────────────────
print("\n[Module 5] K-Means Clustering")
inertias = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_train)
    inertias.append(km.inertia_)
    print(f"  k={k} → inertia: {km.inertia_:,.0f}")

plt.figure(figsize=(6, 3))
plt.plot(range(2, 8), inertias, 'bo-')
plt.axvline(x=3, color='red', linestyle='--', label='K=3')
plt.title("K-Means Elbow Method")
plt.xlabel("K"); plt.ylabel("Inertia")
plt.legend(); plt.tight_layout()
plt.savefig("reports/kmeans_elbow.png", dpi=150); plt.close()

km = KMeans(n_clusters=3, random_state=42, n_init=10)
km.fit(X_train)
for i, tier in enumerate(['Low Risk', 'Medium Risk', 'High Risk']):
    print(f"  Cluster {i} ({tier}): {(km.labels_==i).sum()} applicants")
joblib.dump(km, "models/kmeans.pkl")

# ─────────────────────────────────────────────────────────────
# EVALUATION: ROC + Confusion Matrices [BAI602 Module 2]
# ─────────────────────────────────────────────────────────────
print("\n[Module 2] Generating evaluation charts...")

classifiers = {
    'Weighted KNN'       : knn,
    'Logistic Regression': lr,
    'Decision Tree'      : dt,
    'Naive Bayes'        : nb,
}

# ROC Curves
plt.figure(figsize=(7, 5))
for name, model in classifiers.items():
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves — FinRisk AI"); plt.legend(loc='lower right')
plt.tight_layout(); plt.savefig("reports/roc_curves.png", dpi=150); plt.close()

# Confusion Matrices
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle("Confusion Matrices", fontsize=13)
for ax, (name, model) in zip(axes.flatten(), classifiers.items()):
    cm = confusion_matrix(y_test, model.predict(X_test))
    ax.imshow(cm, cmap='Blues'); ax.set_title(name)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Rejected','Approved'])
    ax.set_yticklabels(['Rejected','Approved'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
plt.tight_layout(); plt.savefig("reports/confusion_matrices.png", dpi=150); plt.close()

# Model Comparison Bar Chart
sorted_r = sorted(results.items(), key=lambda x: x[1], reverse=True)
plt.figure(figsize=(7, 3))
bars = plt.barh([r[0] for r in sorted_r], [r[1] for r in sorted_r], color='steelblue')
plt.xlim(0.5, 1.0); plt.xlabel("Test Accuracy")
plt.title("Model Accuracy Comparison")
for bar, (_, acc) in zip(bars, sorted_r):
    plt.text(acc+0.003, bar.get_y()+bar.get_height()/2, f"{acc:.4f}", va='center', fontsize=9)
plt.tight_layout(); plt.savefig("reports/model_comparison.png", dpi=150); plt.close()

# ── Summary ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS")
print("=" * 60)
for name, acc in sorted_r:
    print(f"  {name:<22}: {acc*100:.2f}%")
print(f"\n  Best: {sorted_r[0][0]} ({sorted_r[0][1]*100:.2f}%)")
print("\n✅ All models saved → models/")
print("✅ All charts saved → reports/")
print("\n▶ Next: streamlit run app.py")