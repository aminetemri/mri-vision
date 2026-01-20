"""
Train Logistic Regression and SVM classifiers on brain MRI data.

Outputs saved to models/:
    lr_model.pkl
    svm_model.pkl
    feature_scaler.pkl

Outputs saved to results/:
    lr_confusion_matrix.png
    svm_confusion_matrix.png
    lr_learning_curve.png
    svm_learning_curve.png
    lr_svm_metrics.json
"""
import sys
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))          # make src/ importable
ROOT        = Path(__file__).parent.parent
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"

from data_loading import load_classification_data
from feature_extraction import extract_features

LABELS = ["No Tumor", "Tumor"]


# ── Plot helpers ──────────────────────────────────────────────────────────────

def save_confusion_matrix(cm, labels, title, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)), yticks=range(len(labels)),
        xticklabels=labels, yticklabels=labels,
        xlabel="Predicted label", ylabel="True label",
        title=title,
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_learning_curve(estimator, X, y, title, out_path, cv=3):
    print(f"  Computing learning curve for {title} (cv={cv}) …")
    train_sizes, tr_scores, va_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=1,
        train_sizes=np.linspace(0.1, 1.0, 7),
        scoring="accuracy",
    )
    tr_m, tr_s = tr_scores.mean(1), tr_scores.std(1)
    va_m, va_s = va_scores.mean(1), va_scores.std(1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_sizes, tr_m, "o-", label="Train accuracy")
    ax.fill_between(train_sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.15)
    ax.plot(train_sizes, va_m, "s-", label="Validation accuracy")
    ax.fill_between(train_sizes, va_m - va_s, va_m + va_s, alpha=0.15)
    ax.set(title=title, xlabel="Training samples", ylabel="Accuracy", ylim=(0, 1.05))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    print("Loading classification data (limit=1000) …")
    X_raw, y = load_classification_data(
        data_dir=str(ROOT / "data" / "kaggle_3m"), limit=1000
    )
    print(f"  Total: {len(y)}  |  Tumor: {y.sum()}  |  No-tumor: {(y == 0).sum()}")

    print("Extracting 64×64 flat features …")
    X_flat = extract_features(X_raw, target_size=64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    joblib.dump(scaler, str(MODELS_DIR / "feature_scaler.pkl"))
    print(f"  Saved: {MODELS_DIR / 'feature_scaler.pkl'}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    metrics = {}

    # ── Logistic Regression ───────────────────────────────────────────────
    print("\n── Logistic Regression ──────────────────────────────────────────")
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    lr.fit(X_tr, y_tr)
    lr_preds = lr.predict(X_te)
    lr_acc   = accuracy_score(y_te, lr_preds)
    print(f"  Test Accuracy: {lr_acc:.4f}")
    print(classification_report(y_te, lr_preds, target_names=LABELS, digits=4))

    joblib.dump(lr, str(MODELS_DIR / "lr_model.pkl"))
    print(f"  Saved: {MODELS_DIR / 'lr_model.pkl'}")

    cm_lr = confusion_matrix(y_te, lr_preds)
    save_confusion_matrix(
        cm_lr, LABELS,
        "Confusion Matrix — Logistic Regression",
        RESULTS_DIR / "lr_confusion_matrix.png",
    )

    plot_learning_curve(
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42),
        X_scaled, y,
        "Learning Curve — Logistic Regression",
        RESULTS_DIR / "lr_learning_curve.png",
    )

    metrics["logistic_regression"] = {"test_accuracy": round(float(lr_acc), 4)}

    # ── SVM (RBF) ─────────────────────────────────────────────────────────
    print("\n── SVM (RBF kernel) ─────────────────────────────────────────────")
    print("  Training … (may take a few minutes on CPU)")
    svm = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    svm.fit(X_tr, y_tr)
    svm_preds = svm.predict(X_te)
    svm_acc   = accuracy_score(y_te, svm_preds)
    print(f"  Test Accuracy: {svm_acc:.4f}")
    print(classification_report(y_te, svm_preds, target_names=LABELS, digits=4))

    joblib.dump(svm, str(MODELS_DIR / "svm_model.pkl"))
    print(f"  Saved: {MODELS_DIR / 'svm_model.pkl'}")

    cm_svm = confusion_matrix(y_te, svm_preds)
    save_confusion_matrix(
        cm_svm, LABELS,
        "Confusion Matrix — SVM (RBF)",
        RESULTS_DIR / "svm_confusion_matrix.png",
    )

    plot_learning_curve(
        SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
        X_scaled, y,
        "Learning Curve — SVM (RBF Kernel)",
        RESULTS_DIR / "svm_learning_curve.png",
    )

    metrics["svm_rbf"] = {"test_accuracy": round(float(svm_acc), 4)}

    # ── Save summary ──────────────────────────────────────────────────────
    metrics_path = RESULTS_DIR / "lr_svm_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Saved: {metrics_path}")

    print("\n── Done ─────────────────────────────────────────────────────────")
    print(f"  LR  accuracy: {lr_acc:.4f}")
    print(f"  SVM accuracy: {svm_acc:.4f}")


if __name__ == "__main__":
    main()
