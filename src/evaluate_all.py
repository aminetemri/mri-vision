"""
Unified evaluation script — generates PNG outputs for all trained models.

For each available model it produces:
  CNN                → cnn_confusion_matrix.png
                       cnn_training_curves.png  (requires results/cnn_history.json)
  Logistic Regression→ lr_confusion_matrix.png
                       lr_learning_curve.png
  SVM (RBF)          → svm_confusion_matrix.png
                       svm_learning_curve.png
  YOLOv8             → yolo_detection_samples.png
  Summary            → model_accuracy_comparison.png

Run from any directory:
    python src/evaluate_all.py
"""
import sys
import json
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
ROOT        = Path(__file__).parent.parent
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"

from data_loading import load_classification_data
from feature_extraction import extract_features

LABELS = ["No Tumor", "Tumor"]


# ── Plot helpers ──────────────────────────────────────────────────────────────

def save_confusion_matrix(cm, labels, title, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    tick_marks = range(len(labels))
    ax.set(
        xticks=list(tick_marks), yticks=list(tick_marks),
        xticklabels=labels, yticklabels=labels,
        xlabel="Predicted label", ylabel="True label",
        title=title,
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path.name}")


def plot_cnn_history(history: dict, out_path: Path):
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["loss"],     "o-", label="Train loss")
    axes[0].plot(epochs, history["val_loss"], "s--", label="Val loss")
    axes[0].set(title="CNN — Loss per Epoch", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["accuracy"],     "o-", label="Train acc")
    axes[1].plot(epochs, history["val_accuracy"], "s--", label="Val acc")
    axes[1].set(title="CNN — Accuracy per Epoch",
                xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.suptitle("CNN Classifier — Training Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path.name}")


def plot_learning_curve(estimator, X, y, title, out_path: Path, cv: int = 3):
    print(f"    Computing learning curve (cv={cv}) — this may take a moment …")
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
    ax.set(title=title, xlabel="Training samples",
           ylabel="Accuracy", ylim=(0, 1.05))
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path.name}")


def accuracy_bar_chart(results: dict, out_path: Path):
    names  = list(results.keys())
    accs   = [results[n] for n in names]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"][:len(names)]

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(names)), 4))
    bars = ax.bar(names, accs, color=colors, width=0.45,
                  edgecolor="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11, fontweight="bold")
    ax.set(title="Model Accuracy Comparison (Test Set)",
           ylabel="Accuracy", ylim=(0, 1.15))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path.name}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # ── Shared data ───────────────────────────────────────────────────────
    print("Loading classification data (limit=1000) …")
    X_raw, y = load_classification_data(
        data_dir=str(ROOT / "data" / "kaggle_3m"), limit=1000
    )
    X_flat = extract_features(X_raw, target_size=64)

    # Reproduce the same train/test split used during training
    _, X_te_raw,  _, y_te = train_test_split(
        X_raw,  y, test_size=0.2, random_state=42, stratify=y
    )
    _, X_te_flat, _, _    = train_test_split(
        X_flat, y, test_size=0.2, random_state=42, stratify=y
    )

    accuracy_results = {}
    sep = "─" * 60

    # ── [1] CNN ───────────────────────────────────────────────────────────
    cnn_path = MODELS_DIR / "classification_cnn.h5"
    print(f"\n{sep}")
    print("[1/4]  CNN Classifier")
    print(sep)
    if cnn_path.exists():
        import tensorflow as tf
        cnn       = tf.keras.models.load_model(str(cnn_path))
        cnn_probs = cnn.predict(X_te_raw, verbose=0).ravel()
        cnn_preds = (cnn_probs >= 0.5).astype(int)
        cnn_acc   = accuracy_score(y_te, cnn_preds)
        print(f"  Test Accuracy : {cnn_acc:.4f}")
        print(classification_report(y_te, cnn_preds,
                                    target_names=LABELS, digits=4))
        accuracy_results["CNN"] = cnn_acc

        cm = confusion_matrix(y_te, cnn_preds)
        save_confusion_matrix(cm, LABELS,
                               "Confusion Matrix — CNN",
                               RESULTS_DIR / "cnn_confusion_matrix.png")

        hist_path = RESULTS_DIR / "cnn_history.json"
        if hist_path.exists():
            with open(hist_path) as f:
                history = json.load(f)
            plot_cnn_history(history, RESULTS_DIR / "cnn_training_curves.png")
        else:
            print(f"  NOTE: {hist_path.name} not found — "
                  "re-run train_classification.py to generate training curves.")
    else:
        print(f"  SKIP: {cnn_path.name} not found.")

    # ── [2] Logistic Regression ───────────────────────────────────────────
    lr_path     = MODELS_DIR / "lr_model.pkl"
    scaler_path = MODELS_DIR / "feature_scaler.pkl"
    print(f"\n{sep}")
    print("[2/4]  Logistic Regression")
    print(sep)
    if lr_path.exists() and scaler_path.exists():
        import joblib
        scaler   = joblib.load(str(scaler_path))
        lr       = joblib.load(str(lr_path))
        X_te_sc  = scaler.transform(X_te_flat)
        lr_preds = lr.predict(X_te_sc)
        lr_acc   = accuracy_score(y_te, lr_preds)
        print(f"  Test Accuracy : {lr_acc:.4f}")
        print(classification_report(y_te, lr_preds,
                                    target_names=LABELS, digits=4))
        accuracy_results["Logistic Regression"] = lr_acc

        cm = confusion_matrix(y_te, lr_preds)
        save_confusion_matrix(cm, LABELS,
                               "Confusion Matrix — Logistic Regression",
                               RESULTS_DIR / "lr_confusion_matrix.png")

        lc_path = RESULTS_DIR / "lr_learning_curve.png"
        if not lc_path.exists():
            from sklearn.linear_model import LogisticRegression
            X_sc = scaler.transform(X_flat)
            plot_learning_curve(
                LogisticRegression(max_iter=1000, C=1.0,
                                   solver="lbfgs", random_state=42),
                X_sc, y,
                "Learning Curve — Logistic Regression",
                lc_path,
            )
        else:
            print(f"    {lc_path.name} already exists — skipping.")
    else:
        print(f"  SKIP: lr_model.pkl not found — run train_lr_svm.py first.")

    # ── [3] SVM ───────────────────────────────────────────────────────────
    svm_path = MODELS_DIR / "svm_model.pkl"
    print(f"\n{sep}")
    print("[3/4]  SVM (RBF kernel)")
    print(sep)
    if svm_path.exists() and scaler_path.exists():
        import joblib
        scaler    = joblib.load(str(scaler_path))
        svm       = joblib.load(str(svm_path))
        X_te_sc   = scaler.transform(X_te_flat)
        svm_preds = svm.predict(X_te_sc)
        svm_acc   = accuracy_score(y_te, svm_preds)
        print(f"  Test Accuracy : {svm_acc:.4f}")
        print(classification_report(y_te, svm_preds,
                                    target_names=LABELS, digits=4))
        accuracy_results["SVM"] = svm_acc

        cm = confusion_matrix(y_te, svm_preds)
        save_confusion_matrix(cm, LABELS,
                               "Confusion Matrix — SVM (RBF)",
                               RESULTS_DIR / "svm_confusion_matrix.png")

        lc_path = RESULTS_DIR / "svm_learning_curve.png"
        if not lc_path.exists():
            from sklearn.svm import SVC
            X_sc = scaler.transform(X_flat)
            plot_learning_curve(
                SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
                X_sc, y,
                "Learning Curve — SVM (RBF Kernel)",
                lc_path,
            )
        else:
            print(f"    {lc_path.name} already exists — skipping recompute.")
    else:
        print(f"  SKIP: svm_model.pkl not found — run train_lr_svm.py first.")

    # ── [4] YOLOv8 ───────────────────────────────────────────────────────
    yolo_path = MODELS_DIR / "yolov8_tumor.pt"
    print(f"\n{sep}")
    print("[4/4]  YOLOv8 Detection")
    print(sep)
    if yolo_path.exists():
        try:
            import cv2
            from ultralytics import YOLO
            model   = YOLO(str(yolo_path))
            val_dir = ROOT / "data" / "yolo_dataset" / "images" / "val"
            if val_dir.exists():
                samples = sorted(val_dir.glob("*.png"))[:5]
                if samples:
                    fig, axes = plt.subplots(1, len(samples),
                                             figsize=(4 * len(samples), 4))
                    if len(samples) == 1:
                        axes = [axes]
                    for ax, p in zip(axes, samples):
                        res     = model(str(p), verbose=False)[0]
                        plotted = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
                        n_det   = len(res.boxes) if res.boxes is not None else 0
                        ax.imshow(plotted)
                        ax.set_title(f"{p.stem}  ({n_det} det.)", fontsize=8)
                        ax.axis("off")
                    plt.suptitle("YOLOv8n — Tumor Detection Samples",
                                 fontsize=12, fontweight="bold")
                    plt.tight_layout()
                    out = RESULTS_DIR / "yolo_detection_samples.png"
                    plt.savefig(str(out), dpi=150, bbox_inches="tight")
                    plt.close()
                    print(f"    Saved: {out.name}")
                else:
                    print("    No val images found.")
            else:
                print(f"    Val image dir not found: {val_dir}")
        except ImportError:
            print("    ultralytics not installed — skipping YOLO evaluation.")
    else:
        print(f"  SKIP: yolov8_tumor.pt not found — run train_yolo.py first.")

    # ── Summary comparison ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("SUMMARY")
    print(sep)
    if accuracy_results:
        accuracy_bar_chart(accuracy_results,
                           RESULTS_DIR / "model_accuracy_comparison.png")
        for name, acc in accuracy_results.items():
            print(f"  {name:<25s}: {acc:.4f}")
    else:
        print("  No models were evaluated — train at least one model first.")

    print(f"\nAll outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
