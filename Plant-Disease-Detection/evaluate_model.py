"""Evaluate the trained model on the held-out test split.

Produces (all from real results, nothing is hard-coded):
  reports/metrics.json           accuracy, precision, recall, F1 (macro + weighted), per-class report
  reports/classification_report.txt
  reports/accuracy.png           training vs validation accuracy
  reports/loss.png               training vs validation loss
  reports/confusion_matrix.png

Usage:  python evaluate_model.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tensorflow import keras

from utils import (BASE_DIR, HISTORY_PATH, METRICS_PATH, MODEL_PATH,
                   REPORTS_DIR, SPLITS_CSV, load_class_names, load_image_file)


def plot_history(history):
    epochs = range(1, len(history["loss"]) + 1)
    # Phase 2 (fine-tuning) starts after the last phase-1 epoch.
    phase1_len = history["phase"].count(1)
    for key, title, fname in (("accuracy", "Accuracy", "accuracy.png"), ("loss", "Loss", "loss.png")):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[key], "o-", label=f"Training {key}")
        plt.plot(epochs, history[f"val_{key}"], "s-", label=f"Validation {key}")
        if phase1_len < len(history["loss"]):
            plt.axvline(phase1_len + 0.5, color="gray", linestyle="--", label="Start of fine-tuning")
        plt.title(f"Training and Validation {title}")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / fname, dpi=150)
        plt.close()


def plot_confusion_matrix(cm, class_names):
    short = [c.replace("___", " - ").replace("_", " ") for c in class_names]
    n = len(class_names)
    size = max(8, n * 0.7)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(short, fontsize=8)
    threshold = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > threshold else "black")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (test set)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"{MODEL_PATH} not found. Run:  python train_model.py")
    REPORTS_DIR.mkdir(exist_ok=True)

    class_names = load_class_names()
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    test_df = pd.read_csv(SPLITS_CSV).query("split == 'test'")
    paths = [str(BASE_DIR / p) for p in test_df["filepath"]]
    y_true = test_df["label"].map(class_to_idx).to_numpy()

    model = keras.models.load_model(MODEL_PATH)
    ds = (tf.data.Dataset.from_tensor_slices(paths)
          .map(load_image_file, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(32).prefetch(tf.data.AUTOTUNE))
    print(f"Evaluating on {len(test_df)} test images ...")
    y_pred = np.argmax(model.predict(ds, verbose=1), axis=1)

    acc = accuracy_score(y_true, y_pred)
    labels = list(range(len(class_names)))
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    per_class = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                      zero_division=0, output_dict=True)
    report_text = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                        zero_division=0, digits=4)

    metrics = {
        "test_images": int(len(test_df)),
        "accuracy": float(acc),
        "macro": {"precision": float(p_m), "recall": float(r_m), "f1_score": float(f_m)},
        "weighted": {"precision": float(p_w), "recall": float(r_w), "f1_score": float(f_w)},
        "per_class": {c: per_class[c] for c in class_names},
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(REPORTS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    plot_confusion_matrix(confusion_matrix(y_true, y_pred, labels=labels), class_names)
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            plot_history(json.load(f))
    else:
        print("reports/history.json not found - accuracy/loss graphs skipped (re-run train_model.py).")

    print("\n" + report_text)
    print(f"Test accuracy : {acc:.4f}")
    print(f"Macro    P/R/F1: {p_m:.4f} / {r_m:.4f} / {f_m:.4f}")
    print(f"Weighted P/R/F1: {p_w:.4f} / {r_w:.4f} / {f_w:.4f}")
    print("Saved results to reports/")


if __name__ == "__main__":
    main()
