import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf

from data_loading import load_classification_data

def main():
    os.makedirs("results", exist_ok=True)

    # Load data (same limit as training for fair comparison)
    X, y = load_classification_data(limit=1000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = tf.keras.models.load_model("models/classification_cnn.h5")

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test loss: {loss:.4f}")

    # Predictions
    probs = model.predict(X_test, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    print("\nConfusion Matrix:\n", cm)

    print("\nClassification Report:\n")
    print(classification_report(y_test, preds, digits=4))

    # Save confusion matrix figure
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (Classification)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["No Tumor", "Tumor"])
    plt.yticks([0, 1], ["No Tumor", "Tumor"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig("results/classification_confusion_matrix.png", dpi=200)
    plt.close()

    print("\nSaved: results/classification_confusion_matrix.png")

if __name__ == "__main__":
    main()
