import sys
import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
ROOT        = Path(__file__).parent.parent
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"

from data_loading import load_classification_data


def build_cnn(input_shape=(256, 256, 1)):
    model = models.Sequential([
        layers.Conv2D(32, 3, activation="relu", input_shape=input_shape),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    X, y = load_classification_data(
        data_dir=str(ROOT / "data" / "kaggle_3m"), limit=1000
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_cnn(input_shape=X.shape[1:])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=8,
    )

    model.save(str(MODELS_DIR / "classification_cnn.h5"))
    print(f"Saved: {MODELS_DIR / 'classification_cnn.h5'}")

    # Save training history for evaluate_all.py training-curve plots
    hist_dict = {k: [float(v) for v in vals]
                 for k, vals in history.history.items()}
    hist_path = RESULTS_DIR / "cnn_history.json"
    with open(hist_path, "w") as f:
        json.dump(hist_dict, f, indent=2)
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    main()
