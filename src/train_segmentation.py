import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split

from data_loading import load_segmentation_data


# ---------- Metrics ----------
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    union = tf.reduce_sum(y_true, axis=[1,2,3]) + tf.reduce_sum(y_pred, axis=[1,2,3])
    return tf.reduce_mean((2. * intersection + smooth) / (union + smooth))

def iou_score(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    total = tf.reduce_sum(y_true + y_pred, axis=[1,2,3])
    union = total - intersection
    return tf.reduce_mean((intersection + smooth) / (union + smooth))


# ---------- Small U-Net (CPU friendly) ----------
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def build_unet(input_shape=(256, 256, 1)):
    inputs = layers.Input(shape=input_shape)

    c1 = conv_block(inputs, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)

    bn = conv_block(p3, 128)

    u3 = layers.UpSampling2D()(bn)
    u3 = layers.Concatenate()([u3, c3])
    c4 = conv_block(u3, 64)

    u2 = layers.UpSampling2D()(c4)
    u2 = layers.Concatenate()([u2, c2])
    c5 = conv_block(u2, 32)

    u1 = layers.UpSampling2D()(c5)
    u1 = layers.Concatenate()([u1, c1])
    c6 = conv_block(u1, 16)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c6)

    return Model(inputs, outputs)


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("Loading segmentation data...")
    # Start with small subset for speed, then increase later
    X, Y = load_segmentation_data(limit=800)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    model = build_unet(input_shape=X.shape[1:])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[dice_coef, iou_score],
    )
    model.summary()

    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=10,
        batch_size=4,
    )

    model.save("models/segmentation_unet.h5")
    print("Saved: models/segmentation_unet.h5")

    # Save a few prediction examples
    sample = X_val[:5]
    preds = model.predict(sample)
    preds_bin = (preds > 0.5).astype(np.float32)

    for i in range(5):
        np.save(f"results/sample_{i}_img.npy", sample[i])
        np.save(f"results/sample_{i}_predmask.npy", preds_bin[i])
        np.save(f"results/sample_{i}_trmask.npy", Y_val[i])

    print("Saved example outputs in results/ as .npy files")


if __name__ == "__main__":
    main()
