from pathlib import Path
import glob
import numpy as np
import cv2


def _read_gray_resize(path: str, size=(256, 256)) -> np.ndarray:
    """Read an image as grayscale and resize."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def load_segmentation_data(data_dir="data/kaggle_3m", size=(256, 256), limit=None):
    """
    Loads MRI images + masks for segmentation.
    Returns:
      X: (N, H, W, 1) float32 normalized [0,1]
      Y: (N, H, W, 1) float32 binary {0,1}
    """
    data_dir = Path(data_dir)
    mask_paths = glob.glob(str(data_dir / "**" / "*_mask.tif"), recursive=True)

    if not mask_paths:
        raise RuntimeError(f"No mask files found under: {data_dir}")

    if limit:
        mask_paths = mask_paths[:limit]

    X_list = []
    Y_list = []

    for mp in mask_paths:
        ip = mp.replace("_mask.tif", ".tif")  # matching MRI image path

        img = _read_gray_resize(ip, size=size).astype(np.float32) / 255.0
        msk = _read_gray_resize(mp, size=size).astype(np.float32) / 255.0

        # Make mask binary: > 0.5 => 1, else 0
        msk = (msk > 0.5).astype(np.float32)

        X_list.append(img[..., None])  # add channel dim
        Y_list.append(msk[..., None])  # add channel dim

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    return X, Y


def load_classification_data(data_dir="data/kaggle_3m", size=(256, 256), limit=None):
    """
    Loads MRI images + labels for classification.
    Label rule:
      1 = tumor exists (mask has any white pixel)
      0 = no tumor (mask is empty)
    Returns:
      X: (N, H, W, 1) float32 normalized [0,1]
      y: (N,) int32 labels
    """
    X, Y = load_segmentation_data(data_dir=data_dir, size=size, limit=limit)

    # If any pixel in mask == 1 => tumor
    y = (Y.reshape(Y.shape[0], -1).sum(axis=1) > 0).astype(np.int32)

    return X, y
