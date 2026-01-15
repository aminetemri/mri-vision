"""
Feature extraction for traditional ML classifiers (LR, SVM).
Resizes each MRI slice to 64×64 and flattens to a 4096-d vector.
"""
import numpy as np
import cv2

FEATURE_SIZE = 64  # 64 × 64 = 4096 features per image


def extract_features(X: np.ndarray, target_size: int = FEATURE_SIZE) -> np.ndarray:
    """
    Convert (N, H, W, 1) float32 image array to (N, target_size²) flat features.

    Parameters
    ----------
    X           : (N, H, W, 1) float32 array with values in [0, 1]
    target_size : side length to resize each image to before flattening

    Returns
    -------
    (N, target_size * target_size) float32 array
    """
    N = X.shape[0]
    flat_size = target_size * target_size
    out = np.empty((N, flat_size), dtype=np.float32)

    for i in range(N):
        img = X[i, :, :, 0]          # (H, W)
        if img.shape != (target_size, target_size):
            img = cv2.resize(img, (target_size, target_size),
                             interpolation=cv2.INTER_AREA)
        out[i] = img.ravel()

    return out
