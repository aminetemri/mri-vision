"""
Prepare a YOLO-format dataset from the LGG segmentation masks and train YOLOv8n.

Dataset layout created under data/yolo_dataset/:
    images/train/*.png
    images/val/*.png
    labels/train/*.txt    (YOLO format: class cx cy w h, normalized)
    labels/val/*.txt
    data.yaml

Outputs saved to:
    models/yolov8_tumor.pt          best weights
    results/yolo_train/             full ultralytics training run
    results/yolo_detection_samples.png
"""
import sys
import shutil
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
ROOT        = Path(__file__).parent.parent
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"
YOLO_DIR    = ROOT / "data" / "yolo_dataset"

from data_loading import load_segmentation_data


# ── Helpers ───────────────────────────────────────────────────────────────────

def mask_to_yolo_bbox(mask: np.ndarray):
    """
    Convert a binary (H, W) mask to YOLO bbox (cx, cy, w, h) normalized [0, 1].
    Returns None when the mask contains no tumor pixels.
    """
    ys, xs = np.where(mask > 0.5)
    if len(ys) == 0:
        return None
    H, W = mask.shape
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    cx = (x_min + x_max) / 2.0 / W
    cy = (y_min + y_max) / 2.0 / H
    bw = max((x_max - x_min) / W, 0.01)
    bh = max((y_max - y_min) / H, 0.01)
    return cx, cy, bw, bh


def prepare_dataset(yolo_dir: Path = YOLO_DIR, limit: int = 800) -> Path:
    """
    Write YOLO-format images + labels and data.yaml.
    Returns the path to data.yaml.
    """
    print(f"Loading segmentation data (limit={limit}) …")
    X, Y = load_segmentation_data(
        data_dir=str(ROOT / "data" / "kaggle_3m"), limit=limit
    )

    indices = np.arange(len(X))
    tr_idx, va_idx = train_test_split(indices, test_size=0.2, random_state=42)

    counts = {"train": 0, "val": 0, "tumor_train": 0, "tumor_val": 0}

    for split, idxs in [("train", tr_idx), ("val", va_idx)]:
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for local_i, global_i in enumerate(idxs):
            img  = (X[global_i, :, :, 0] * 255).astype(np.uint8)
            mask = Y[global_i, :, :, 0]

            cv2.imwrite(str(img_dir / f"{local_i:05d}.png"), img)

            bbox     = mask_to_yolo_bbox(mask)
            lbl_path = lbl_dir / f"{local_i:05d}.txt"
            if bbox:
                cx, cy, bw, bh = bbox
                lbl_path.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                counts[f"tumor_{split}"] += 1
            else:
                lbl_path.write_text("")   # no objects in this slice
            counts[split] += 1

    # data.yaml  (plain text — avoids pyyaml dependency)
    yaml_path = yolo_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {yolo_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n  - tumor\n"
    )

    print(f"  Dataset ready at: {yolo_dir}")
    print(f"  Train: {counts['train']} slices ({counts['tumor_train']} with tumor)")
    print(f"  Val  : {counts['val']} slices ({counts['tumor_val']} with tumor)")
    return yaml_path


def save_detection_samples(model, val_img_dir: Path, out_path: Path, n: int = 5):
    """Run inference on n val images and save a side-by-side PNG."""
    samples = sorted(val_img_dir.glob("*.png"))[:n]
    if not samples:
        print("  No val images found — skipping detection sample figure.")
        return

    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 4))
    if len(samples) == 1:
        axes = [axes]

    for ax, img_path in zip(axes, samples):
        result  = model(str(img_path), verbose=False)[0]
        plotted = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
        n_boxes = len(result.boxes) if result.boxes is not None else 0
        ax.imshow(plotted)
        ax.set_title(f"{img_path.stem}  ({n_boxes} det.)", fontsize=8)
        ax.axis("off")

    plt.suptitle("YOLOv8n — Tumor Detection Samples (val set)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed.")
        print("       Install with:  pip install ultralytics")
        return

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # Prepare dataset (skip if already done)
    if (YOLO_DIR / "data.yaml").exists():
        print(f"YOLO dataset already exists at {YOLO_DIR}  (skipping prep)")
        yaml_path = YOLO_DIR / "data.yaml"
    else:
        yaml_path = prepare_dataset(YOLO_DIR, limit=800)

    # Train YOLOv8n
    print("\nTraining YOLOv8n  (20 epochs @ 256 px) …")
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(yaml_path),
        epochs=20,
        imgsz=256,
        batch=8,
        project=str(RESULTS_DIR),
        name="yolo_train",
        exist_ok=True,
        verbose=False,
    )

    # Copy best weights to models/
    best_pt = RESULTS_DIR / "yolo_train" / "weights" / "best.pt"
    dest_pt = MODELS_DIR / "yolov8_tumor.pt"
    if best_pt.exists():
        shutil.copy(best_pt, dest_pt)
        print(f"  Saved: {dest_pt}")
    else:
        print(f"  WARNING: best.pt not found at {best_pt}")
        return

    # Save detection sample figure
    print("\nSaving detection samples …")
    trained_model = YOLO(str(dest_pt))
    save_detection_samples(
        trained_model,
        val_img_dir=YOLO_DIR / "images" / "val",
        out_path=RESULTS_DIR / "yolo_detection_samples.png",
        n=5,
    )

    print("\nDone. YOLOv8 training complete.")


if __name__ == "__main__":
    main()
