"""
Brain MRI Tumor Analysis — Streamlit app.

Classifiers   : CNN  |  Logistic Regression  |  SVM
Segmentation  : U-Net (always shown)
Detection     : YOLOv8  (optional, sidebar toggle)

Run from project root:
    streamlit run app/app.py
"""
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).parent.parent

CLASS_MODEL_PATH = str(ROOT / "models" / "classification_cnn.h5")
SEG_MODEL_PATH   = str(ROOT / "models" / "segmentation_unet.h5")
LR_MODEL_PATH    = str(ROOT / "models" / "lr_model.pkl")
SVM_MODEL_PATH   = str(ROOT / "models" / "svm_model.pkl")
SCALER_PATH      = str(ROOT / "models" / "feature_scaler.pkl")
YOLO_MODEL_PATH  = str(ROOT / "models" / "yolov8_tumor.pt")


# ── Model loaders (cached) ────────────────────────────────────────────────────

@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model(CLASS_MODEL_PATH)

@st.cache_resource
def load_seg():
    return tf.keras.models.load_model(SEG_MODEL_PATH, compile=False)

@st.cache_resource
def load_lr():
    if Path(LR_MODEL_PATH).exists() and Path(SCALER_PATH).exists():
        import joblib
        return joblib.load(LR_MODEL_PATH), joblib.load(SCALER_PATH)
    return None, None

@st.cache_resource
def load_svm():
    if Path(SVM_MODEL_PATH).exists() and Path(SCALER_PATH).exists():
        import joblib
        return joblib.load(SVM_MODEL_PATH), joblib.load(SCALER_PATH)
    return None, None

@st.cache_resource
def load_yolo():
    if Path(YOLO_MODEL_PATH).exists():
        try:
            from ultralytics import YOLO
            return YOLO(YOLO_MODEL_PATH)
        except ImportError:
            return None
    return None


# ── Image preprocessing ───────────────────────────────────────────────────────

def preprocess_image(uploaded_file):
    """
    Returns:
      img_256  : (256,256) uint8 — display + U-Net + YOLO input
      x_cnn    : (1,256,256,1) float32 — CNN / U-Net tensor
      x_flat   : (1,4096) float32 — flat 64×64 features for LR / SVM
    Returns (None, None, None) on decode failure.
    """
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    if img is None:          # fallback for TIFF
        try:
            uploaded_file.seek(0)
            img = np.array(Image.open(uploaded_file).convert("L"))
        except Exception:
            return None, None, None

    img_256  = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    norm_256 = img_256.astype(np.float32) / 255.0
    x_cnn    = norm_256[None, ..., None]                              # (1,256,256,1)

    img_64  = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    x_flat  = (img_64.astype(np.float32) / 255.0).ravel()[None, :]   # (1,4096)

    return img_256, x_cnn, x_flat


# ── Classification ────────────────────────────────────────────────────────────

def run_classifier(model_name: str, x_cnn, x_flat):
    """Returns (probability float, is_tumor bool) or (None, None) on error."""
    if model_name == "CNN":
        prob = float(load_cnn().predict(x_cnn, verbose=0)[0][0])
        return prob, prob >= 0.5

    if model_name == "Logistic Regression":
        lr, scaler = load_lr()
        if lr is None:
            st.warning("LR model not found — run `src/train_lr_svm.py` first.")
            return None, None
        prob = float(lr.predict_proba(scaler.transform(x_flat))[0][1])
        return prob, prob >= 0.5

    if model_name == "SVM":
        svm, scaler = load_svm()
        if svm is None:
            st.warning("SVM model not found — run `src/train_lr_svm.py` first.")
            return None, None
        prob = float(svm.predict_proba(scaler.transform(x_flat))[0][1])
        return prob, prob >= 0.5

    return None, None


# ── Overlay helper ────────────────────────────────────────────────────────────

def make_overlay(img_gray: np.ndarray, pred_bin: np.ndarray, alpha: float = 0.7):
    """Blend a red mask over a grayscale image (BGR output)."""
    bgr  = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    red  = np.zeros_like(bgr)
    red[..., 2] = 255                                  # OpenCV BGR → red channel
    mask3 = np.repeat(pred_bin[..., None], 3, axis=2)
    return np.where(
        mask3 == 1,
        (bgr * (1 - alpha) + red * alpha).astype(np.uint8),
        bgr,
    )


# ── App ───────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Brain MRI Tumor Analysis",
        layout="wide",
        page_icon="🧠",
    )
    st.title("🧠 Brain MRI Tumor Analysis")
    st.caption("Classification (CNN / Logistic Regression / SVM)  ·  "
               "U-Net Segmentation  ·  YOLOv8 Detection")

    # ── Sidebar ───────────────────────────────────────────────────────────
    st.sidebar.header("Settings")

    available_clf = ["CNN"]
    if Path(LR_MODEL_PATH).exists():
        available_clf.append("Logistic Regression")
    if Path(SVM_MODEL_PATH).exists():
        available_clf.append("SVM")

    clf_choice = st.sidebar.selectbox("Classifier", available_clf,
                                      help="Choose which model runs classification.")

    yolo_available = Path(YOLO_MODEL_PATH).exists()
    show_yolo = st.sidebar.checkbox(
        "Show YOLOv8 Detection",
        value=False,
        disabled=not yolo_available,
        help="Requires models/yolov8_tumor.pt — run src/train_yolo.py to generate it.",
    )

    thr = st.sidebar.slider(
        "Segmentation threshold", 0.001, 0.10, 0.02, 0.001,
        help="Pixels with probability > threshold are coloured as tumor.",
    )

    # ── Upload ────────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload a brain MRI image  (PNG / JPG / TIF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

    if uploaded is None:
        st.info("Upload an MRI image to begin.")
        return

    img_256, x_cnn, x_flat = preprocess_image(uploaded)
    if x_cnn is None:
        st.error("Could not decode the image — please try another file.")
        return

    # ── Analyze button ────────────────────────────────────────────────────
    if st.button("Analyze", type="primary"):
        with st.spinner("Running models …"):
            prob, is_tumor = run_classifier(clf_choice, x_cnn, x_flat)
            if prob is None:
                return

            pred_mask = load_seg().predict(x_cnn, verbose=0)[0, ..., 0]

        st.session_state.update({
            "prob":      prob,
            "is_tumor":  is_tumor,
            "pred_mask": pred_mask,
            "img_256":   img_256,
            "clf_used":  clf_choice,
        })

    if "pred_mask" not in st.session_state:
        st.info("Click **Analyze** to run the models.")
        return

    prob      = st.session_state["prob"]
    is_tumor  = st.session_state["is_tumor"]
    pred_mask = st.session_state["pred_mask"]
    img_256   = st.session_state["img_256"]
    clf_used  = st.session_state["clf_used"]

    # ── Classification result ─────────────────────────────────────────────
    st.subheader(f"Classification  ({clf_used})")
    st.write(f"**Tumor probability:** `{prob:.3f}`")
    if is_tumor:
        st.error("Tumor detected.")
    else:
        st.success("No tumor detected.")

    # ── Segmentation (U-Net) ──────────────────────────────────────────────
    st.subheader("Segmentation  (U-Net)")

    st.image(
        (pred_mask * 255).astype(np.uint8),
        caption="Predicted tumor probability map  (brighter = higher probability)",
        clamp=True,
    )

    pred_bin = (pred_mask > thr).astype(np.uint8)
    st.write(f"Tumor pixels at threshold `{thr}`:  **{int(pred_bin.sum())}**")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(img_256,
                 caption="Input MRI  (256 × 256)",
                 clamp=True)
    with col2:
        st.image(pred_bin * 255,
                 caption=f"Tumor mask  (threshold = {thr})",
                 clamp=True)
    with col3:
        overlay = make_overlay(img_256, pred_bin, alpha=0.7)
        st.image(overlay,
                 caption="Overlay  (red = predicted tumor region)",
                 channels="BGR")

    # ── YOLOv8 Detection ──────────────────────────────────────────────────
    if show_yolo:
        st.subheader("Detection  (YOLOv8)")
        yolo = load_yolo()
        if yolo is None:
            if not yolo_available:
                st.warning("YOLOv8 model not found — run `src/train_yolo.py` first.")
            else:
                st.error("`ultralytics` is not installed.  "
                         "Run `pip install ultralytics` then restart the app.")
        else:
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                cv2.imwrite(tmp.name, img_256)
                tmp_path = tmp.name
            result  = yolo(tmp_path, verbose=False)[0]
            os.unlink(tmp_path)

            plotted = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
            n_boxes = len(result.boxes) if result.boxes is not None else 0
            st.image(plotted,
                     caption=f"YOLOv8 — {n_boxes} detection(s)  "
                             f"(conf threshold = {result.boxes.conf.min().item():.2f}"
                             f" … {result.boxes.conf.max().item():.2f})"
                             if n_boxes else "YOLOv8 — no detections")


if __name__ == "__main__":
    main()
