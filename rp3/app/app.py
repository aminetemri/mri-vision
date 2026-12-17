"""
RP3 Brain Tumor MRI app
Classification: EfficientNetV2-S | Detection: YOLO11s | Segmentation: nnU-Net 2D ResEnc M
All three models were trained on BraTS 2021 with the same patient split.
Research prototype only. Not for clinical use.

Code written with help from Claude (Anthropic, Claude Opus 5.5, December 2026),
then checked, run and adapted by the student (El Maati Ghadraoui).
"""
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
CLS_W = MODELS / "effnetv2s_best.pth"
DET_W = MODELS / "yolo11s_best.pt"
SEG_DIR = MODELS / "nnunet"
DEMO = ROOT / "demo"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODS = ["t1", "t1ce", "t2", "flair"]      # nnU-Net channel order
CLS_MODS = ["flair", "t1ce", "t2"]         # channel order used for EfficientNet and YOLO
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

st.set_page_config(page_title="RP3 Brain Tumor MRI", layout="wide")


# ---------------- helpers ----------------
def norm(v):
    """Same intensity scaling as in training: 1st to 99th percentile inside the brain."""
    b = v[v > 0]
    if b.size == 0:
        return np.zeros(v.shape, dtype=np.uint8)
    lo, hi = np.percentile(b, [1, 99])
    return (np.clip((v - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def modality_of(name):
    n = name.lower().replace(".nii.gz", "").replace(".nii", "")
    for k in ["t1ce", "flair", "seg", "t2", "t1"]:
        if n.endswith("_" + k):
            return k
    return None


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


# ---------------- models (loaded once) ----------------
@st.cache_resource
def load_cls():
    from torchvision.models import efficientnet_v2_s
    m = efficientnet_v2_s(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m.load_state_dict(torch.load(CLS_W, map_location=DEV))
    return m.to(DEV).eval()


@st.cache_resource
def load_det():
    from ultralytics import YOLO
    return YOLO(str(DET_W))


@st.cache_resource
def load_seg():
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                        perform_everything_on_device=(DEV == "cuda"),
                        device=torch.device(DEV), verbose=False,
                        verbose_preprocessing=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(str(SEG_DIR), use_folds=(0,),
                                           checkpoint_name="checkpoint_final.pth")
    return p


# ---------------- the 3 stages ----------------
def run_classification(vol, zs):
    model = load_cls()
    probs = np.zeros(vol.shape[3], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(zs), 32):
            b = zs[i:i + 32]
            x = torch.from_numpy(np.stack([vol[:, :, :, z] for z in b])).float() / 255
            x = ((x - MEAN) / STD).to(DEV)
            probs[b] = torch.sigmoid(model(x)).squeeze(1).cpu().numpy()
    return probs


def run_detection(vol, zs):
    model = load_det()
    det = {}
    # rows = y, cols = x: the same orientation as in YOLO training (v4) and as the slice viewer
    imgs = [Image.fromarray(np.ascontiguousarray(vol[:, :, :, z].transpose(2, 1, 0))) for z in zs]
    for i in range(0, len(imgs), 32):
        res = model.predict(imgs[i:i + 32], imgsz=256, conf=0.25, verbose=False,
                            device=0 if DEV == "cuda" else "cpu")
        for z, r in zip(zs[i:i + 32], res):
            det[int(z)] = [(*bx.xyxy[0].tolist(), float(bx.conf[0])) for bx in r.boxes]
    return det


def run_segmentation(paths):
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    img, props = SimpleITKIO().read_images([str(paths[m]) for m in MODS])
    seg = load_seg().predict_single_npy_array(img, props, None, None, False)
    return np.asarray(seg).transpose(2, 1, 0).astype(np.uint8)   # back to nibabel order (x, y, z)


def analyse(paths):
    raw = {m: np.asarray(nib.load(str(paths[m])).dataobj, dtype=np.float32) for m in MODS}
    vol = np.stack([norm(raw[m]) for m in CLS_MODS])
    brain_area = (raw["flair"] > 0).sum(axis=(0, 1))
    zs = np.where(brain_area > 3000)[0]
    out = {"vol": vol, "flair": vol[0], "zs": zs}
    with st.status("Running the 3 models...", expanded=True) as s:
        st.write("1/3 Classification (EfficientNetV2-S)")
        out["probs"] = run_classification(vol, zs)
        st.write("2/3 Detection (YOLO11s)")
        out["det"] = run_detection(vol, zs)
        st.write("3/3 Segmentation (nnU-Net), this is the slow part on CPU")
        out["seg"] = run_segmentation(paths)
        s.update(label="Done", state="complete")
    if "seg" in paths:
        out["gt"] = np.asarray(nib.load(str(paths["seg"])).dataobj).astype(np.uint8)
    return out


# ---------------- drawing ----------------
SEG_COLORS = {1: (0.0, 0.9, 0.0, 0.45),   # edema
              2: (1.0, 0.1, 0.1, 0.55),   # necrotic / non-enhancing core
              3: (1.0, 0.9, 0.0, 0.65)}   # enhancing tumor


def overlay(label_slice):
    rgba = np.zeros(label_slice.shape + (4,))
    for k, c in SEG_COLORS.items():
        rgba[label_slice == k] = c
    return rgba


def show(ax, img, title):
    ax.imshow(img, cmap="gray")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


# ---------------- page ----------------
st.title("Brain Tumor MRI: classification, detection and segmentation")
st.caption("RP3 prototype. Models trained on BraTS 2021 (Kaggle, 2x T4). "
           "Research use only, not a medical device.")

needed = [CLS_W, DET_W, SEG_DIR / "plans.json", SEG_DIR / "dataset.json",
          SEG_DIR / "fold_0" / "checkpoint_final.pth"]
missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
if missing:
    st.error("Model files are missing: " + ", ".join(missing))
    st.stop()

with st.sidebar:
    st.header("1. Load a patient")
    st.write("Upload the 4 BraTS files (t1, t1ce, t2, flair). "
             "The seg file is optional, it is used to compare with the doctor's outline.")
    files = st.file_uploader("NIfTI files", type=["gz", "nii"], accept_multiple_files=True)
    st.write("Or pick a demo patient:")
    TEST_SET = {"BraTS2021_00156", "BraTS2021_00491", "BraTS2021_01637"}
    demo_dirs = sorted(d for d in DEMO.iterdir() if d.is_dir()) if DEMO.exists() else []
    label = {d.name: d.name + (" (test)" if d.name in TEST_SET else " (train)") for d in demo_dirs}
    pick = st.selectbox("Demo patient", [d.name for d in demo_dirs],
                        format_func=lambda n: label[n]) if demo_dirs else None
    demo_files = sorted((DEMO / pick).glob("*.nii*")) if pick else []
    use_demo = st.button("Use demo patient", disabled=len(demo_files) < 4)
    st.divider()
    st.write(f"Device: **{DEV.upper()}**")

if use_demo:
    st.session_state["paths"] = {modality_of(p.name): p for p in demo_files if modality_of(p.name)}
    st.session_state["key"] = "demo"
    st.session_state["patient"] = pick
    st.session_state.pop("result", None)
elif files:
    key = tuple(sorted((f.name, f.size) for f in files))
    if st.session_state.get("key") != key:
        tmp = Path(tempfile.mkdtemp())
        paths = {}
        for f in files:
            m = modality_of(f.name)
            if m:
                p = tmp / f.name
                p.write_bytes(f.getbuffer())
                paths[m] = p
        st.session_state["paths"], st.session_state["key"] = paths, key
        st.session_state["patient"] = files[0].name.split("_")[0] + "_" + files[0].name.split("_")[1] if "_" in files[0].name else "uploaded"
        st.session_state.pop("result", None)

paths = st.session_state.get("paths")
if not paths:
    st.info("Upload a patient or click 'Use demo patient' in the sidebar.")
    st.stop()
lack = [m for m in MODS if m not in paths]
if lack:
    st.warning("Missing files: " + ", ".join(lack) +
               ". File names must end with _t1, _t1ce, _t2, _flair (.nii.gz).")
    st.stop()

if "result" not in st.session_state:
    st.session_state["result"] = analyse(paths)
R = st.session_state["result"]
zs, probs, det, seg, flair = R["zs"], R["probs"], R["det"], R["seg"], R["flair"]

# ---- patient summary ----
seg_area = (seg > 0).sum(axis=(0, 1))
cls_pos = [int(z) for z in zs if probs[z] > 0.5]
det_pos = [int(z) for z in zs if det.get(int(z))]
vols = {"Whole tumor": int((seg > 0).sum()), "Tumor core": int((seg >= 2).sum()),
        "Enhancing tumor": int((seg == 3).sum())}
voxel_mm3 = float(np.prod(nib.load(str(paths["flair"])).header.get_zooms()[:3]))

st.header(f"2. Patient summary: {st.session_state.get('patient', '')}")
c1, c2, c3 = st.columns(3)
c1.metric("Classification", "Tumor" if len(cls_pos) >= 3 else "No tumor",
          f"{len(cls_pos)} of {len(zs)} slices with tumor", delta_color="off")
c2.metric("Detection", "Tumor" if len(det_pos) >= 3 else "No tumor",
          f"boxes on {len(det_pos)} slices", delta_color="off")
c3.metric("Segmentation", f"{vols['Whole tumor'] * voxel_mm3 / 1000:.1f} cm³",
          "whole tumor volume", delta_color="off")
st.write(" | ".join(f"**{k}:** {v * voxel_mm3 / 1000:.1f} cm³" for k, v in vols.items()))

# ---- do the 3 models agree? ----
cls_t = probs[zs] > 0.5
seg_t = seg_area[zs] >= 100
det_t = np.array([bool(det.get(int(z))) for z in zs])
agree = (cls_t == seg_t) & (seg_t == det_t)
st.subheader("Do the 3 models agree?")
st.write(f"All 3 models give the same answer (tumor / no tumor) on **{agree.mean() * 100:.0f}%** "
         f"of the {len(zs)} brain slices. Slices where they disagree are worth a second look.")

if "gt" in R:
    gt = R["gt"]
    d = {"Whole tumor": dice(seg > 0, gt > 0),
         "Tumor core": dice(seg >= 2, np.isin(gt, [1, 4])),
         "Enhancing tumor": dice(seg == 3, gt == 4)}
    st.write("**Dice against the doctor's outline:** " +
             " | ".join(f"{k}: {v:.3f}" for k, v in d.items()))

# ---- slice viewer ----
st.header("3. Slice viewer")
default = int(np.argmax(seg_area)) if seg_area.max() > 0 else int(zs[len(zs) // 2])
z = st.slider("Slice", int(zs.min()), int(zs.max()), default)
show_gt = "gt" in R and st.checkbox("Show the doctor's outline (white line)", value=True)

img = flair[:, :, z].T
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
show(axes[0], img, f"Classification: tumor probability {probs[z]:.2f}")
show(axes[1], img, f"Detection: {len(det.get(z, []))} box(es)")
for x1, y1, x2, y2, conf in det.get(z, []):
    axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="cyan", lw=2))
    axes[1].text(x1, y1 - 3, f"tumor {conf:.2f}", color="cyan", fontsize=9)
show(axes[2], img, "Segmentation (nnU-Net)")
axes[2].imshow(overlay(seg[:, :, z].T))
if show_gt:
    axes[2].contour((R["gt"][:, :, z] > 0).T, levels=[0.5], colors="white", linewidths=2.2)
plt.tight_layout()
st.pyplot(fig)
st.caption("Colors: green = edema, red = necrotic core, yellow = enhancing tumor.")

# ---- per-slice chart ----
st.header("4. All slices")
df = pd.DataFrame({
    "slice": zs,
    "classification": probs[zs],
    "tumor area (seg)": seg_area[zs] / max(seg_area.max(), 1),
    "detection": [max([b[4] for b in det.get(int(s), [])], default=0) for s in zs],
}).set_index("slice")
st.line_chart(df)
st.download_button("Download per-slice results (CSV)", df.to_csv().encode(), "slice_results.csv")
