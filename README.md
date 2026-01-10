# MRI Vision — Brain Tumor Classification & Detection

A multi-model deep learning pipeline for brain tumor detection in MRI scans, built on the [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). The system combines classical machine learning, convolutional neural networks, and modern object detection into a unified Streamlit web application.

---

## Methods

| Model | Task | Architecture |
|---|---|---|
| Logistic Regression | Binary classification (tumor / no tumor) | Flattened pixel features + StandardScaler |
| SVM (RBF kernel) | Binary classification | Flattened pixel features + StandardScaler |
| CNN | Binary classification | Custom ConvNet — 64×64 grayscale input |
| YOLOv8n | Tumor bounding-box detection | Ultralytics YOLOv8 nano, trained on converted masks |
| U-Net | Pixel-level tumor segmentation | Encoder-decoder with skip connections |

All classifiers are evaluated on a held-out 20% test split (stratified, `random_state=42`).

---

## Results

### Classification (test accuracy)

| Model | Accuracy |
|---|---|
| SVM (RBF, C=10) | **94.5%** |
| Logistic Regression | 91.0% |
| CNN | 88.5% |

### Detection

| Model | mAP@0.5 |
|---|---|
| YOLOv8n | **0.617** |

---

## Project Structure

```
MRI_Project/
├── app/
│   └── app.py                  # Streamlit web application
├── src/
│   ├── data_loading.py         # Dataset loader (LGG kaggle_3m format)
│   ├── feature_extraction.py   # Flattening + resizing for classical ML
│   ├── train_lr_svm.py         # Train Logistic Regression and SVM
│   ├── train_classification.py # Train CNN classifier
│   ├── train_segmentation.py   # Train U-Net segmentation model
│   ├── train_yolo.py           # Convert masks → YOLO labels, train YOLOv8
│   ├── evaluate_all.py         # Unified evaluation — generates all result plots
│   └── export_segmentation_examples.py
├── models/                     # Saved model files (not tracked in git)
│   ├── classification_cnn.h5
│   ├── segmentation_unet.h5
│   ├── lr_model.pkl
│   ├── svm_model.pkl
│   └── feature_scaler.pkl
├── results/                    # Auto-generated plots and metrics
├── data/                       # Dataset (not tracked in git)
│   └── kaggle_3m/
└── requirements.txt
```

---

## Installation

**Python 3.10–3.12 recommended.**

```bash
# Clone the repository
git clone https://github.com/aminetemri/mri-vision.git
cd mri-vision

# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset

Download the [LGG MRI Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) from Kaggle and place it at:

```
data/kaggle_3m/
```

### Models

The trained model files (`.h5`, `.pkl`, `.pt`) are not included in this repository due to their size. Train them by running the scripts in `src/` in the following order:

```bash
python src/train_lr_svm.py           # Logistic Regression + SVM
python src/train_classification.py   # CNN
python src/train_segmentation.py     # U-Net
python src/train_yolo.py             # YOLOv8
```

---

## Evaluate All Models

Run the unified evaluation script to regenerate all confusion matrices, learning curves, and the model comparison chart:

```bash
python src/evaluate_all.py
```

Outputs are saved to `results/`:

| File | Description |
|---|---|
| `cnn_confusion_matrix.png` | CNN confusion matrix |
| `cnn_training_curves.png` | CNN loss and accuracy per epoch |
| `lr_confusion_matrix.png` | Logistic Regression confusion matrix |
| `lr_learning_curve.png` | LR learning curve (cross-validated) |
| `svm_confusion_matrix.png` | SVM confusion matrix |
| `svm_learning_curve.png` | SVM learning curve (cross-validated) |
| `yolo_detection_samples.png` | YOLOv8 detections on 5 validation images |
| `model_accuracy_comparison.png` | Bar chart comparing all classifiers |

> The script gracefully skips any model whose file is not present in `models/`.

---

## Streamlit App

Launch the interactive web application from the project root:

```bash
streamlit run app/app.py
```

The app provides:

- **Upload** any brain MRI image (PNG / JPG)
- **Classification** by CNN, Logistic Regression, and SVM simultaneously
- **Segmentation** overlay using the trained U-Net
- **Detection** bounding boxes via YOLOv8 (optional, toggle in sidebar)

---

## Dependencies

| Package | Purpose |
|---|---|
| `tensorflow` | CNN and U-Net training/inference |
| `ultralytics` | YOLOv8 training and inference |
| `scikit-learn` | Logistic Regression, SVM, evaluation metrics |
| `opencv-python` | Image preprocessing |
| `streamlit` | Web application |
| `numpy`, `pandas`, `matplotlib` | Data handling and visualization |
| `albumentations` | Data augmentation |
| `pillow` | Image I/O |

---

## License

This project is released for academic and research purposes.
