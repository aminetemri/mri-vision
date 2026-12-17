# RP3: Brain tumor MRI segmentation and one system for classification, detection and segmentation

Research Project III, Applied Informatics, Vytautas Magnus University (2026).
Student: El Maati Ghadraoui. Supervisor: prof. dr. Vytautas Kučinskas.

Data: BraTS 2021 Task 1 (1,251 glioma patients, 4 MRI sequences), split by patient
with seed 42: 1,000 training patients and 251 test patients, the same split for all three models.
All training was done on free Kaggle GPUs (Tesla T4).

## Results on the 251 test patients

| Model | Task | Main result |
|---|---|---|
| nnU-Net 2D ResEnc M (fold 0, 100 epochs) | Segmentation | mean Dice 0.900 (WT 0.925, TC 0.908, ET 0.868), median HD95 1.4 to 2.5 mm |
| EfficientNetV2-S (ImageNet weights) | Classification | accuracy 96.5%, F1 0.965, AUC 0.995 on 4,016 slices |
| YOLO11s (run A) | Detection | mAP@0.5 0.950, mAP@0.5:0.95 0.757, recall 0.890 |

Note on detection: the first two detection runs had an orientation bug (the boxes were
mirrored across the image diagonal). Those results are invalid. The fixed code is in
`kaggle/rp3_detection.ipynb`.

## Folders

```
rp3/
  kaggle/
    nnunet_train.ipynb        unpack, patient split, nnU-Net format, plan, preprocess, train fold 0
    nnunet_test.ipynb         predict the 251 test patients, Dice / HD95 / NSD evaluation
    rp3_classification.ipynb  slices, EfficientNetV2-S training and test
    rp3_detection.ipynb       boxes from masks (bug fixed), YOLO11s runs A and B, test
  app/
    app.py                    Streamlit web app: the three models + agreement check
    requirements.txt
    run_app.bat               start script for Windows
  results/                    metric files copied from the Kaggle outputs
```

## Run the web app (Windows, CPU)

```
cd app
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

The trained weights are not in the repository (nnU-Net checkpoint 575 MB, EfficientNetV2-S 82 MB,
YOLO11s 19 MB). Put them in `app/models/` like this:
`effnetv2s_best.pth`, `yolo11s_best.pt`, `nnunet/dataset.json`, `nnunet/plans.json`,
`nnunet/fold_0/checkpoint_final.pth`.
BraTS data is not included; get it from the BraTS / Kaggle sources and cite them.

## AI use

Code in this folder was written with help from Claude (Anthropic, Claude Opus 5.5, December 2026)
and then checked, run and adapted by the student. See the declaration of generative AI use in the RP3 report.

Research prototype only. Not a medical device.
