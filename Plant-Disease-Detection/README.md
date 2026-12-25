# 🌿 AgroVision AI – Plant Disease Detection System

An AI-based system that recognises the plant and the disease from a single leaf photograph.
It uses **MobileNetV2 transfer learning** (TensorFlow/Keras) trained on the **PlantVillage** dataset and a
**Streamlit** web interface that shows the predicted disease, the confidence and general treatment / prevention advice.

> Academic project. The advice shown by the application is general guidance only and does not replace an agricultural expert.

## Features

- Upload a leaf image (JPG, JPEG, PNG) and see it displayed in the app
- Predicts **plant name**, **disease name**, **healthy / diseased** status and **confidence (%)**, plus the top-3 predictions
- Disease description, treatment and prevention recommendations
- Warning when the prediction confidence is low (< 70 %)
- Error handling for invalid/corrupted images and missing model files
- The same preprocessing function (`utils.py`) is used for training, evaluation and prediction
- Evaluation with accuracy, precision, recall, F1-score, confusion matrix and training curves

## Technologies

Python · TensorFlow / Keras (MobileNetV2) · NumPy · Pandas · Scikit-learn · Matplotlib · Streamlit · Pillow

## Dataset

[PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (use the `color` folder).

The copy used for the results in this repository contains **14 classes / 13,483 images** (Apple, Blueberry, Cherry, Corn, Grape),
which is a subset of the 38 PlantVillage classes. The scripts detect the classes automatically, so the full
38-class dataset also works without code changes (but the shipped model only knows the 14 classes).

The dataset is **not** stored in this repository. To set it up:

1. Download and extract the dataset from Kaggle (or `kaggle datasets download -d abdallahalidev/plantvillage-dataset`).
2. Run `python prepare_dataset.py --source "path/to/plantvillage dataset/color"`
   (or copy the class folders into `dataset/PlantVillage/<class_name>/` and run `python prepare_dataset.py`).

## Project structure

```
Plant-Disease-Detection/
├── app.py                  Streamlit web application
├── train_model.py          MobileNetV2 training + fine-tuning
├── evaluate_model.py       Test-set evaluation, graphs, confusion matrix
├── prepare_dataset.py      Dataset copy, corrupted-image check, 70/15/15 split
├── utils.py                Shared paths and image preprocessing
├── disease_info.py         Disease descriptions / treatment / prevention text
├── capture_screenshots.py  Captures real app screenshots (also an end-to-end UI test)
├── generate_report.py      Builds project_report.pdf from the real results
├── dataset/PlantVillage/   Images (not committed)
├── models/                 best_model.keras, class_names.json
├── reports/                accuracy.png, loss.png, confusion_matrix.png, metrics.json, screenshots/ ...
├── requirements.txt
├── requirements-report.txt Extra packages only for screenshots + PDF report
├── README.md
└── project_report.pdf
```

## Installation

Python 3.10 – 3.12 is required (TensorFlow 2.18 does not support newer versions on all platforms).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Model training

```bash
python prepare_dataset.py      # validates images, creates dataset/splits.csv (70/15/15)
python train_model.py          # Phase 1: frozen base, Phase 2: fine-tune top 30 layers
python evaluate_model.py       # metrics + reports/accuracy.png, loss.png, confusion_matrix.png
```

Optional arguments for `train_model.py`: `--epochs 10 --fine-tune-epochs 8 --batch-size 32`.
Training on a CPU takes a while (see the training time stored in `reports/history.json`).

The best model is saved as `models/best_model.keras` and the class labels as `models/class_names.json`.

## Run the application

```bash
streamlit run app.py
```

Open the URL shown in the terminal (normally http://localhost:8501), choose **Disease Detection** in the sidebar and upload a leaf image.

## Results

Measured by `evaluate_model.py` on the held-out **test set of 2,023 images** (never used for training; 14 classes, 70/15/15 split with seed 42).
Training ran on a laptop CPU for 67.2 minutes (10 epochs frozen base + 8 epochs fine-tuning). Full numbers: `reports/metrics.json`, `reports/classification_report.txt`.

| Metric    | Macro average | Weighted average |
|-----------|---------------|------------------|
| Accuracy  | 97.97 %       | 97.97 %          |
| Precision | 97.49 %       | 97.99 %          |
| Recall    | 97.64 %       | 97.97 %          |
| F1-score  | 97.55 %       | 97.97 %          |

The weakest class is *Corn – Cercospora leaf spot / Gray leaf spot* (F1 0.8497), which is mostly confused with *Northern Leaf Blight*
(see `reports/confusion_matrix.png`). Results are specific to this 14-class subset and to PlantVillage's controlled images.

## Optional: regenerate screenshots and the PDF report

```bash
pip install -r requirements-report.txt
python capture_screenshots.py     # needs Microsoft Edge installed
python generate_report.py
```

## Upload to GitHub

Create an empty **public** repository on GitHub (without README), then run in the project folder:

```bash
git init
git add .
git commit -m "AgroVision AI - Plant Disease Detection System"
git branch -M main
git remote add origin https://github.com/<your-username>/Plant-Disease-Detection.git
git push -u origin main
```

`models/best_model.keras` is small enough for a normal GitHub push (limit: 100 MB per file). The dataset is excluded by `.gitignore`.

## Limitations

- PlantVillage images have plain backgrounds; accuracy on real field photos can be lower than the test-set results above.
- The model only recognises the classes it was trained on. It has no "not a leaf" class, so other plants or non-leaf images are
  still assigned to one of the known classes (sometimes with high confidence - the low-confidence warning does not catch these cases).
