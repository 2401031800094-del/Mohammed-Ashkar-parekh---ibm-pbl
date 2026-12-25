"""Generate project_report.pdf from the REAL outputs of this project.

All numbers come from reports/metrics.json, reports/history.json and
reports/dataset_summary.json; figures come from reports/*.png and the
screenshots captured by capture_screenshots.py.

Extra requirements:  pip install -r requirements-report.txt
Usage:  python generate_report.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from utils import BASE_DIR, HISTORY_PATH, METRICS_PATH, REPORTS_DIR

OUT = BASE_DIR / "project_report.pdf"
SHOTS = REPORTS_DIR / "screenshots"
GREEN = colors.HexColor("#1b5e20")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, textColor=GREEN, spaceBefore=10, spaceAfter=8)
CAP = ParagraphStyle("cap", parent=ss["Italic"], fontSize=9, alignment=TA_CENTER, spaceAfter=10)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="â€¢") for t in items]


def figure(path, caption, max_w=15.5 * cm, max_h=11 * cm):
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    return [Image(str(path), width=w * scale, height=h * scale), P(caption, CAP)]


def table(data, col_widths=None, font=9):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f8f1")]),
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    return t


def draw_workflow(path):
    """Simple system workflow diagram."""
    steps = ["PlantVillage\nimages", "prepare_dataset.py\nvalidate + 70/15/15 split",
             "train_model.py\nMobileNetV2 + fine-tune", "best_model.keras\nclass_names.json",
             "evaluate_model.py\nmetrics + graphs", "app.py (Streamlit)\nupload, predict, advice"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    ax.set_xlim(0, 6 * 1.8)
    ax.set_ylim(0, 1)
    for i, s in enumerate(steps):
        x = i * 1.8 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.3), 1.45, 0.4, boxstyle="round,pad=0.02", fc="#e8f5e9", ec="#1b5e20"))
        ax.text(x + 0.725, 0.5, s, ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.78, 0.5), xytext=(x + 1.47, 0.5),
                        arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.5))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def pct(x):
    return f"{x * 100:.2f}%"


def nice(name):
    return name.replace("___", " - ").replace("_", " ")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"AgroVision AI - Plant Disease Detection System | Page {doc.page}")
    canvas.restoreState()


def main():
    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    with open(HISTORY_PATH, encoding="utf-8") as f:
        hist = json.load(f)
    with open(REPORTS_DIR / "dataset_summary.json", encoding="utf-8") as f:
        ds = json.load(f)

    n_cls = ds["num_classes"]
    sp = ds["split_counts"]
    e1, e2 = hist["phase"].count(1), hist["phase"].count(2)
    macro, weighted = metrics["macro"], metrics["weighted"]
    per_class = metrics["per_class"]
    worst = min(per_class.items(), key=lambda kv: kv[1]["f1-score"])
    best_val_acc = max(hist["val_accuracy"])
    workflow_png = REPORTS_DIR / "workflow.png"
    draw_workflow(workflow_png)

    s = []  # story
    # ---------------- Title page ----------------
    s += [Spacer(1, 3 * cm), P("AgroVision AI", ParagraphStyle("t1", parent=H1, fontSize=30, alignment=TA_CENTER)),
          P("Plant Disease Detection System", ParagraphStyle("t2", parent=H1, fontSize=20, alignment=TA_CENTER)),
          P("An AI-based system using MobileNetV2 Transfer Learning and Streamlit", CENTER), Spacer(1, 1.5 * cm),
          P("<b>Project Report</b>", CENTER), Spacer(1, 2 * cm),
          P("Submitted by: <b>[Student Name]</b>", CENTER),
          P("College: <b>[College Name]</b>", CENTER),
          P("Department: <b>[Department]</b>", CENTER),
          P("Academic Year: <b>[Academic Year]</b>", CENTER), PageBreak()]

    # ---------------- 1-5 ----------------
    s += [P("1. Project Title", H1), P("AgroVision AI - Plant Disease Detection System"),
          P("2. Abstract", H1),
          P("Plant diseases cause major losses in crop yield and quality, and manual diagnosis requires expert knowledge. "
            "This project presents <b>AgroVision AI</b>, a deep-learning based web application that identifies the plant "
            "species and its disease from a single leaf photograph. A MobileNetV2 network pre-trained on ImageNet was adapted "
            "through transfer learning and fine-tuning on the PlantVillage dataset subset available for this project "
            f"({ds['valid_images']:,} images, {n_cls} classes). On the held-out test set of {metrics['test_images']:,} images the trained model achieved "
            f"an accuracy of <b>{pct(metrics['accuracy'])}</b> and a macro F1-score of <b>{pct(macro['f1_score'])}</b>. "
            "The model is served through a Streamlit interface that shows the predicted plant, disease, health status, "
            "confidence, and general treatment and prevention advice."),
          P("3. Introduction", H1),
          P("Agriculture is the backbone of many economies, and leaf diseases are among the main threats to food security. "
            "Early and accurate detection allows timely treatment and reduces the use of unnecessary chemicals. "
            "Convolutional neural networks (CNNs) have shown excellent results in image classification, and transfer learning "
            "makes it possible to build accurate models even with limited hardware and data. This project applies these ideas to "
            "build a simple, usable tool for plant disease recognition."),
          P("4. Problem Statement", H1),
          P("Farmers and gardeners often cannot identify leaf diseases early because expert advice is not always accessible. "
            "Manual inspection is slow, subjective and error-prone. There is a need for an automatic, fast and easy-to-use system "
            "that can recognise plant diseases from a leaf image and give basic guidance."),
          P("5. Objectives", H1)]
    s += bullets([
        "Build an image classifier for plant leaf diseases using MobileNetV2 transfer learning.",
        "Prepare the PlantVillage dataset: class discovery, corrupted image handling, 224 x 224 resizing, 70:15:15 split and augmentation.",
        "Evaluate the model honestly on unseen test data using accuracy, precision, recall, F1-score and a confusion matrix.",
        "Develop a Streamlit web application that predicts the disease, shows the confidence and gives treatment and prevention advice.",
        "Handle invalid input, missing model files and low-confidence predictions gracefully."])

    # ---------------- 6 Dataset ----------------
    s += [P("6. Dataset Description", H1),
          P("The <b>PlantVillage</b> dataset (Kaggle: abdallahalidev/plantvillage-dataset) contains photographs of healthy and diseased "
            "plant leaves captured on a plain background. This project uses the <i>color</i> images. "
            f"<b>Note:</b> the copy of the dataset available in this project contained only <b>{n_cls} of the 38 PlantVillage classes</b> "
            f"(Apple, Blueberry, Cherry, Corn and Grape), totalling {ds['valid_images']:,} images. The model was trained and evaluated only on these "
            "classes; no data from other plants is used and none is claimed. Class labels were generated automatically from the folder names."),
          P(f"All images were verified with Pillow; <b>{len(ds['corrupted_images_excluded'])}</b> corrupted image(s) were found and excluded. "
            "Images were resized to 224 x 224 pixels and split with a fixed random seed (stratified by class) into "
            f"<b>{sp['train']:,}</b> training, <b>{sp['val']:,}</b> validation and <b>{sp['test']:,}</b> test images (70 : 15 : 15). "
            "Augmentation (horizontal/vertical flip, rotation, zoom, contrast) is applied to training data only.")]
    rows = [["Class", "Images"]] + [[nice(c), str(n)] for c, n in ds["images_per_class"].items()]
    s += [table(rows, [11 * cm, 3 * cm]), P("Table 1: Images per class", CAP)]

    # ---------------- 7 Technologies ----------------
    s += [P("7. Technologies Used", H1),
          table([["Technology", "Purpose"],
                 ["Python", "Programming language"],
                 ["TensorFlow / Keras", "Model building, training and inference"],
                 ["MobileNetV2", "Pre-trained CNN backbone (ImageNet)"],
                 ["NumPy, Pandas", "Numerical processing and dataset split tables"],
                 ["Scikit-learn", "Stratified splitting, class weights, evaluation metrics"],
                 ["Matplotlib", "Training graphs and confusion matrix"],
                 ["Streamlit", "Web application interface"],
                 ["Pillow", "Image validation and display"]], [5 * cm, 10 * cm])]

    # ---------------- 8 MobileNetV2 ----------------
    s += [P("8. MobileNetV2 Architecture", H1),
          P("MobileNetV2 (Sandler et al., 2018) is a lightweight CNN designed for efficient inference. Its main building block is the "
            "<b>inverted residual block with a linear bottleneck</b>: a 1x1 convolution expands the number of channels, a 3x3 "
            "<b>depthwise</b> convolution filters each channel separately, and a 1x1 convolution projects back to a narrow bottleneck. "
            "Shortcut connections join the narrow layers. Depthwise separable convolutions greatly reduce computation compared with "
            "standard convolutions, which makes the network suitable for CPUs and mobile devices. For 224 x 224 input, the network "
            "without its classification top outputs a 7 x 7 x 1280 feature map."),
          table([["Layer", "Description"],
                 ["Input", "224 x 224 x 3 RGB image (values 0-255)"],
                 ["Augmentation", "Random flip, rotation, zoom, contrast (training only)"],
                 ["Rescaling", "Maps pixels to [-1, 1] as required by MobileNetV2"],
                 ["MobileNetV2 base", "ImageNet weights, include_top=False, output 7 x 7 x 1280"],
                 ["GlobalAveragePooling2D", "7 x 7 x 1280 -> 1280 features"],
                 ["Dropout (0.3)", "Regularisation"],
                 ["Dense (softmax)", f"{n_cls} outputs (determined automatically from the dataset)"]], [5 * cm, 10 * cm]),
          P("Table 2: Model architecture used in this project", CAP)]

    # ---------------- 9 Transfer learning ----------------
    s += [P("9. Transfer Learning Methodology", H1),
          P("Instead of training a CNN from scratch, a model pre-trained on ImageNet is reused because its early layers already detect "
            "generic features such as edges, textures and shapes. Training was performed in two phases:")]
    s += bullets([
        "<b>Phase 1 - feature extraction:</b> the MobileNetV2 base is frozen and only the new head (pooling, dropout, dense softmax) is trained with Adam (learning rate 1e-3).",
        "<b>Phase 2 - fine-tuning:</b> the top 30 layers of the base are unfrozen (BatchNorm layers stay frozen) and trained with a small learning rate of 1e-5 to adapt high-level features to leaf diseases."])
    s += [P("Categorical cross-entropy loss and the Adam optimiser were used. Class weights compensate for the different number of images per class. "
            "<b>EarlyStopping</b> (monitoring validation loss, restoring the best weights) and <b>ModelCheckpoint</b> (saving the best model to "
            "<i>models/best_model.keras</i>) were used in both phases.")]

    # ---------------- 10 Workflow ----------------
    s += [P("10. System Workflow", H1)] + figure(workflow_png, "Figure 1: Project workflow", max_h=6 * cm)
    s += [P("The same preprocessing function (<i>utils.decode_and_resize</i>) is used for training, evaluation and prediction in the web "
            "application, so the model always receives identically processed images.")]

    # ---------------- 11 Training ----------------
    s += [P("11. Model Training Process", H1),
          P(f"Training ran on a laptop CPU (no GPU) with batch size {hist['batch_size']}. Phase 1 ran for {e1} epoch(s) and Phase 2 (fine-tuning) for {e2} epoch(s) "
            f"(the maximum was 10 and 8; EarlyStopping stops sooner if validation loss stops improving). Total training time was {hist['training_time_minutes']} minutes. "
            f"The best validation accuracy reached during training was {pct(best_val_acc)}.")]
    s += figure(REPORTS_DIR / "accuracy.png", "Figure 2: Training and validation accuracy", max_h=8.5 * cm)
    s += figure(REPORTS_DIR / "loss.png", "Figure 3: Training and validation loss", max_h=8.5 * cm)

    # ---------------- 12 Results ----------------
    s += [PageBreak(), P("12. Model Evaluation Results", H1),
          P(f"The final model (best checkpoint) was evaluated on the test set of {metrics['test_images']:,} images that were never used for "
            "training. The values below were produced by <i>evaluate_model.py</i> and are stored in <i>reports/metrics.json</i>."),
          table([["Metric", "Macro average", "Weighted average"],
                 ["Accuracy", pct(metrics["accuracy"]), pct(metrics["accuracy"])],
                 ["Precision", pct(macro["precision"]), pct(weighted["precision"])],
                 ["Recall", pct(macro["recall"]), pct(weighted["recall"])],
                 ["F1-score", pct(macro["f1_score"]), pct(weighted["f1_score"])]], [5 * cm, 5 * cm, 5 * cm]),
          P("Table 3: Test-set results", CAP)]
    rows = [["Class", "Precision", "Recall", "F1-score", "Support"]]
    for c, v in per_class.items():
        rows.append([nice(c), f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['f1-score']:.4f}", str(int(v["support"]))])
    s += [table(rows, [8 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2 * cm], font=8), P("Table 4: Per-class test results", CAP),
          P(f"The class with the lowest F1-score is <b>{nice(worst[0])}</b> ({worst[1]['f1-score']:.4f}). "
            "The confusion matrix below shows where the model's remaining mistakes occur.")]
    s += figure(REPORTS_DIR / "confusion_matrix.png", "Figure 4: Confusion matrix on the test set", max_h=13 * cm)
    s += [P("<b>Limitation:</b> PlantVillage images are taken under controlled conditions with plain backgrounds. Accuracy on photos taken "
            "in real fields (complex backgrounds, lighting, multiple leaves) can be lower than the test-set values reported here, and the "
            f"model only recognises the {n_cls} classes it was trained on. The model has no 'not a leaf' class, so images of other objects "
            "or of unsupported plants may still be assigned to one of the known classes, sometimes with high confidence.")]

    # ---------------- 13 Screenshots ----------------
    s += [PageBreak(), P("13. Application Screenshots", H1),
          P("The screenshots below were captured automatically from the running Streamlit application (<i>capture_screenshots.py</i>) "
            "using real test-set images and the trained model.")]
    for name, cap in [("01_home.png", "Figure 5: Home page"),
                      ("02_upload.png", "Figure 6: Image upload page"),
                      ("03_prediction_healthy.png", "Figure 7: Prediction for a healthy leaf"),
                      ("04_prediction_diseased.png", "Figure 8: Prediction for a diseased leaf with treatment and prevention advice"),
                      ("05_invalid_image_error.png", "Figure 9: Error handling for an invalid image file"),
                      ("06_low_confidence_warning.png", "Figure 10: Low-confidence warning (confidence below 70%)")]:
        s += figure(SHOTS / name, cap, max_h=15 * cm)

    # ---------------- 14-16 ----------------
    s += [P("14. Conclusion", H1),
          P(f"A MobileNetV2 transfer-learning model was trained on {n_cls} PlantVillage classes and reached {pct(metrics['accuracy'])} "
            "accuracy on unseen test images. It was integrated into an easy-to-use Streamlit application that gives the plant name, disease, "
            "confidence, health status and general recommendations, with handling for invalid images, missing model files and low-confidence predictions. "
            "The project demonstrates that transfer learning is a practical and efficient approach to plant disease recognition."),
          P("15. Future Scope", H1)]
    s += bullets(["Train on the complete 38-class PlantVillage dataset and on field images with real backgrounds to improve robustness.",
                  "Add leaf detection / out-of-distribution detection to reject non-leaf images.",
                  "Convert the model to TensorFlow Lite for an offline mobile application.",
                  "Add local-language support and region-specific treatment recommendations.",
                  "Add explainability (e.g. Grad-CAM) to show which part of the leaf influenced the prediction."])
    s += [P("16. References", H1)]
    s += bullets([
        "Hughes, D. P., and Salath&eacute;, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.",
        "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018.",
        "Mohanty, S. P., Hughes, D. P., and Salath&eacute;, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 7:1419.",
        "PlantVillage Dataset, Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset",
        "Abadi, M. et al. (2016). TensorFlow: Large-scale machine learning on heterogeneous systems. https://www.tensorflow.org",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.",
        "Streamlit documentation: https://docs.streamlit.io"])

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="AgroVision AI - Plant Disease Detection System", author="[Student Name]")
    doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
