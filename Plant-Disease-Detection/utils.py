"""Shared constants and helpers used by every script in the project.

Keeping the preprocessing in ONE place guarantees that training, evaluation and
the Streamlit app all feed the model exactly the same kind of input.
"""
import json
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "PlantVillage"
SPLITS_CSV = BASE_DIR / "dataset" / "splits.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODEL_PATH = MODELS_DIR / "best_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
HISTORY_PATH = REPORTS_DIR / "history.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# ----------------------------------------------------------------------------
# Image settings
# ----------------------------------------------------------------------------
IMG_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def decode_and_resize(image_bytes):
    """Decode raw image bytes into a float32 tensor of shape (224, 224, 3).

    Pixel values stay in the 0-255 range. The MobileNetV2 scaling to [-1, 1]
    is done by a Rescaling layer *inside* the model, so it is applied
    identically in training and prediction.
    Raises tf.errors.InvalidArgumentError for undecodable data.
    """
    import tensorflow as tf

    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE, method="bilinear")
    return tf.cast(image, tf.float32)


def load_image_file(path):
    """Read an image file from disk and preprocess it (used for training data)."""
    import tensorflow as tf

    return decode_and_resize(tf.io.read_file(path))


def load_class_names():
    """Return the ordered list of class names saved during training."""
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_class_name(class_name):
    """Split a PlantVillage folder name into (plant, condition, is_healthy).

    'Corn_(maize)___Common_rust_' -> ('Corn (maize)', 'Common rust', False)
    """
    plant, _, condition = class_name.partition("___")
    plant = plant.replace("_", " ").strip()
    condition = condition.replace("_", " ").strip()
    return plant, condition[:1].upper() + condition[1:], condition.lower() == "healthy"
