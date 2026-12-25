"""Train a MobileNetV2 transfer-learning model on PlantVillage.

Phase 1: MobileNetV2 base frozen, only the new classification head is trained.
Phase 2: the top layers of the base are unfrozen and fine-tuned with a small
         learning rate.

The best model (lowest validation loss over both phases) is stored in
models/best_model.keras, class labels in models/class_names.json and the
training curves' data in reports/history.json.

Usage:  python train_model.py [--epochs 10] [--fine-tune-epochs 8] [--batch-size 32]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from utils import (CLASS_NAMES_PATH, HISTORY_PATH, IMG_SIZE, MODEL_PATH,
                   MODELS_DIR, REPORTS_DIR, SPLITS_CSV, BASE_DIR,
                   load_image_file)

SEED = 42
FINE_TUNE_LAYERS = 30  # number of top MobileNetV2 layers to unfreeze


def make_dataset(df, class_to_idx, batch_size, training):
    """Build a tf.data pipeline of (image, one-hot label) batches."""
    paths = [str(BASE_DIR / p) for p in df["filepath"]]
    labels = keras.utils.to_categorical(df["label"].map(class_to_idx), num_classes=len(class_to_idx))
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image_file(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes):
    """MobileNetV2 (ImageNet) -> GAP -> Dropout -> Dense softmax."""
    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False  # frozen initially

    # Augmentation layers are only active during training.
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
    ], name="augmentation")

    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)  # [0,255] -> [-1,1]
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="plant_disease_mobilenetv2"), base


def unfreeze_top_layers(base):
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base.layers:  # never train BatchNorm statistics
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=10, help="max epochs for phase 1 (frozen base)")
    parser.add_argument("--fine-tune-epochs", type=int, default=8, help="max epochs for phase 2 (fine-tuning)")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not SPLITS_CSV.exists():
        raise SystemExit("dataset/splits.csv not found. Run:  python prepare_dataset.py")

    keras.utils.set_random_seed(SEED)
    splits = pd.read_csv(SPLITS_CSV)
    class_names = sorted(splits["label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)  # determined automatically from the dataset
    print(f"Classes ({num_classes}): {class_names}")

    train_df, val_df = (splits[splits["split"] == s] for s in ("train", "val"))
    train_ds = make_dataset(train_df, class_to_idx, args.batch_size, training=True)
    val_ds = make_dataset(val_df, class_to_idx, args.batch_size, training=False)
    print(f"Train: {len(train_df)}  Validation: {len(val_df)}")

    # Balance the loss for classes with fewer images.
    y_train = train_df["label"].map(class_to_idx).to_numpy()
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    class_weight = dict(enumerate(weights))

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    model, base = build_model(num_classes)
    model.summary()

    def callbacks(threshold=None, patience=3):
        return [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True,
                                            initial_value_threshold=threshold, verbose=1),
        ]

    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": [], "phase": []}

    def record(h, phase):
        for k in ("accuracy", "val_accuracy", "loss", "val_loss"):
            history[k] += [float(v) for v in h.history[k]]
        history["phase"] += [phase] * len(h.history["loss"])

    start = time.time()
    print("\n=== Phase 1: training the classification head (base frozen) ===")
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                   class_weight=class_weight, callbacks=callbacks())
    record(h1, 1)
    best_val_loss = min(h1.history["val_loss"])

    print(f"\n=== Phase 2: fine-tuning the top {FINE_TUNE_LAYERS} MobileNetV2 layers ===")
    unfreeze_top_layers(base)
    compile_model(model, 1e-5)  # must re-compile after changing trainable flags
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                   class_weight=class_weight, callbacks=callbacks(threshold=best_val_loss))
    record(h2, 2)

    history["training_time_minutes"] = round((time.time() - start) / 60, 1)
    history["batch_size"] = args.batch_size
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining finished in {history['training_time_minutes']} min.")
    print(f"Best model saved to {MODEL_PATH}; class labels saved to {CLASS_NAMES_PATH}")
    print("Next: python evaluate_model.py")


if __name__ == "__main__":
    main()
