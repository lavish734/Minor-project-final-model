"""
train_cnn_h5.py  —  Train/Test Split (No K-Fold)
=================================================
Strategy:
  1. 70% Train  |  15% Validation  |  15% Final Test
  2. Train CNN with augmentation, EarlyStopping, ReduceLROnPlateau
  3. Best model saved -> model/fingerprint_blood_group.h5

Dataset layout:
  dataset/
    A+/  A-/  AB+/  AB-/  B+/  B-/  O+/  O-/

Usage:
  pip install tensorflow opencv-python pillow scikit-learn matplotlib seaborn
  python train_cnn_h5.py
  python train_cnn_h5.py --data_dir path/to/dataset --epochs 80
"""

import argparse
import os
import warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (must match app.py)
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]
IMG_SIZE    = (96, 96)
CHANNELS    = 1
MODEL_OUT   = "model/fingerprint_blood_group.h5"
EXTS        = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(data_dir: str):
    data_dir = Path(data_dir)
    X, y = [], []

    print("\nLoading images ...")
    for cls_name in CLASS_NAMES:
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            print(f"  [WARN] Folder not found: {cls_dir}  - skipping")
            continue

        count = 0
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in EXTS:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img  = cv2.resize(img, IMG_SIZE)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img  = clahe.apply(img)
            img  = img.astype(np.float32) / 255.0

            X.append(img)
            y.append(CLASS_NAMES.index(cls_name))
            count += 1

        print(f"  OK  {cls_name:5s}  ->  {count} images")

    if not X:
        raise RuntimeError(
            f"No images found under '{data_dir}'.\n"
            "Subfolders must be named exactly: A+, A-, AB+, AB-, B+, B-, O+, O-"
        )

    X = np.array(X)[..., np.newaxis]   # (N, 96, 96, 1)
    y = np.array(y)
    print(f"\n  Total: {len(X)} images  |  {len(np.unique(y))} classes\n")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL
# ─────────────────────────────────────────────────────────────────────────────
def build_model(n_classes):
    from tensorflow.keras import layers, models, regularizers

    inp = layers.Input(shape=(*IMG_SIZE, CHANNELS))

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    # Block 4
    x = layers.Conv2D(256, 3, padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    # Dense head
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAIN
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    import tensorflow as tf
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    print("=" * 60)
    print("  Fingerprint Blood Group CNN Trainer")
    print("=" * 60)
    print(f"  TensorFlow  : {tf.__version__}")
    print(f"  GPUs        : {tf.config.list_physical_devices('GPU')}")
    print(f"  Dataset dir : {args.data_dir}")
    print(f"  Image size  : {IMG_SIZE}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Output      : {args.output}")

    os.makedirs(Path(args.output).parent, exist_ok=True)

    # Load
    X, y = load_dataset(args.data_dir)
    n_classes = len(CLASS_NAMES)

    # ── Split: 70% train | 15% val | 15% test ────────────────────────────────
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"\n  Split:")
    print(f"    Train : {len(X_train)} images  (70%)")
    print(f"    Val   : {len(X_val)}  images  (15%)")
    print(f"    Test  : {len(X_test)} images  (15%)")

    # ── Augmentation ──────────────────────────────────────────────────────────
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.12,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    datagen.fit(X_train)

    # ── Build & compile ───────────────────────────────────────────────────────
    print("\nBuilding model ...")
    model = build_model(n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            args.output,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=20,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # ── Fit ───────────────────────────────────────────────────────────────────
    print("\nTraining ...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=args.batch_size),
        epochs=args.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    # ── Evaluate on test set ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Final Evaluation on Test Set (15%)")
    print("=" * 60)
    best_model = tf.keras.models.load_model(args.output)
    test_loss, test_acc = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")

    y_pred = np.argmax(best_model.predict(X_test, verbose=0), axis=1)
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_history(history)
    _plot_confusion(y_test, y_pred)

    print(f"\n  DONE  -  model saved to: {args.output}")
    print("  Place it in your project's model/ folder and run app.py\n")


# ─────────────────────────────────────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(history.history["accuracy"],     label="Train", color="#2563eb")
    ax.plot(history.history["val_accuracy"], label="Val",   color="#16a34a")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(history.history["loss"],     label="Train", color="#2563eb")
    ax.plot(history.history["val_loss"], label="Val",   color="#16a34a")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    print("  Training curves saved -> training_history.png")
    plt.close()


def _plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("  Confusion matrix saved -> confusion_matrix.png")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CNN (train/val/test split) for fingerprint blood-group detection"
    )
    parser.add_argument("--data_dir",   default="dataset",   help="Root dataset folder")
    parser.add_argument("--epochs",     default=80,  type=int)
    parser.add_argument("--batch_size", default=32,  type=int)
    parser.add_argument("--lr",         default=1e-3, type=float)
    parser.add_argument("--output",     default=MODEL_OUT,   help="Output .h5 path")
    args = parser.parse_args()

    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit("TensorFlow not found. Run:  pip install tensorflow")

    try:
        import seaborn
    except ImportError:
        raise SystemExit("Seaborn not found. Run:  pip install seaborn")

    train(args)
