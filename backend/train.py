"""
=============================================================================
train.py - Garbage Classification using MobileNetV2 Transfer Learning
=============================================================================
Mata Kuliah  : Pengolahan Citra Digital
Topik        : Klasifikasi Sampah (Garbage Classification)
Model        : MobileNetV2 (Transfer Learning - ImageNet)
Kelas        : cardboard, glass, metal, paper, plastic, trash
=============================================================================

Struktur folder yang diperlukan:
    Project-TA/
    ├── Garbage classification/     <- Dataset (sudah ada)
    │   ├── cardboard/
    │   ├── glass/
    │   ├── metal/
    │   ├── paper/
    │   ├── plastic/
    │   └── trash/
    ├── trained_model/              <- Dibuat otomatis
    │   └── garbage_classifier.keras
    ├── results/                    <- Dibuat otomatis
    │   ├── confusion_matrix.png
    │   ├── training_curves.png
    │   └── classification_report.txt
    └── train.py                    <- Script ini
=============================================================================
"""

import os
import sys
import warnings
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend untuk server/headless
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import tensorflow as tf
import keras
from keras import layers, models, optimizers
from keras.applications import MobileNetV2
from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard
)

# Suppress warnings untuk output yang lebih bersih
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ===========================================================================
# KONFIGURASI GLOBAL
# ===========================================================================

# Path ke root project (satu level di atas folder backend/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    # --- Path ---
    "DATASET_DIR"    : PROJECT_ROOT / "Garbage classification",
    "MODEL_SAVE_DIR" : PROJECT_ROOT / "trained_model",
    "RESULTS_DIR"    : PROJECT_ROOT / "results",
    "MODEL_FILENAME" : "garbage_classifier.keras",

    # --- Kelas ---
    "CLASS_NAMES"    : ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
    "NUM_CLASSES"    : 6,

    # --- Preprocessing ---
    "IMG_SIZE"       : (224, 224),       # Input size MobileNetV2
    "GAUSSIAN_KSIZE" : (5, 5),           # Kernel Gaussian Blur
    "GAUSSIAN_SIGMA" : 0,                # Sigma = 0 → dihitung otomatis OpenCV

    # --- Split Ratio ---
    "TEST_SIZE"      : 0.15,             # 15% untuk test
    "VAL_SIZE"       : 0.15,             # 15% dari sisa untuk validasi
    "RANDOM_STATE"   : 42,

    # --- Training ---
    "BATCH_SIZE"     : 32,
    "EPOCHS"         : 50,
    "LEARNING_RATE"  : 1e-4,
    "FINE_TUNE_LR"   : 1e-5,            # LR untuk fine-tuning layer atas
    "FINE_TUNE_AT"   : 100,             # Unfreeze dari layer ke-100 ke atas

    # --- Early Stopping ---
    "ES_PATIENCE"    : 10,
    "ES_MONITOR"     : "val_accuracy",

    # --- ReduceLROnPlateau ---
    "LR_PATIENCE"    : 5,
    "LR_FACTOR"      : 0.3,
    "LR_MIN"         : 1e-7,
}


# ===========================================================================
# SETUP LOGGING
# ===========================================================================

def setup_logging() -> logging.Logger:
    """
    Menyiapkan logger yang menulis ke console dan file log.

    Returns:
        logging.Logger: Logger yang sudah dikonfigurasi.
    """
    log_format = "[%(asctime)s] %(levelname)s - %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(CONFIG["RESULTS_DIR"] / "training.log", mode="w")
        ]
    )
    return logging.getLogger(__name__)


# ===========================================================================
# BAGIAN 1: LOAD & PREPROCESSING DATASET
# ===========================================================================

def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Melakukan preprocessing pada satu gambar:
      1. Resize ke 224x224
      2. Gaussian Blur (noise reduction)
      3. Histogram Equalization per channel (CLAHE)
      4. Normalisasi ke [0, 1]

    Args:
        img_bgr (np.ndarray): Gambar dalam format BGR (output OpenCV).

    Returns:
        np.ndarray: Gambar yang sudah diproses, shape (224, 224, 3), dtype float32.
    """
    # Step 1: Resize
    img_resized = cv2.resize(img_bgr, CONFIG["IMG_SIZE"])

    # Step 2: Gaussian Blur - mengurangi noise
    img_blurred = cv2.GaussianBlur(
        img_resized,
        CONFIG["GAUSSIAN_KSIZE"],
        CONFIG["GAUSSIAN_SIGMA"]
    )

    # Step 3: Histogram Equalization menggunakan CLAHE (Contrast Limited AHE)
    # Lebih baik daripada equalizeHist karena bekerja secara lokal
    # dan tidak over-amplify noise
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # Konversi ke LAB untuk menerapkan CLAHE hanya pada channel Lightness
    img_lab = cv2.cvtColor(img_blurred, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    l_equalized = clahe.apply(l_channel)
    img_lab_eq = cv2.merge([l_equalized, a_channel, b_channel])
    img_equalized = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2BGR)

    # Step 4: Konversi BGR → RGB (TensorFlow menggunakan RGB)
    img_rgb = cv2.cvtColor(img_equalized, cv2.COLOR_BGR2RGB)

    # Step 5: Normalisasi ke [0, 1]
    img_normalized = img_rgb.astype(np.float32) / 255.0

    return img_normalized


def load_dataset(logger: logging.Logger) -> tuple[np.ndarray, np.ndarray]:
    """
    Memuat seluruh dataset dari folder berdasarkan nama kelas,
    lalu menerapkan preprocessing pada setiap gambar.

    Args:
        logger: Logger instance untuk mencatat progres.

    Returns:
        Tuple (X, y):
            X: np.ndarray shape (N, 224, 224, 3), dtype float32
            y: np.ndarray shape (N,), dtype int32 (label index)
    """
    dataset_dir = CONFIG["DATASET_DIR"]
    class_names = CONFIG["CLASS_NAMES"]

    logger.info("=" * 60)
    logger.info("MEMUAT DATASET")
    logger.info("=" * 60)
    logger.info(f"Dataset path : {dataset_dir}")
    logger.info(f"Kelas        : {class_names}")

    X, y = [], []
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    for class_idx, class_name in enumerate(class_names):
        class_dir = dataset_dir / class_name

        if not class_dir.exists():
            logger.warning(f"  [SKIP] Folder tidak ditemukan: {class_dir}")
            continue

        img_files = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in supported_ext
        ]

        logger.info(f"  [{class_idx}] {class_name:<12} → {len(img_files)} gambar")

        for img_path in img_files:
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"       Gagal membaca: {img_path.name}")
                continue

            img_processed = preprocess_image(img)
            X.append(img_processed)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    logger.info(f"\nTotal gambar dimuat : {len(X)}")
    logger.info(f"Shape X             : {X.shape}")
    logger.info(f"Shape y             : {y.shape}")
    logger.info(f"Distribusi kelas    : {dict(zip(class_names, np.bincount(y)))}")

    return X, y


# ===========================================================================
# BAGIAN 2: SPLIT DATASET
# ===========================================================================

def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    logger: logging.Logger
) -> tuple:
    """
    Membagi dataset menjadi tiga bagian: Train, Validation, Test.
    Stratified split digunakan agar distribusi kelas seimbang di setiap split.

    Rasio default:
        - Train      : 70%
        - Validation : 15%
        - Test       : 15%

    Args:
        X: Array gambar.
        y: Array label.
        logger: Logger instance.

    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    logger.info("\n" + "=" * 60)
    logger.info("MEMBAGI DATASET")
    logger.info("=" * 60)

    # Tahap 1: Pisahkan test set dulu
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=CONFIG["TEST_SIZE"],
        stratify=y,
        random_state=CONFIG["RANDOM_STATE"]
    )

    # Tahap 2: Dari sisa, pisahkan validation set
    # val_size_adjusted = proporsi validasi dari data sisa (bukan total)
    val_size_adjusted = CONFIG["VAL_SIZE"] / (1 - CONFIG["TEST_SIZE"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=CONFIG["RANDOM_STATE"]
    )

    logger.info(f"  Train set      : {len(X_train)} gambar ({len(X_train)/len(X)*100:.1f}%)")
    logger.info(f"  Validation set : {len(X_val)} gambar ({len(X_val)/len(X)*100:.1f}%)")
    logger.info(f"  Test set       : {len(X_test)} gambar ({len(X_test)/len(X)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ===========================================================================
# BAGIAN 3: DATA AUGMENTATION
# ===========================================================================

def build_augmentation_layer() -> keras.Sequential:
    """
    Membangun layer augmentasi data yang akan diterapkan saat training.
    Augmentasi membantu model generalisasi lebih baik dan mencegah overfitting.

    Augmentasi yang diterapkan:
        - Random horizontal flip
        - Random rotation (±10%)
        - Random zoom (±10%)
        - Random contrast (±10%)

    Returns:
        keras.Sequential: Sequential model augmentasi.
    """
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="data_augmentation")

    return augmentation


# ===========================================================================
# BAGIAN 4: MEMBANGUN MODEL (MobileNetV2 Transfer Learning)
# ===========================================================================

def build_model(logger: logging.Logger) -> keras.Model:
    """
    Membangun model klasifikasi berbasis MobileNetV2 Transfer Learning.

    Arsitektur:
        Input (224, 224, 3)
            ↓
        Data Augmentation (hanya aktif saat training)
            ↓
        MobileNetV2 (base model, weights=imagenet, frozen)
            ↓
        GlobalAveragePooling2D
            ↓
        Dense(256, relu) + BatchNorm + Dropout(0.5)
            ↓
        Dense(128, relu) + BatchNorm + Dropout(0.3)
            ↓
        Dense(6, softmax)  ← 6 kelas sampah

    Args:
        logger: Logger instance.

    Returns:
        keras.Model: Model yang siap ditraining (base model masih frozen).
    """
    logger.info("\n" + "=" * 60)
    logger.info("MEMBANGUN MODEL")
    logger.info("=" * 60)

    # --- Base Model: MobileNetV2 ---
    base_model = MobileNetV2(
        input_shape=(*CONFIG["IMG_SIZE"], 3),
        include_top=False,       # Hapus fully-connected layer aslinya
        weights="imagenet"       # Gunakan pretrained weights dari ImageNet
    )
    base_model.trainable = False  # Freeze semua layer base model dulu
    logger.info(f"  Base model   : MobileNetV2 (ImageNet)")
    logger.info(f"  Total layer  : {len(base_model.layers)}")
    logger.info(f"  Trainable    : False (semua layer di-freeze)")

    # --- Augmentasi ---
    augmentation = build_augmentation_layer()

    # --- Bangun Model Lengkap ---
    inputs = layers.Input(shape=(*CONFIG["IMG_SIZE"], 3), name="input_image")

    # Augmentasi hanya aktif saat training=True
    x = augmentation(inputs, training=None)  # None → ikuti mode training global

    # Base model: extract features
    x = base_model(x, training=False)  # training=False → BN layer pakai moving stats

    # Classification head
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dense(256, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.5, name="dropout_1")(x)

    x = layers.Dense(128, activation="relu", name="dense_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)

    outputs = layers.Dense(
        CONFIG["NUM_CLASSES"],
        activation="softmax",
        name="output"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="GarbageClassifier_MobileNetV2")

    # Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=CONFIG["LEARNING_RATE"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    logger.info(f"\n  Model berhasil dibangun.")
    logger.info(f"  Total params         : {model.count_params():,}")
    logger.info(f"  Trainable params     : {sum(int(np.prod(v.shape)) for v in model.trainable_variables):,}")

    return model


# ===========================================================================
# BAGIAN 5: CALLBACKS
# ===========================================================================

def build_callbacks(model_path: Path, logger: logging.Logger) -> list:
    """
    Membangun daftar callback untuk proses training:

    1. ModelCheckpoint  → Simpan model terbaik berdasarkan val_accuracy
    2. EarlyStopping    → Hentikan training jika tidak ada peningkatan
    3. ReduceLROnPlateau → Turunkan learning rate jika val_loss stagnan
    4. TensorBoard      → Logging untuk visualisasi TensorBoard (opsional)

    Args:
        model_path (Path): Path lengkap untuk menyimpan model.
        logger: Logger instance.

    Returns:
        list: Daftar callback Keras.
    """
    logger.info("\n" + "=" * 60)
    logger.info("MENYIAPKAN CALLBACKS")
    logger.info("=" * 60)

    callbacks = [
        # 1. Simpan model terbaik
        ModelCheckpoint(
            filepath=str(model_path),
            monitor=CONFIG["ES_MONITOR"],
            save_best_only=True,
            save_weights_only=False,
            mode="max",
            verbose=1
        ),

        # 2. Hentikan training lebih awal jika tidak ada improvement
        EarlyStopping(
            monitor=CONFIG["ES_MONITOR"],
            patience=CONFIG["ES_PATIENCE"],
            restore_best_weights=True,  # Kembalikan ke bobot terbaik
            mode="max",
            verbose=1
        ),

        # 3. Kurangi LR saat training melambat
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=CONFIG["LR_FACTOR"],
            patience=CONFIG["LR_PATIENCE"],
            min_lr=CONFIG["LR_MIN"],
            verbose=1
        ),

        # 4. TensorBoard logging
        TensorBoard(
            log_dir=str(CONFIG["RESULTS_DIR"] / "tensorboard_logs"),
            histogram_freq=1
        )
    ]

    logger.info(f"  ✓ ModelCheckpoint  → {model_path.name}")
    logger.info(f"  ✓ EarlyStopping    → patience={CONFIG['ES_PATIENCE']}")
    logger.info(f"  ✓ ReduceLROnPlateau → patience={CONFIG['LR_PATIENCE']}")
    logger.info(f"  ✓ TensorBoard")

    return callbacks


# ===========================================================================
# BAGIAN 6: FINE-TUNING (Unfreeze sebagian layer base model)
# ===========================================================================

def apply_fine_tuning(model: keras.Model, logger: logging.Logger) -> keras.Model:
    """
    Melakukan fine-tuning dengan meng-unfreeze layer atas MobileNetV2
    dan melatih ulang dengan learning rate yang lebih kecil.

    Strategi:
        - Unfreeze layer dari indeks FINE_TUNE_AT ke atas
        - Compile ulang dengan learning rate yang lebih kecil (FINE_TUNE_LR)

    Args:
        model: Model yang sudah melewati fase pelatihan awal.
        logger: Logger instance.

    Returns:
        keras.Model: Model yang siap untuk fine-tuning.
    """
    logger.info("\n" + "=" * 60)
    logger.info("MENERAPKAN FINE-TUNING")
    logger.info("=" * 60)

    # Temukan base_model (MobileNetV2) di dalam model
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) and "mobilenet" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        logger.warning("  Base model tidak ditemukan, fine-tuning dilewati.")
        return model

    # Unfreeze layer dari FINE_TUNE_AT ke atas
    base_model.trainable = True
    fine_tune_from = CONFIG["FINE_TUNE_AT"]

    for i, layer in enumerate(base_model.layers):
        layer.trainable = (i >= fine_tune_from)

    total_layers = len(base_model.layers)
    trainable_count = sum(1 for l in base_model.layers if l.trainable)

    logger.info(f"  Total layer base model : {total_layers}")
    logger.info(f"  Layer yang di-unfreeze : {trainable_count} (dari layer {fine_tune_from})")

    # Compile ulang dengan LR yang lebih kecil
    model.compile(
        optimizer=optimizers.Adam(learning_rate=CONFIG["FINE_TUNE_LR"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    logger.info(f"  LR fine-tuning         : {CONFIG['FINE_TUNE_LR']}")

    return model


# ===========================================================================
# BAGIAN 7: EVALUASI MODEL
# ===========================================================================

def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    logger: logging.Logger
) -> dict:
    """
    Mengevaluasi model pada test set dan menghitung:
        - Accuracy
        - Precision (weighted)
        - Recall (weighted)
        - F1-Score (weighted)
        - Classification Report per kelas
        - Confusion Matrix

    Args:
        model: Model yang sudah ditraining.
        X_test: Array gambar test set.
        y_test: Array label test set.
        logger: Logger instance.

    Returns:
        dict: Berisi semua metrik evaluasi.
    """
    logger.info("\n" + "=" * 60)
    logger.info("EVALUASI MODEL")
    logger.info("=" * 60)

    # Prediksi probabilitas dan ambil kelas dengan nilai tertinggi
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    # Hitung metrik
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm        = confusion_matrix(y_test, y_pred)
    report    = classification_report(
        y_test, y_pred,
        target_names=CONFIG["CLASS_NAMES"],
        zero_division=0
    )

    logger.info(f"\n  Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"  Precision : {precision:.4f}")
    logger.info(f"  Recall    : {recall:.4f}")
    logger.info(f"  F1-Score  : {f1:.4f}")
    logger.info(f"\n  Classification Report:\n{report}")

    return {
        "accuracy"  : accuracy,
        "precision" : precision,
        "recall"    : recall,
        "f1"        : f1,
        "y_pred"    : y_pred,
        "y_test"    : y_test,
        "cm"        : cm,
        "report"    : report
    }


# ===========================================================================
# BAGIAN 8: VISUALISASI & SIMPAN HASIL
# ===========================================================================

def plot_confusion_matrix(cm: np.ndarray, save_path: Path, logger: logging.Logger):
    """
    Membuat dan menyimpan plot confusion matrix menggunakan seaborn heatmap.

    Args:
        cm: Confusion matrix (output dari sklearn.metrics.confusion_matrix).
        save_path: Path untuk menyimpan file gambar.
        logger: Logger instance.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalisasi CM untuk menampilkan persentase
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Buat annotation: count + persentase
    annot = np.array([
        [f"{count}\n({pct:.1%})" for count, pct in zip(row_count, row_pct)]
        for row_count, row_pct in zip(cm, cm_normalized)
    ])

    sns.heatmap(
        cm_normalized,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=CONFIG["CLASS_NAMES"],
        yticklabels=CONFIG["CLASS_NAMES"],
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
        vmin=0, vmax=1
    )

    ax.set_title(
        "Confusion Matrix - Garbage Classification\n(MobileNetV2 Transfer Learning)",
        fontsize=14, fontweight="bold", pad=15
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"  Confusion matrix disimpan → {save_path.name}")


def plot_training_curves(history: tf.keras.callbacks.History, save_path: Path, logger: logging.Logger):
    """
    Membuat dan menyimpan plot grafik training:
        - Training Accuracy vs Validation Accuracy
        - Training Loss vs Validation Loss

    Args:
        history: History object dari model.fit().
        save_path: Path untuk menyimpan file gambar.
        logger: Logger instance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Training Curves - Garbage Classification (MobileNetV2)",
        fontsize=14, fontweight="bold", y=1.02
    )

    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    # --- Plot Accuracy ---
    ax = axes[0]
    ax.plot(epochs_range, history.history["accuracy"],
            label="Train Accuracy", color="#2196F3", linewidth=2)
    ax.plot(epochs_range, history.history["val_accuracy"],
            label="Val Accuracy", color="#FF9800", linewidth=2, linestyle="--")
    ax.set_title("Model Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    # --- Plot Loss ---
    ax = axes[1]
    ax.plot(epochs_range, history.history["loss"],
            label="Train Loss", color="#F44336", linewidth=2)
    ax.plot(epochs_range, history.history["val_loss"],
            label="Val Loss", color="#9C27B0", linewidth=2, linestyle="--")
    ax.set_title("Model Loss", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"  Training curves disimpan → {save_path.name}")


def save_classification_report(metrics: dict, save_path: Path, logger: logging.Logger):
    """
    Menyimpan laporan evaluasi lengkap ke file teks.

    Args:
        metrics: Dictionary berisi semua metrik evaluasi.
        save_path: Path untuk menyimpan file teks.
        logger: Logger instance.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_content = f"""
================================================================================
LAPORAN EVALUASI MODEL - GARBAGE CLASSIFICATION
================================================================================
Tanggal Training  : {timestamp}
Model             : MobileNetV2 Transfer Learning
Dataset           : Garbage Classification (6 kelas)
Kelas             : {', '.join(CONFIG['CLASS_NAMES'])}
================================================================================

METRIK KESELURUHAN:
-------------------
  Accuracy  : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
  Precision : {metrics['precision']:.4f}
  Recall    : {metrics['recall']:.4f}
  F1-Score  : {metrics['f1']:.4f}

CLASSIFICATION REPORT PER KELAS:
---------------------------------
{metrics['report']}
================================================================================
"""
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    logger.info(f"  Classification report disimpan → {save_path.name}")


# ===========================================================================
# BAGIAN 9: SETUP DIREKTORI
# ===========================================================================

def setup_directories(logger: logging.Logger):
    """
    Membuat direktori yang diperlukan jika belum ada.

    Args:
        logger: Logger instance.
    """
    dirs_to_create = [
        CONFIG["MODEL_SAVE_DIR"],
        CONFIG["RESULTS_DIR"],
        CONFIG["RESULTS_DIR"] / "tensorboard_logs"
    ]

    for dir_path in dirs_to_create:
        dir_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"  ✓ trained_model/ : {CONFIG['MODEL_SAVE_DIR']}")
    logger.info(f"  ✓ results/       : {CONFIG['RESULTS_DIR']}")


# ===========================================================================
# BAGIAN 10: MAIN PIPELINE
# ===========================================================================

def main():
    """
    Fungsi utama yang menjalankan seluruh pipeline:
        1. Setup direktori dan logging
        2. Load & preprocessing dataset
        3. Split dataset (train/val/test)
        4. Bangun model MobileNetV2
        5. Phase 1: Training (base model frozen)
        6. Phase 2: Fine-tuning (unfreeze layer atas)
        7. Evaluasi pada test set
        8. Simpan grafik dan laporan
    """

    # --- Inisialisasi awal (buat folder results/ dulu agar logging bisa nulis) ---
    CONFIG["RESULTS_DIR"].mkdir(parents=True, exist_ok=True)
    CONFIG["MODEL_SAVE_DIR"].mkdir(parents=True, exist_ok=True)

    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║   GARBAGE CLASSIFICATION - MobileNetV2 Transfer Learning  ║")
    logger.info("║   Pengolahan Citra Digital - Telkom University             ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info(f"\nTensorFlow version : {tf.__version__}")
    logger.info(f"GPU tersedia       : {tf.config.list_physical_devices('GPU')}")

    # Buat direktori
    setup_directories(logger)

    # --- 1. Load Dataset ---
    X, y = load_dataset(logger)

    if len(X) == 0:
        logger.error("Dataset kosong! Periksa path dataset.")
        sys.exit(1)

    # --- 2. Split Dataset ---
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, logger)

    # --- 3. Bangun Model ---
    model = build_model(logger)
    model.summary(print_fn=logger.info)

    # --- 4. Siapkan Callbacks & Path Model ---
    model_path = CONFIG["MODEL_SAVE_DIR"] / CONFIG["MODEL_FILENAME"]
    callbacks = build_callbacks(model_path, logger)

    # === PHASE 1: Feature Extraction (Base model frozen) ===
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1: FEATURE EXTRACTION (Base model frozen)")
    logger.info("=" * 60)
    logger.info(f"  Epochs max  : {CONFIG['EPOCHS']}")
    logger.info(f"  Batch size  : {CONFIG['BATCH_SIZE']}")
    logger.info(f"  LR          : {CONFIG['LEARNING_RATE']}")

    history_phase1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["EPOCHS"],
        batch_size=CONFIG["BATCH_SIZE"],
        callbacks=callbacks,
        verbose=1
    )

    # === PHASE 2: Fine-tuning ===
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: FINE-TUNING (Unfreeze layer atas)")
    logger.info("=" * 60)

    model = apply_fine_tuning(model, logger)

    # Callbacks baru dengan monitor yang sama
    callbacks_ft = build_callbacks(model_path, logger)

    history_phase2 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["EPOCHS"] // 2,   # Fine-tuning lebih sedikit epoch
        batch_size=CONFIG["BATCH_SIZE"],
        callbacks=callbacks_ft,
        verbose=1
    )

    # Gabungkan history kedua phase untuk plotting
    combined_history = {}
    for key in history_phase1.history:
        combined_history[key] = (
            history_phase1.history[key] + history_phase2.history.get(key, [])
        )

    class CombinedHistory:
        def __init__(self, h): self.history = h
    history_combined = CombinedHistory(combined_history)

    # === EVALUASI ===
    # Load model terbaik yang disimpan oleh ModelCheckpoint
    logger.info(f"\n  Memuat model terbaik dari: {model_path}")
    best_model = keras.models.load_model(str(model_path))

    metrics = evaluate_model(best_model, X_test, y_test, logger)

    # === SIMPAN HASIL ===
    logger.info("\n" + "=" * 60)
    logger.info("MENYIMPAN HASIL EVALUASI")
    logger.info("=" * 60)

    plot_confusion_matrix(
        metrics["cm"],
        save_path=CONFIG["RESULTS_DIR"] / "confusion_matrix.png",
        logger=logger
    )

    plot_training_curves(
        history_combined,
        save_path=CONFIG["RESULTS_DIR"] / "training_curves.png",
        logger=logger
    )

    save_classification_report(
        metrics,
        save_path=CONFIG["RESULTS_DIR"] / "classification_report.txt",
        logger=logger
    )

    # === RINGKASAN AKHIR ===
    logger.info("\n" + "╔══════════════════════════════════════════════════════════╗")
    logger.info("║                  TRAINING SELESAI!                          ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info(f"\n  Model tersimpan  → {model_path}")
    logger.info(f"  Accuracy         → {metrics['accuracy']*100:.2f}%")
    logger.info(f"  F1-Score         → {metrics['f1']:.4f}")
    logger.info(f"\n  File hasil tersimpan di: {CONFIG['RESULTS_DIR']}")
    logger.info(f"    ├── confusion_matrix.png")
    logger.info(f"    ├── training_curves.png")
    logger.info(f"    ├── classification_report.txt")
    logger.info(f"    └── training.log")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    # Set seed untuk reproducibility
    tf.random.set_seed(CONFIG["RANDOM_STATE"])
    np.random.seed(CONFIG["RANDOM_STATE"])

    main()
