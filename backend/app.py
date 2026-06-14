import os
import io
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import tensorflow as tf
from pathlib import Path

# Inisialisasi Flask
app = Flask(__name__)
CORS(app)  # Aktifkan CORS untuk semua domain agar bisa diakses oleh Next.js

# Konfigurasi Path
# Asumsi: backend/app.py dijalankan, root project ada di parent directory backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "trained_model" / "garbage_classifier.keras"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Load model secara global saat server startup
model = None
try:
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(str(MODEL_PATH))
        print(f"[INFO] Model berhasil dimuat dari {MODEL_PATH}")
    else:
        print(f"[WARNING] Model tidak ditemukan di {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Gagal memuat model: {e}")

def allowed_file(filename):
    """
    Validasi ekstensi file yang diperbolehkan.
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Melakukan preprocessing pada satu gambar sesuai dengan proses training:
      1. Resize ke 224x224
      2. Gaussian Blur (noise reduction)
      3. Histogram Equalization per channel (CLAHE)
      4. Normalisasi ke [0, 1]
    """
    # Step 1: Resize
    img_resized = cv2.resize(img_bgr, (224, 224))

    # Step 2: Gaussian Blur - mengurangi noise
    img_blurred = cv2.GaussianBlur(img_resized, (5, 5), 0)

    # Step 3: Histogram Equalization menggunakan CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    img_lab = cv2.cvtColor(img_blurred, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    l_equalized = clahe.apply(l_channel)
    img_lab_eq = cv2.merge([l_equalized, a_channel, b_channel])
    img_equalized = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2BGR)

    # Step 4: Konversi BGR → RGB
    img_rgb = cv2.cvtColor(img_equalized, cv2.COLOR_BGR2RGB)

    # Step 5: Normalisasi ke [0, 1]
    img_normalized = img_rgb.astype(np.float32) / 255.0

    return img_normalized

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint untuk menerima gambar dan mengembalikan hasil prediksi.
    """
    if model is None:
        return jsonify({"success": False, "error": "Model belum dimuat di server."}), 500

    # 1. Cek apakah ada file dalam request
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "Tidak ada file yang diunggah (key 'file' tidak ditemukan)."}), 400
    
    file = request.files['file']

    # 2. Cek nama file kosong
    if file.filename == '':
        return jsonify({"success": False, "error": "Nama file kosong. Wajib upload file gambar."}), 400

    # 3. Validasi ekstensi
    if not file or not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Format file tidak didukung. Gunakan ekstensi JPG, JPEG, atau PNG."}), 400

    try:
        # Baca file ke memory dan convert ke format opencv image (BGR)
        in_memory_file = file.read()
        nparr = np.frombuffer(in_memory_file, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"success": False, "error": "File gambar rusak atau tidak dapat dibaca."}), 400

        # 4. Lakukan Preprocessing
        img_processed = preprocess_image(img_bgr)
        
        # Tambahkan dimensi batch: (1, 224, 224, 3)
        img_batch = np.expand_dims(img_processed, axis=0)

        # 5. Lakukan Prediksi
        predictions = model.predict(img_batch)
        probabilities = predictions[0]
        
        # 6. Ambil kelas dengan probabilitas tertinggi
        highest_prob_index = int(np.argmax(probabilities))
        predicted_class = CLASS_NAMES[highest_prob_index]
        confidence = float(probabilities[highest_prob_index])

        # Ambil semua probabilitas untuk setiap kelas
        all_probabilities = {
            class_name: float(prob)
            for class_name, prob in zip(CLASS_NAMES, probabilities)
        }

        # 7. Return JSON response
        return jsonify({
            "success": True,
            "prediction": predicted_class,
            "confidence": confidence,
            "all_probabilities": all_probabilities
        })

    except Exception as e:
        return jsonify({"success": False, "error": f"Terjadi kesalahan internal saat memproses gambar: {str(e)}"}), 500

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "message": "Garbage Classification API is running. Use POST /predict to classify images."
    })

@app.route('/health', methods=['GET'])
def health_check():
    """
    Endpoint sederhana untuk mengecek status server.
    """
    return jsonify({
        "status": "active",
        "model_loaded": model is not None
    })

if __name__ == '__main__':
    # Jalankan server
    app.run(host='0.0.0.0', port=5000, debug=True)
