import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# 1. Konfigurasi Folder Penyimpanan Gambar Upload
UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Pastikan folder static/uploads sudah terbuat agar tidak error saat save gambar
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# 2. Muat Model CNN yang Sudah Dilatih (best_cnn_model.h5)
MODEL_PATH = 'best_cnn_model.h5'
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print(f"[SUKSES] Model '{MODEL_PATH}' berhasil dimuat ke Flask.")
else:
    model = None
    print(f"[PERINGATAN] File '{MODEL_PATH}' tidak ditemukan! Silakan train model terlebih dahulu.")

# Pola Label Kelas sesuai urutan alfabet folder (mobil = indeks 0, motor = indeks 1)
CLASS_LABELS = ['MOBIL (CAR)', 'SEPEDA MOTOR (MOTORCYCLE)']

# 3. Fungsi Preprocessing Citra ala CNN
def predict_image_class(img_path):
    # Ukuran target disesuaikan dengan 150x150 sesuai train_model.py
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalisasi skala piksel
    
    # Proses Prediksi
    predictions = model.predict(img_array)
    predicted_class_idx = np.argmax(predictions[0])
    confidence_score = predictions[0][predicted_class_idx] * 100
    
    return CLASS_LABELS[predicted_class_idx], f"{confidence_score:.2f}%"

# 4. Route Utama Web
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Cek apakah ada file yang dikirim
        if 'file' not in request.files:
            return render_template('index.html', prediction=None, confidence=None, img_path=None)
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('index.html', prediction=None, confidence=None, img_path=None)
        
        if file:
            # Simpan file gambar ke static/uploads/
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Jika model belum ada, beri proteksi info error
            if model is None:
                return render_template('index.html', 
                                       prediction="Model h5 Belum Ada!", 
                                       confidence="0.00%", 
                                       img_path=f"/{UPLOAD_FOLDER}/{filename}")
            
            # Eksekusi fungsi prediksi AI
            label_prediksi, skor_akurasi = predict_image_class(filepath)
            
            # Kirim hasil akhir ke UI baru (ditambahkan '/' di depan jalur agar absolut)
            return render_template('index.html', 
                                   prediction=label_prediksi, 
                                   confidence=skor_akurasi, 
                                   img_path=f"/{UPLOAD_FOLDER}/{filename}")

    # JALUR GET: Saat halaman web pertama kali dimuat di browser
    # Wajib mengirimkan None agar sistem template Jinja2 tidak menghasilkan 'UndefinedError'
    return render_template('index.html', prediction=None, confidence=None, img_path=None)

if __name__ == '__main__':
    # Jalankan server Flask lokal dengan debug mode aktif
    app.run(debug=True, port=5000)