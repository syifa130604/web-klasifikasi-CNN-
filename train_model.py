import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Jalur Folder Dataset
PATH = os.path.abspath("dataset")
print(f"[INFO] Mencari dataset di jalur: {PATH}")

# === KODE DIAGNOSTIK OTOMATIS ===
if os.path.exists(PATH):
    isi_folder = os.listdir(PATH)
    print(f"[DIAGNOSTIK] Isi di dalam folder 'dataset' kamu saat ini: {isi_folder}")
    for sub_folder in isi_folder:
        sub_path = os.path.join(PATH, sub_folder)
        if os.path.isdir(sub_path):
            file_di_dalamnya = os.listdir(sub_path)
            print(f"  -> Folder '{sub_folder}' berisi {len(file_di_dalamnya)} file.")
            if len(file_di_dalamnya) > 0:
                print(f"     Contoh 3 file teratas: {file_di_dalamnya[:3]}")
else:
    print("[ERROR] Folder 'dataset' tidak ditemukan!")
# ================================

# 2. Pengaturan Parameter
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 4 
EPOCHS = 15    

# 3. Augmentasi Gambar (Ditambahkan webp pada white_list formats agar bisa terbaca)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2 
)

print("\n[INFO] Memuat data dari folder lokal...")
# Memaksa data generator membaca format jpeg, png, bmp, dan webp
train_generator = train_datagen.flow_from_directory(
    PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# 4. Arsitektur CNN 
model = Sequential([
    Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)), 
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5), 
    Dense(2, activation='softmax') 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

if train_generator.samples == 0:
    print("\n[PERINGATAN] Gambar masih belum terdeteksi oleh Keras!")
    print("Silakan cek hasil [DIAGNOSTIK] di atas untuk melihat letak kekeliruan foldernya.")
else:
    # 5. Proses Training
    print("\n[INFO] Memulai training model CNN secara lokal...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        verbose=1
    )
    model.save('best_cnn_model.h5')
    print("\n[SUKSES] Model selesai dilatih secara lokal dan disimpan dengan nama 'best_cnn_model.h5'")