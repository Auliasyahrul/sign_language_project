import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Memuat dataset sekuens hasil ekstraksi landmark video
X = np.load('data/processed/words_X.npy')
y = np.load('data/processed/words_y.npy')

# Daftar kata yang akan dikenali model
actions = np.array([
    "Asal", "Dan", "Teman", "Hobi",
    "Sekian", "Ibu", "Halo", "Keluarga"
])

# Mengubah label ke format one-hot encoding
y = to_categorical(y).astype(int)

# Membagi data menjadi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.15,
    random_state=42
)

# Membangun model LSTM untuk mengenali urutan gerakan tangan
model = Sequential()

# Layer LSTM pertama untuk mempelajari pola temporal dari sekuens frame
model.add(LSTM(
    64,
    return_sequences=True,
    activation='relu',
    input_shape=(30, 63)
))
model.add(BatchNormalization())
model.add(Dropout(0.2))

# Layer LSTM kedua untuk mengekstraksi pola yang lebih kompleks
model.add(LSTM(
    128,
    return_sequences=False,
    activation='relu'
))
model.add(BatchNormalization())
model.add(Dropout(0.2))

# Fully Connected Layer untuk proses klasifikasi
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Output layer sesuai jumlah kelas kata
model.add(Dense(actions.shape[0], activation='softmax'))

# Konfigurasi training model
model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

# Menghentikan training otomatis jika model tidak membaik
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True
)

# Menurunkan learning rate secara otomatis saat proses belajar stagnan
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.0001
)

# Proses pelatihan model
print(f"Memulai training dengan {X_train.shape[0]} data training...")

model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, reduce_lr]
)

# Menyimpan model dan label kata
if not os.path.exists('models'):
    os.makedirs('models')

model.save('models/words_model.h5')
np.save('models/words_labels.npy', actions)

print("\n--- SELESAI ---")
print("Model baru (8 Kata) berhasil disimpan di folder models/.")