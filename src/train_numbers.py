import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Memuat dataset hasil ekstraksi landmark angka
print("Memuat data angka...")
df = pd.read_csv('data/processed/numbers_data.csv')

# Memisahkan fitur koordinat landmark dan label angka
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Mengubah label angka menjadi format numerik
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

classes = label_encoder.classes_
num_classes = len(classes)

print(f"Angka yang terdeteksi ({num_classes} kelas): {classes}")

# Mengubah label ke format one-hot encoding
y_categorical = to_categorical(y_encoded)

# Membagi data menjadi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42
)

# Membangun Neural Network untuk klasifikasi angka
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),  # Mengurangi kemungkinan overfitting
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')  # Output sesuai jumlah kelas angka
])

# Konfigurasi proses pelatihan model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Melatih model menggunakan data training
print("Memulai training model angka...")
model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# Menyimpan model dan label yang telah dilatih
if not os.path.exists('models'):
    os.makedirs('models')

model.save('models/numbers_model.h5')
np.save('models/numbers_labels.npy', classes)

print("\nSukses! Model angka disimpan di models/")