import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Membaca dataset hasil ekstraksi landmark
df = pd.read_csv('data/processed/alphabet_data.csv')

# Memisahkan fitur (koordinat landmark) dan label huruf
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Mengubah label huruf (A-Z) menjadi angka
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Mengubah label menjadi format one-hot encoding
y_categorical = to_categorical(y_encoded)

# Membagi data menjadi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical,
    test_size=0.2,
    random_state=42
)

# Membangun arsitektur Neural Network untuk klasifikasi huruf
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),  # Mengurangi risiko overfitting
    Dense(64, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')  # Output sesuai jumlah kelas
])

# Konfigurasi proses pelatihan model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Melatih model menggunakan data training
print("Memulai Training...")
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Menyimpan model dan daftar label untuk digunakan saat prediksi
model.save('models/alphabet_model.h5')
np.save('models/alphabet_labels.npy', label_encoder.classes_)

print("Model berhasil disimpan di folder models/")