import os
import cv2
import mediapipe as mp
import pandas as pd

# Inisialisasi MediaPipe Hands untuk mendeteksi landmark tangan
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_landmarks():
    data_list = []

    # Lokasi dataset gambar Alphabet
    full_path = 'data/raw/alphabet/dataset_huruf/'
    
    if not os.path.exists(full_path):
        print(f"Error: Folder {full_path} tidak ditemukan!")
        return

    # Membaca setiap folder kelas (A-Z)
    for label in sorted(os.listdir(full_path)):
        label_path = os.path.join(full_path, label)

        if not os.path.isdir(label_path):
            continue
        
        # Membatasi jumlah gambar yang diproses per kelas
        images = os.listdir(label_path)[:400]

        print(f"Memproses Kelas: {label} ({len(images)} gambar)")
        
        for img_name in images:
            img = cv2.imread(os.path.join(label_path, img_name))

            if img is None:
                continue
            
            # Konversi BGR ke RGB karena MediaPipe menggunakan format RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Proses deteksi tangan
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:

                # Mengambil landmark dari tangan yang terdeteksi
                for hand_landmarks in results.multi_hand_landmarks:
                    res = []

                    # Mengambil 21 titik landmark (x dan y)
                    # sehingga menghasilkan 42 fitur untuk setiap gambar
                    for lm in hand_landmarks.landmark:
                        res.append(lm.x)
                        res.append(lm.y)

                    # Menambahkan label kelas ke akhir data fitur
                    res.append(label)
                    data_list.append(res)
    
    if data_list:

        # Mengubah seluruh data menjadi DataFrame
        df = pd.DataFrame(data_list)

        # Menyimpan hasil ekstraksi fitur ke file CSV
        df.to_csv('data/processed/alphabet_data.csv', index=False)

        print(f"\nBerhasil! Total data: {len(df)} baris.")
    else:
        print("\nERROR: Tidak ada tangan yang terdeteksi dari gambar!")

# Menjalankan proses ekstraksi saat file dieksekusi langsung
if __name__ == "__main__":
    extract_landmarks()