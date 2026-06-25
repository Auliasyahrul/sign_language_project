import cv2
import numpy as np
import os
import mediapipe as mp

# Konfigurasi lokasi dataset dan parameter sekuens
DATA_PATH = 'data/raw/words/dataset_kata/'
SAVE_PATH = 'data/processed/'
words = ["Asal", "Dan", "Teman", "Hobi", "Sekian", "Ibu", "Halo", "Keluarga"]

# Jumlah frame yang digunakan untuk setiap video
sequence_length = 30

# Inisialisasi MediaPipe Hands untuk mendeteksi landmark tangan pada video
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5
)

sequences, labels = [], []

# Membaca video dari setiap kelas kata
for idx, word in enumerate(words):
    word_path = os.path.join(DATA_PATH, word)

    videos = [f for f in os.listdir(word_path)
            if f.endswith(('.mp4', '.avi', '.mov'))]

    print(f"Memproses kata: {word} ({len(videos)} video)")
    
    for video_name in videos:
        cap = cv2.VideoCapture(os.path.join(word_path, video_name))

        # Menyimpan seluruh frame landmark dari satu video
        window_frames = []
        
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            
            if results.multi_hand_landmarks:

                # Mengambil 21 landmark tangan (x, y, z)
                # menghasilkan 63 fitur untuk setiap frame
                res = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in results.multi_hand_landmarks[0].landmark
                ]).flatten()

                window_frames.append(res)
        
        cap.release()
        
        # Menggunakan tepat 30 frame pertama dari setiap video
        # agar ukuran input LSTM konsisten
        if len(window_frames) >= sequence_length:
            sequences.append(window_frames[:sequence_length])

            # Menyimpan label numerik sesuai indeks kata
            labels.append(idx)

# Membuat folder penyimpanan jika belum tersedia
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

# Menyimpan data fitur dan label dalam format NumPy
np.save(os.path.join(SAVE_PATH, 'words_X.npy'), np.array(sequences))
np.save(os.path.join(SAVE_PATH, 'words_y.npy'), np.array(labels))

print(f"Selesai! Total sekuens: {len(sequences)}")