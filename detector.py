import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# ==========================
# INISIALISASI MEDIAPIPE
# ==========================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Konfigurasi deteksi satu tangan secara real-time
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# ==========================
# MEMUAT MODEL YANG SUDAH DILATIH
# ==========================

model_alphabet = tf.keras.models.load_model(
    "models/alphabet_model.h5"
)

labels_alphabet = np.load(
    "models/alphabet_labels.npy",
    allow_pickle=True
)

model_numbers = tf.keras.models.load_model(
    "models/numbers_model.h5"
)

labels_numbers = np.load(
    "models/numbers_labels.npy",
    allow_pickle=True
)

model_words = tf.keras.models.load_model(
    "models/words_model.h5"
)

labels_words = np.load(
    "models/words_labels.npy",
    allow_pickle=True
)

print("All models loaded successfully")

# ==========================
# VARIABEL GLOBAL
# ==========================

prediction_text = ""

# Menyimpan kumpulan frame untuk prediksi kata menggunakan LSTM
sequence = []

# ==========================
# PROSES PREDIKSI SETIAP FRAME
# ==========================

def process_frame(frame, current_mode):

    global prediction_text
    global sequence

    # Membalik tampilan kamera agar seperti cermin
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Deteksi landmark tangan
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Menggambar titik dan koneksi landmark pada tangan
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Mode prediksi kata (LSTM)
            if current_mode == "WORDS":

                # Mengambil 21 landmark (x,y,z) = 63 fitur
                res_coords = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in hand_landmarks.landmark
                ]).flatten()

                sequence.append(res_coords)

                # Menyimpan maksimal 30 frame terakhir
                sequence = sequence[-30:]

                # Prediksi dilakukan jika sudah terkumpul 30 frame
                if len(sequence) == 30:

                    pred = model_words.predict(
                        np.expand_dims(sequence, axis=0),
                        verbose=0
                    )[0]

                    # Menampilkan hasil jika tingkat keyakinan > 80%
                    if pred[np.argmax(pred)] > 0.8:

                        prediction_text = str(
                            labels_words[np.argmax(pred)]
                        )

            else:

                data_points = []

                # Mengambil koordinat x dan y landmark tangan
                for lm in hand_landmarks.landmark:

                    data_points.extend([
                        lm.x,
                        lm.y
                    ])

                prediction_input = np.array(
                    [data_points]
                )

                # Prediksi huruf menggunakan model DNN
                if current_mode == "ALPHABET":

                    pred = model_alphabet.predict(
                        prediction_input,
                        verbose=0
                    )

                    prediction_text = str(
                        labels_alphabet[
                            np.argmax(pred)
                        ]
                    )

                # Prediksi angka menggunakan model DNN
                elif current_mode == "NUMBERS":

                    pred = model_numbers.predict(
                        prediction_input,
                        verbose=0
                    )

                    prediction_text = str(
                        labels_numbers[
                            np.argmax(pred)
                        ]
                    )

    else:

        # Menghapus sekuens jika tangan tidak terdeteksi
        sequence = []

    return frame, prediction_text