import detector
import os
import cv2

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    Response
)

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Mode awal deteksi
current_mode = "ALPHABET"

# =====================================
# AKSES KAMERA
# =====================================

# Mengaktifkan webcam untuk proses deteksi real-time
camera = cv2.VideoCapture(0)

# =====================================
# MEMUAT GAMBAR PANDUAN HURUF
# =====================================

alphabet_images = []

alphabet_path = os.path.join(
    "static",
    "guides",
    "alphabet"
)

if os.path.exists(alphabet_path):

    for file in sorted(os.listdir(alphabet_path)):
        if file.lower().endswith(".jpg"):
            alphabet_images.append(file)

# =====================================
# MEMUAT GAMBAR PANDUAN ANGKA
# =====================================

number_images = []

number_path = os.path.join(
    "static",
    "guides",
    "numbers"
)

if os.path.exists(number_path):

    for file in sorted(os.listdir(number_path)):
        if file.lower().endswith(".jpg"):
            number_images.append(file)

# =====================================
# MEMUAT GAMBAR PANDUAN KATA
# =====================================

word_images = []

word_path = os.path.join(
    "static",
    "guides",
    "words"
)

if os.path.exists(word_path):

    for file in sorted(os.listdir(word_path)):
        if file.lower().endswith(".png"):
            word_images.append(file)

# =====================================
# VIDEO STREAM DARI KAMERA
# =====================================

def generate_frames():

    global current_mode

    while True:

        success, frame = camera.read()

        if not success:
            break

        # Mengirim frame ke modul deteksi
        frame, prediction = detector.process_frame(
            frame,
            current_mode
        )

        ret, buffer = cv2.imencode(
            '.jpg',
            frame
        )

        frame = buffer.tobytes()

        # Mengirim video secara real-time ke browser
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )

# =====================================
# ROUTE HALAMAN WEBSITE
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/learn")
def learn():

    # Menampilkan halaman pembelajaran bahasa isyarat
    return render_template(
        "learn.html",
        alphabet_images=alphabet_images,
        number_images=number_images,
        word_images=word_images
    )


@app.route("/detect")
def detect():

    global current_mode

    # Mengatur mode awal ke huruf
    current_mode = "ALPHABET"

    # Menghapus hasil prediksi sebelumnya
    detector.prediction_text = ""

    # Mengosongkan sequence LSTM
    detector.sequence = []

    return render_template(
        "detect.html"
    )


@app.route("/about")
def about():

    return render_template("about.html")


@app.route("/video_feed")
def video_feed():

    # Mengirim stream video ke halaman deteksi
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/set_mode", methods=["POST"])
def set_mode():

    global current_mode

    data = request.get_json()

    # Mengubah mode deteksi
    current_mode = data.get(
        "mode",
        "ALPHABET"
    )

    print(
        f"Mode berubah menjadi: {current_mode}"
    )

    return jsonify({
        "success": True,
        "mode": current_mode
    })


@app.route("/get_prediction")
def get_prediction():

    # Mengirim hasil prediksi terbaru ke frontend
    return jsonify({
        "prediction":
        detector.prediction_text
    })


if __name__ == "__main__":

    # Menjalankan server Flask
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )