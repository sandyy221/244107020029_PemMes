import os
import numpy as np
import cv2
import pickle
import tensorflow as tf
from flask import Flask, request, render_template_string
from skimage.feature import hog

app = Flask(__name__)

# Load Model & Scaler (path relatif terhadap lokasi app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'day_night_model.h5')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print("System Loaded Successfully")
except Exception as e:
    print(f"Error loading system: {e}")
    model = None
    scaler = None

def preprocess_image(image_bytes):
    # Decode gambar
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File gambar tidak valid atau gagal di-decode.")

    # Preprocessing (Harus sama persis dengan Training)
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        feature_vector=True
    )

    return scaler.transform(hog_feat.reshape(1, -1))

@app.route('/', methods=['GET'])
def home():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <title>Day vs Night Classifier</title>
    </head>
    <body style="font-family: Arial, sans-serif; text-align: center; padding: 50px;">
        <h1>Day vs Night Classifier</h1>
        <p>Upload gambar untuk memprediksi apakah suasana <b>Siang (Day)</b> atau <b>Malam (Night)</b>.</p>
        <form action="/predict" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept="image/*" required><br><br>
            <button type="submit" style="padding: 10px 24px; cursor: pointer;">Prediksi</button>
        </form>
    </body>
    </html>
    ''')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None or scaler is None:
            return "Error: Model atau scaler belum berhasil dimuat.", 500
        file = request.files['file']
        data = preprocess_image(file.read())
        prediction = float(model.predict(data, verbose=0)[0][0])

        label = "Day (Siang)" if prediction > 0.5 else "Night (Malam)"
        confidence = prediction if prediction > 0.5 else (1.0 - prediction)
        return (
            f"<div style='font-family: Arial, sans-serif; text-align:center; padding:50px;'>"
            f"<h2>Hasil: {label}</h2>"
            f"<p>Probabilitas Day: {prediction:.4f} | Confidence: {confidence*100:.2f}%</p>"
            f"<a href='/'>Kembali</a></div>"
        )
    except Exception as e:
        return f"Error: {e}", 400

if __name__ == '__main__':
    # Port 7860 wajib untuk Hugging Face Spaces
    app.run(host='0.0.0.0', port=7860)
