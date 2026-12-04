import os
import pickle
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'breast_cancer_model.h5')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

FEATURE_FIELDS = [
    ('radius_mean', 'Radius Mean', '14.13'),
    ('texture_mean', 'Texture Mean', '19.29'),
    ('perimeter_mean', 'Perimeter Mean', '91.97'),
    ('area_mean', 'Area Mean', '654.89'),
    ('smoothness_mean', 'Smoothness Mean', '0.0964'),
    ('compactness_mean', 'Compactness Mean', '0.1043'),
    ('concavity_mean', 'Concavity Mean', '0.0888'),
    ('concave_points_mean', 'Concave Points Mean', '0.0489'),
    ('symmetry_mean', 'Symmetry Mean', '0.1812'),
    ('fractal_dimension_mean', 'Fractal Dimension Mean', '0.0628'),
]

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print("Breast Cancer Model & Scaler Loaded Successfully")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model = None
    scaler = None

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Breast Cancer Classifier (Neural Network)</title>
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6f9; margin: 0; padding: 32px 16px; color: #1f2937; }
        .card { max-width: 720px; margin: 0 auto; background: #fff; border-radius: 12px; padding: 28px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); }
        h1 { margin-top: 0; font-size: 1.6rem; color: #111827; }
        p.desc { color: #4b5563; margin-bottom: 20px; }
        .presets { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }
        .presets button { border: 1px solid #d1d5db; background: #f9fafb; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
        .presets button:hover { background: #e5e7eb; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
        label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 4px; color: #374151; }
        input { width: 100%; box-sizing: border-box; padding: 9px 10px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 0.95rem; }
        .submit-btn { margin-top: 20px; width: 100%; padding: 12px; border: none; border-radius: 8px; background: #2563eb; color: #fff; font-size: 1rem; font-weight: 600; cursor: pointer; }
        .submit-btn:hover { background: #1d4ed8; }
        .result { margin-top: 22px; padding: 16px; border-radius: 8px; }
        .benign { background: #ecfdf5; border: 1px solid #10b981; color: #065f46; }
        .malignant { background: #fef2f2; border: 1px solid #ef4444; color: #991b1b; }
    </style>
</head>
<body>
    <div class="card">
        <h1>Breast Cancer Classifier (Neural Network)</h1>
        <p class="desc">Masukkan 10 nilai fitur rata-rata morfologi inti sel (Wisconsin Breast Cancer) untuk memprediksi kategori tumor <b>Benign (Jinak)</b> atau <b>Malignant (Ganas)</b>.</p>

        <div class="presets">
            <button type="button" onclick="fillPreset('benign')">Isi Contoh Benign (Jinak)</button>
            <button type="button" onclick="fillPreset('malignant')">Isi Contoh Malignant (Ganas)</button>
        </div>

        <form action="/predict" method="post">
            <div class="grid">
                {% for field, label, placeholder in fields %}
                <div>
                    <label for="{{ field }}">{{ label }}</label>
                    <input type="number" step="any" id="{{ field }}" name="{{ field }}"
                           value="{{ values.get(field, '') }}" placeholder="{{ placeholder }}" required>
                </div>
                {% endfor %}
            </div>
            <button class="submit-btn" type="submit">Prediksi Diagnosis</button>
        </form>

        {% if result %}
        <div class="result {{ 'malignant' if result.is_malignant else 'benign' }}">
            <h2 style="margin:0 0 6px 0;">Hasil Prediksi: {{ result.label }}</h2>
            <p style="margin:0;">Probabilitas Malignant: <b>{{ result.probability }}%</b> | Confidence: <b>{{ result.confidence }}%</b></p>
        </div>
        {% endif %}
    </div>

    <script>
        const PRESETS = {
            benign: {
                radius_mean: 11.76, texture_mean: 18.14, perimeter_mean: 75.00, area_mean: 431.1,
                smoothness_mean: 0.09968, compactness_mean: 0.05914, concavity_mean: 0.02685,
                concave_points_mean: 0.03515, symmetry_mean: 0.1619, fractal_dimension_mean: 0.06287
            },
            malignant: {
                radius_mean: 17.99, texture_mean: 10.38, perimeter_mean: 122.8, area_mean: 1001.0,
                smoothness_mean: 0.1184, compactness_mean: 0.2776, concavity_mean: 0.3001,
                concave_points_mean: 0.1471, symmetry_mean: 0.2419, fractal_dimension_mean: 0.07871
            }
        };
        function fillPreset(kind) {
            const data = PRESETS[kind];
            for (const [k, v] of Object.entries(data)) {
                document.getElementById(k).value = v;
            }
        }
    </script>
</body>
</html>
'''

def run_inference(feature_values):
    arr = np.array(feature_values, dtype=np.float32).reshape(1, -1)
    scaled = scaler.transform(arr)
    prob_malignant = float(model.predict(scaled, verbose=0)[0][0])
    is_malignant = prob_malignant > 0.5
    label = "Malignant (Ganas)" if is_malignant else "Benign (Jinak)"
    confidence = prob_malignant if is_malignant else (1.0 - prob_malignant)
    return {
        "label": label,
        "is_malignant": is_malignant,
        "probability": round(prob_malignant * 100, 2),
        "confidence": round(confidence * 100, 2),
    }

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HTML_TEMPLATE, fields=FEATURE_FIELDS, values={}, result=None)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({"error": "Model atau scaler gagal dimuat."}), 500
    try:
        if request.is_json:
            payload = request.get_json()
            vals = [float(payload[field]) for field, _, _ in FEATURE_FIELDS]
            return jsonify(run_inference(vals))
        else:
            values = {field: request.form[field] for field, _, _ in FEATURE_FIELDS}
            vals = [float(values[field]) for field, _, _ in FEATURE_FIELDS]
            result = run_inference(vals)
            return render_template_string(HTML_TEMPLATE, fields=FEATURE_FIELDS, values=values, result=result)
    except Exception as e:
        return f"Error: {e}", 400

if __name__ == '__main__':
    # Port 7860 wajib untuk Hugging Face Spaces
    app.run(host='0.0.0.0', port=7860)
