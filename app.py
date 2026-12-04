import io
import os
import pickle
import tempfile
import zipfile
import numpy as np
from flask import Flask, render_template_string, request
import keras

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")
NUM_FEATURES = 10


def load_keras_from_pkl(pkl_path: str):
    """Loads a Keras model that was serialized inside a pickle payload."""
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    # If unpickling already returned a Keras model, use it directly
    if isinstance(obj, keras.Model):
        return obj

    # If the payload contains raw bytes of a .keras archive, extract and load it
    raw_bytes = obj if isinstance(obj, (bytes, bytearray)) else None
    if raw_bytes is not None and zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        with tempfile.TemporaryDirectory() as tmpdir:
            keras_file = os.path.join(tmpdir, "restored_model.keras")
            with open(keras_file, "wb") as out:
                out.write(raw_bytes)
            return keras.models.load_model(keras_file)

    raise ValueError(
        "Could not directly extract a Keras model from the pickle file. "
        "Re-save using model.save('model.keras') or pickle.dump(model, f) in a clean environment."
    )


try:
    model = load_keras_from_pkl(MODEL_PATH)
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Neural Predictor — Render Deployment</title>
  <style>
    :root {
      --bg-dark: #09090b;
      --card-bg: rgba(18, 18, 23, 0.92);
      --border-subtle: rgba(255, 255, 255, 0.1);
      --text-main: #f4f4f5;
      --text-muted: #a1a1aa;
      --accent-red: #dc2626;
      --accent-red-hover: #ef4444;
      --gradient-brand: linear-gradient(135deg, #09090b 0%, #dc2626 100%);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    body {
      min-height: 100vh;
      background:
        radial-gradient(circle at top right, rgba(220, 38, 38, 0.22), transparent 45%),
        var(--bg-dark);
      color: var(--text-main);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .container {
      width: 100%;
      max-width: 720px;
      background: var(--card-bg);
      border: 1px solid var(--border-subtle);
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
    }

    .header {
      background: var(--gradient-brand);
      padding: 28px 32px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }

    .header h1 {
      font-size: 1.65rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 6px;
    }

    .header p {
      color: rgba(255, 255, 255, 0.85);
      font-size: 0.95rem;
    }

    .content {
      padding: 28px 32px;
    }

    .alert-error {
      background: rgba(220, 38, 38, 0.15);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fca5a5;
      padding: 14px 16px;
      border-radius: 10px;
      margin-bottom: 20px;
      font-size: 0.9rem;
      line-height: 1.45;
    }

    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }

    @media (max-width: 560px) {
      .grid {
        grid-template-columns: 1fr;
      }
      .header, .content {
        padding: 22px;
      }
    }

    .field label {
      display: block;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .field input {
      width: 100%;
      padding: 11px 13px;
      border-radius: 10px;
      border: 1px solid var(--border-subtle);
      background: #09090b;
      color: var(--text-main);
      font-size: 0.95rem;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    .field input:focus {
      outline: none;
      border-color: var(--accent-red-hover);
      box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.25);
    }

    .actions {
      display: flex;
      gap: 12px;
      align-items: center;
    }

    button[type="submit"] {
      flex: 1;
      padding: 13px 20px;
      border: none;
      border-radius: 10px;
      background: var(--gradient-brand);
      color: #ffffff;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid rgba(255, 255, 255, 0.16);
      transition: transform 0.15s ease, filter 0.2s ease;
    }

    button[type="submit"]:hover {
      filter: brightness(1.12);
      transform: translateY(-1px);
    }

    .btn-reset {
      padding: 13px 16px;
      border-radius: 10px;
      border: 1px solid var(--border-subtle);
      background: transparent;
      color: var(--text-muted);
      font-size: 0.92rem;
      text-decoration: none;
      transition: color 0.2s, border-color 0.2s;
    }

    .btn-reset:hover {
      color: var(--text-main);
      border-color: rgba(255, 255, 255, 0.3);
    }

    .result-card {
      margin-top: 24px;
      padding: 20px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid rgba(220, 38, 38, 0.4);
    }

    .result-label {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #f87171;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .result-value {
      font-size: 1.5rem;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .result-prob {
      font-size: 0.92rem;
      color: var(--text-muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>Model Inference Portal</h1>
      <p>10-Feature Neural Network Prediction Service</p>
    </div>

    <div class="content">
      {% if model_error %}
        <div class="alert-error">
          <strong>Model Load Warning:</strong> {{ model_error }}
        </div>
      {% endif %}

      {% if error %}
        <div class="alert-error">{{ error }}</div>
      {% endif %}

      <form method="POST" action="/">
        <div class="grid">
          {% for i in range(num_features) %}
            <div class="field">
              <label for="f{{ i }}">Feature {{ i + 1 }}</label>
              <input
                type="number"
                step="any"
                id="f{{ i }}"
                name="f{{ i }}"
                value="{{ values[i] if values else '' }}"
                placeholder="Enter value {{ i + 1 }}"
                required
              />
            </div>
          {% endfor %}
        </div>

        <div class="actions">
          <button type="submit">Run Prediction</button>
          <a href="/" class="btn-reset">Clear</a>
        </div>
      </form>

      {% if prediction is not none %}
        <div class="result-card">
          <div class="result-label">Prediction Output</div>
          <div class="result-value">{{ prediction }}</div>
          <div class="result-prob">Sigmoid Probability: {{ probability }}</div>
        </div>
      {% endif %}
    </div>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    values = [""] * NUM_FEATURES
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            parsed = []
            for i in range(NUM_FEATURES):
                raw_val = request.form.get(f"f{i}", "").strip()
                values[i] = raw_val
                parsed.append(float(raw_val))

            if model is None:
                error = "Model is not loaded. Check server logs and model.pkl compatibility."
            else:
                x_input = np.array([parsed], dtype=np.float32)
                prob = float(model.predict(x_input, verbose=0)[0][0])
                probability = f"{prob:.4f}"
                prediction = "Positive (Class 1)" if prob >= 0.5 else "Negative (Class 0)"
        except ValueError:
            error = "Please enter valid numeric values for all 10 features."
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        num_features=NUM_FEATURES,
        values=values,
        prediction=prediction,
        probability=probability,
        error=error,
        model_error=model_error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
