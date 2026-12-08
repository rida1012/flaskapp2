
import os
import json
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Find the model file automatically (handles .keras, .keras.zip, or subfolders)
MODEL_PATH = None
for root, dirs, files in os.walk(BASE_DIR):
    for fname in files:
        if fname in ("plantbind_assignment_model.keras", "plantbind_assignment_model.keras.zip"):
            MODEL_PATH = os.path.join(root, fname)
            break
    if MODEL_PATH:
        break

if MODEL_PATH is None:
    raise FileNotFoundError(f"Model not found anywhere inside {BASE_DIR}. Files present: {os.listdir(BASE_DIR)}")

# If GitHub uploaded it with a trailing .zip, copy/rename to .keras for Keras 3
if MODEL_PATH.endswith(".zip"):
    clean_path = MODEL_PATH[:-4]
    os.rename(MODEL_PATH, clean_path)
    MODEL_PATH = clean_path

# Load trained model
model = load_model(MODEL_PATH)

# Load TF label names
with open(LABELS_PATH, "r") as file:
    tf_labels = json.load(file)


def encode_sequence(sequence):
    mapping = {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3
    }

    encoded = np.zeros((101, 4), dtype=np.float32)

    for i, nucleotide in enumerate(sequence):
        encoded[i, mapping[nucleotide]] = 1.0

    return np.expand_dims(encoded, axis=0)


@app.route("/", methods=["GET", "POST"])
def home():

    predictions = []
    sequence = ""
    error = None

    if request.method == "POST":

        sequence = request.form.get("sequence", "").upper().strip()

        if len(sequence) != 101:
            error = "DNA sequence must contain exactly 101 nucleotides."

        elif any(base not in "ACGT" for base in sequence):
            error = "Only A, C, G and T are allowed."

        else:
            encoded = encode_sequence(sequence)

            scores = model.predict(encoded, verbose=0)[0]

            top_indices = np.argsort(scores)[::-1][:10]

            predictions = [
                {
                    "name": tf_labels[i],
                    "score": round(float(scores[i]) * 100, 2)
                }
                for i in top_indices
            ]

    return render_template(
        "index.html",
        predictions=predictions,
        sequence=sequence,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
