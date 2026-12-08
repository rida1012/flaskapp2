
import os
import json
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import zipfile

MODEL_DIR = os.path.join(BASE_DIR, "plantbind_assignment_model.keras")
MODEL_PATH = os.path.join(BASE_DIR, "compiled_model.keras")

# If GitHub has plantbind_assignment_model.keras as a folder, zip it into a valid .keras file
if os.path.isdir(MODEL_DIR):
    with zipfile.ZipFile(MODEL_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in os.listdir(MODEL_DIR):
            fpath = os.path.join(MODEL_DIR, fname)
            if os.path.isfile(fpath):
                zf.write(fpath, arcname=fname)
else:
    MODEL_PATH = MODEL_DIR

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
