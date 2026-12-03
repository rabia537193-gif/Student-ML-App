import os
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "student_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at '{MODEL_PATH}'. Run 'python train.py' first."
    )

model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    hours_input = None
    error = None

    if request.method == "POST":
        hours_raw = request.form.get("hours", "").strip()
        try:
            hours = float(hours_raw)
            if hours < 0:
                error = "Study hours cannot be negative."
            else:
                hours_input = hours
                pred_value = model.predict(np.array([[hours]]))[0]
                # Clamp to a realistic 0–100 marks range if desired
                prediction = round(float(pred_value), 2)
        except ValueError:
            error = "Please enter a valid number for study hours."

    return render_template(
        "index.html",
        prediction=prediction,
        hours_input=hours_input,
        error=error,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    if "hours" not in data:
        return jsonify({"error": "Missing 'hours' field in JSON body."}), 400

    try:
        hours = float(data["hours"])
        if hours < 0:
            return jsonify({"error": "'hours' cannot be negative."}), 400
        pred_value = model.predict(np.array([[hours]]))[0]
        return jsonify({
            "study_hours": hours,
            "predicted_marks": round(float(pred_value), 2),
        })
    except (ValueError, TypeError):
        return jsonify({"error": "'hours' must be a valid number."}), 400


if __name__ == "__main__":
    app.run(debug=True)