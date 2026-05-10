from flask import Flask, render_template, request, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__)
MODEL_FILENAME = "diabetes_logistic_model.pkl"
SCALER_FILENAME = "diabetes_scaler.pkl"
MODEL_DIR = os.path.abspath(os.path.dirname(__file__))

model = joblib.load(os.path.join(MODEL_DIR, MODEL_FILENAME))
scaler = joblib.load(os.path.join(MODEL_DIR, SCALER_FILENAME))

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    values = {
        "Glucose": "",
        "BloodPressure": "",
        "SkinThickness": "",
        "Insulin": "",
        "BMI": "",
        "DiabetesPedigreeFunction": "",
        "Age": "",
    }

    if request.method == "POST":
        try:
            values = {key: request.form.get(key, "").strip() for key in values}
            input_data = [float(values[key]) for key in values]
            scaled_input = scaler.transform([input_data])
            prediction = model.predict(scaled_input)[0]
            probability = model.predict_proba(scaled_input)[0][prediction]
            result = {
                "label": "Diabetic" if prediction == 1 else "Not diabetic",
                "probability": round(float(probability), 4),
            }
        except ValueError:
            result = {"error": "Please enter valid numeric values for all fields."}

    return render_template("index.html", result=result, values=values)

@app.route("/download-model")
def download_model():
    return send_from_directory(MODEL_DIR, MODEL_FILENAME, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
