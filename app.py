from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load model & encoders
model = joblib.load("crop_model.pkl")
soil_encoder = joblib.load("soil_encoder.pkl")
crop_encoder = joblib.load("crop_encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        try:
            temp = float(request.form["Temparature"])
            hum = float(request.form["Humidity"])
            moist = float(request.form["Moisture"])
            soil = request.form["Soil Type"]
            n = float(request.form["Nitrogen"])
            p = float(request.form["Phosphorous"])
            k = float(request.form["Potassium"])

            soil_encoded = soil_encoder.transform([soil])[0]

            sample = pd.DataFrame([[temp, hum, moist, soil_encoded, n, p, k]],
                columns=[
                    'Temparature',
                    'Humidity',
                    'Moisture',
                    'Soil Type',
                    'Nitrogen',
                    'Phosphorous',
                    'Potassium'
                ])

            pred_encoded = model.predict(sample)[0]
            prediction = crop_encoder.inverse_transform([pred_encoded])[0]

        except Exception as e:
            prediction = "Invalid Input"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
