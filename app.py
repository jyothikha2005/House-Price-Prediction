from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("house_price_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Get user input
    area = float(request.form["area"])
    bedrooms = int(request.form["bedrooms"])
    bathrooms = int(request.form["bathrooms"])
    stories = int(request.form["stories"])
    parking = int(request.form["parking"])

    mainroad = request.form["mainroad"]
    guestroom = request.form["guestroom"]
    basement = request.form["basement"]
    hotwaterheating = request.form["hotwaterheating"]
    airconditioning = request.form["airconditioning"]
    prefarea = request.form["prefarea"]
    furnishingstatus = request.form["furnishingstatus"]

    # Create input dictionary
    data = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,

        "mainroad_yes": 1 if mainroad == "yes" else 0,
        "guestroom_yes": 1 if guestroom == "yes" else 0,
        "basement_yes": 1 if basement == "yes" else 0,
        "hotwaterheating_yes": 1 if hotwaterheating == "yes" else 0,
        "airconditioning_yes": 1 if airconditioning == "yes" else 0,
        "prefarea_yes": 1 if prefarea == "yes" else 0,

        "furnishingstatus_semi-furnished": 1 if furnishingstatus == "semi-furnished" else 0,
        "furnishingstatus_unfurnished": 1 if furnishingstatus == "unfurnished" else 0
    }

    # Convert to DataFrame
    input_data = pd.DataFrame([data])

    # Predict
    prediction = model.predict(input_data)[0]

    return render_template(
        "index.html",
        prediction=f"₹ {prediction:,.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)