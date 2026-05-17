from flask import Flask, jsonify, render_template, request
from joblib import load
import pandas as pd

# Flask app initialization
app = Flask(__name__)



try:
    model = load("model.pkl")
    tfidf = load("tfidf.pkl")
except Exception:
    model = None
    tfidf = None



# here we read from the cleaned dataset.

MEDICINE_DATA_PATH = "processed_medicine_data.csv"

try:
    df_meds = pd.read_csv(MEDICINE_DATA_PATH)
    if "Medicine Name" in df_meds.columns:
        medicine_names = (
            df_meds["Medicine Name"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )
    else:
        medicine_names = []
except Exception:
    medicine_names = []



@app.route("/", methods=["GET"])
def index():
    """Render the beginner-friendly input form."""
    return render_template("index.html")


@app.route("/suggest", methods=["GET"])
def suggest():
    """Return autocomplete suggestions for medicine names.

    Frontend sends: /suggest?query=<typed text>
    Backend returns: JSON list of top 10 matching medicine names.

    Matching rules:
    - case-insensitive
    - substring match (e.g., 'par' matches 'Paracetamol')
    """

    query = request.args.get("query", "").strip().lower()

    # If query is empty, return an empty list (requirement)
    if not query:
        return jsonify([])

    # If dataset wasn't loaded, return empty list
    if not medicine_names:
        return jsonify([])

    matches = []
    seen = set()  # avoid duplicates

    # Top 10 substring matches
    for name in medicine_names:
        if not name:
            continue
        key = str(name).strip()
        if not key:
            continue

        if query in key.lower() and key not in seen:
            seen.add(key)
            matches.append(key)

        if len(matches) >= 10:
            break

    return jsonify(matches)



@app.route("/predict", methods=["POST"])
def predict():
    """Receive form data, run real ML inference, and show result."""

    # Read values from the submitted form
    drug_name = request.form.get("drug_name", "").strip()
    age = request.form.get("age", "").strip()
    gender = request.form.get("gender", "").strip()
    dosage = request.form.get("dosage", "").strip()
    symptoms = request.form.get("symptoms", "").strip()

    # Combine fields into ONE text input (as requested)
    combined_text = f"{drug_name} {symptoms} {gender} {dosage} {age}".strip()

    # Error handling if model is not loaded
    if model is None or tfidf is None:
        result = {
            "label": "Unable to Predict",
            "risk_probability": None,
            "note": "Model files (model.pkl / tfidf.pkl) were not found or could not be loaded. Run main.py training first.",
            "css_class": "result-error",
            "inputs": {
                "Drug Name": drug_name,
                "Age": age,
                "Gender": gender,
                "Dosage": dosage,
                "Symptoms": symptoms,
            },
        }
        return render_template("index.html", result=result)

    try:
        # Convert the combined text using the saved TF-IDF vectorizer
        X = tfidf.transform([combined_text])

        # Predict class (0/1)
        pred = int(model.predict(X)[0])

        # Predict probability for class 1 (high risk)
        # RandomForestClassifier supports predict_proba
        prob_high = float(model.predict_proba(X)[0][1]) * 100.0
        risk_probability = round(prob_high, 2)

        # Map to label + beginner-friendly message
        if pred == 1:
            label = "High Risk of Side Effects"
            note = "High risk based on the ML model probability."
            css_class = "result-high"
        else:
            label = "Low Risk of Side Effects"
            note = "Low risk based on the ML model probability."
            css_class = "result-low"

        result = {
            "label": label,
            "risk_probability": risk_probability,
            "note": note,
            "css_class": css_class,
            "inputs": {
                "Drug Name": drug_name,
                "Age": age,
                "Gender": gender,
                "Dosage": dosage,
                "Symptoms": symptoms,
            },
        }

    except Exception as e:
        # If something goes wrong during inference, show it nicely
        result = {
            "label": "Prediction Error",
            "risk_probability": None,
            "note": f"An error occurred while predicting: {e}",
            "css_class": "result-error",
            "inputs": {
                "Drug Name": drug_name,
                "Age": age,
                "Gender": gender,
                "Dosage": dosage,
                "Symptoms": symptoms,
            },
        }

    return render_template("index.html", result=result)


# Entry point for running the Flask app
if __name__ == "__main__":
    app.run(debug=True)



