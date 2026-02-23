from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scalar.pkl")

@app.route('/')
def main_page():
    return render_template('main_page.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # Read CSV
    df = pd.read_csv(file)

    # Save student names if available
    if "Student_ID" in df.columns:
        student_ids = df["Student_ID"]
        df = df.drop("Student_ID", axis=1)
    else:
        student_ids = [f"Student_{i}" for i in range(len(df))]

    # Scale features
    X = scaler.transform(df)

    # Predict probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Predict class
    predictions = model.predict(X)

    # Find highest probability student
    winner_index = probabilities.argmax()

    results = []
    for i in range(len(df)):
        results.append({
            "student": student_ids[i],
            "probability": float(probabilities[i]),
            "prediction": int(predictions[i]),
            "winner": True if i == winner_index else False
        })

    return render_template("result.html", results=results)


if __name__ == '__main__':
    app.run(debug=True)