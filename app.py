from flask import Flask, render_template, request, send_file
import pandas as pd
import os
from src.pipelines.prediction_pipeline import PredictionPipeline
from src.logger.logger import get_logger

# Initialize Flask app
app = Flask(__name__)

# Initialize logger for this module
logger = get_logger(__name__)

# =========================
# Home Route
# =========================
@app.route("/")
def home():
    """
    Renders the home page where users can upload a CSV file for prediction.
    """
    return render_template("index.html")


# =========================
# Prediction Route
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles CSV file upload, performs predictions using the trained model,
    saves predictions to CSV, and renders preview of results.
    """
    # Check if file part exists in request
    if 'file' not in request.files:
        return "No file uploaded!", 400

    file = request.files['file']

    # Check if a file was actually selected
    if file.filename == "":
        return "Empty file!", 400

    # Read uploaded CSV into pandas DataFrame
    df = pd.read_csv(file)

    # Initialize prediction pipeline
    pipeline = PredictionPipeline()

    # Predict on the DataFrame
    preds = pipeline.predict_df(df)

    # Add prediction column (1 -> Phishing, 0 -> Legitimate)
    df["PREDICTION"] = ["Phishing" if p == 1 else "Legitimate" for p in preds]

    # Save full predicted output to CSV
    out_path = "predicted_output.csv"
    df.to_csv(out_path, index=False)

    # Render preview of first 10 rows as HTML table
    preview = df.head(10).to_html(classes="table table-striped", index=False)
    return render_template("result_multi.html", table=preview)


# =========================
# Download Route
# =========================
@app.route("/download")
def download():
    """
    Allows the user to download the full predicted CSV file.
    """
    return send_file("predicted_output.csv", as_attachment=True)


# =========================
# Run Flask App
# =========================
if __name__ == "__main__":
    # Run app in debug mode for development
    app.run(debug=True)
