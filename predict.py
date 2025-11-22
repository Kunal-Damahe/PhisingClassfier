import pandas as pd
from src.pipelines.prediction_pipeline import PredictionPipeline

def predict_file(path):
    """
    Reads a CSV file, runs predictions using the trained model, 
    and saves the results to a new CSV file.

    Parameters:
    - path (str): Path to the input CSV file.
    """
    # Load input CSV into DataFrame
    df = pd.read_csv(path)

    # Initialize the prediction pipeline
    pipeline = PredictionPipeline()

    # Predict using the pipeline
    preds = pipeline.predict_df(df)

    # Add predictions as a new column
    df["PREDICTION"] = preds

    # Define output path
    out = "predicted_output.csv"

    # Save predictions to CSV
    df.to_csv(out, index=False)
    print(f"Predictions saved to {out}")


if __name__ == "__main__":
    import sys
    # Check for command-line argument
    if len(sys.argv) < 2:
        print("Usage: python predict.py <input_csv>")
    else:
        # Call predict_file with the provided CSV path
        predict_file(sys.argv[1])
