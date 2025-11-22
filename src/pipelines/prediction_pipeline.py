import os
import joblib
import pandas as pd
from src.constant.constants import MODEL_FILE, FEATURES_FILE
from src.exception.custom_exception import PhishingException
from src.logger.logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)

class PredictionPipeline:
    """
    Class to handle predictions using a trained machine learning model.

    It loads the trained model and feature list, and provides methods
    to predict on a full DataFrame or a single input dictionary.
    """

    def __init__(self):
        """
        Initializes the prediction pipeline by loading the model and features.

        Raises:
        - PhishingException: If the model file or features file is missing.
        """
        # Check if model and feature files exist
        if not os.path.exists(MODEL_FILE) or not os.path.exists(FEATURES_FILE):
            raise PhishingException("Model or feature file missing. Train first.")

        # Load trained model from disk
        self.model = joblib.load(MODEL_FILE)

        # Load feature names used during training
        self.features = joblib.load(FEATURES_FILE)

    def predict_df(self, df: pd.DataFrame):
        """
        Predicts target values for a DataFrame of inputs.

        Parameters:
        - df (DataFrame): Input features for prediction.

        Returns:
        - preds (ndarray): Predicted target values.
        """
        # Drop unwanted columns if present in the DataFrame
        drop_cols = ["id", "CLASS_LABEL", "label", "target"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        # Reindex DataFrame to match training features; fill missing columns with 0
        df = df.reindex(columns=self.features, fill_value=0)

        # Make predictions
        preds = self.model.predict(df)
        return preds

    def predict_single(self, input_dict: dict):
        """
        Predicts the target value for a single input.

        Parameters:
        - input_dict (dict): Dictionary containing feature values.

        Returns:
        - int: Predicted class label.
        """
        # Convert input dictionary to a single-row DataFrame
        df = pd.DataFrame([input_dict])

        # Predict using the full DataFrame method
        preds = self.predict_df(df)

        # Return the first prediction as integer
        return int(preds[0])
