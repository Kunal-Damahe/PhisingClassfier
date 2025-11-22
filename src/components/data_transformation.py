import pandas as pd
from src.logger.logger import get_logger
from src.exception.custom_exception import PhishingException
from src.utils.main_utils import save_object
from src.constant.constants import TRANSFORMED_DATA_DIR
import os

# Initialize logger for this module
logger = get_logger(__name__)

class DataTransformation:
    """
    This class handles the transformation of the dataset.
    It drops unwanted columns and separates features and target.
    The transformed data is saved as CSV files in the specified directory.
    """

    def __init__(self, drop_columns=None):
        """
        Constructor for DataTransformation class.

        Parameters:
        - drop_columns (list): Columns to drop from the dataset. Default is ['id'].
        """
        # Set columns to drop; default to ['id'] if not provided
        self.drop_columns = drop_columns or ["id"]

    def transform(self, df):
        """
        Transforms the dataset by dropping specified columns and separating features and target.

        Parameters:
        - df (DataFrame): Input dataset to transform.

        Returns:
        - X (DataFrame): Features after transformation.
        - y (Series): Target column.

        Raises:
        - PhishingException: If transformation fails or target column is missing.
        """
        try:
            logger.info("Starting data transformation")

            # Drop unwanted columns if they exist in the DataFrame
            df = df.drop(columns=[c for c in self.drop_columns if c in df.columns], errors="ignore")

            # Ensure the target column exists
            if "CLASS_LABEL" not in df.columns:
                raise PhishingException("CLASS_LABEL column missing in DataFrame")

            # Separate features (X) and target (y)
            X = df.drop("CLASS_LABEL", axis=1)
            y = df["CLASS_LABEL"]

            # Create directory for transformed data if it doesn't exist
            os.makedirs(TRANSFORMED_DATA_DIR, exist_ok=True)

            # Define paths to save features and target
            X_path = os.path.join(TRANSFORMED_DATA_DIR, "X.csv")
            y_path = os.path.join(TRANSFORMED_DATA_DIR, "y.csv")

            # Save transformed data to CSV
            X.to_csv(X_path, index=False)
            y.to_csv(y_path, index=False)

            logger.info(f"Transformed data saved to {TRANSFORMED_DATA_DIR}")

            # Return transformed features and target
            return X, y

        except Exception as e:
            # Log the exception details
            logger.exception("Data transformation failed")

            # Raise custom exception with detailed error info
            raise PhishingException("Data transformation failed", e)
