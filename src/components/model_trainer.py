from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.logger.logger import get_logger
from src.utils.main_utils import save_object
from src.constant.constants import MODEL_DIR, MODEL_FILE, FEATURES_FILE
import os

# Initialize logger for this module
logger = get_logger(__name__)

class ModelTrainer:
    """
    This class handles training a machine learning model.
    It splits the data, trains a RandomForestClassifier, evaluates accuracy,
    and saves the trained model and feature names to disk.
    """

    def __init__(self, model_dir=MODEL_DIR):
        """
        Constructor for ModelTrainer.

        Parameters:
        - model_dir (str): Directory to save the trained model and features.
        """
        # Create model directory if it does not exist
        os.makedirs(model_dir, exist_ok=True)
        self.model_dir = model_dir

    def train(self, X, y):
        """
        Trains a RandomForestClassifier on the provided dataset.

        Parameters:
        - X (DataFrame): Feature data.
        - y (Series or array): Target labels.

        Returns:
        - model: Trained RandomForestClassifier model.
        - acc (float): Accuracy of the model on the test set.
        """
        # Log that data splitting is starting
        logger.info("Splitting data")

        # Split data into training and testing sets (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Log that model training is starting
        logger.info("Training RandomForestClassifier")

        # Initialize RandomForestClassifier with 200 trees
        model = RandomForestClassifier(n_estimators=200, random_state=42)

        # Fit the model on training data
        model.fit(X_train, y_train)

        # Predict on the test data
        preds = model.predict(X_test)

        # Calculate accuracy of the model
        acc = accuracy_score(y_test, preds)
        logger.info(f"Model accuracy: {acc:.4f}")

        # Save the trained model to disk
        save_object(model, MODEL_FILE)

        # Save the feature names to disk
        save_object(list(X_train.columns), FEATURES_FILE)
        logger.info(f"Saved model to {MODEL_FILE} and features to {FEATURES_FILE}")

        # Return trained model and accuracy
        return model, acc
