from sklearn.metrics import classification_report, confusion_matrix
from src.logger.logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)

def evaluate(model, X_test, y_test):
    """
    Evaluates a trained model on test data.

    Parameters:
    - model: Trained machine learning model with a `predict` method.
    - X_test (DataFrame or array): Features for testing.
    - y_test (Series or array): True target values for testing.

    Returns:
    - report (dict): Classification metrics (precision, recall, f1-score) as a dictionary.
    - cm (ndarray): Confusion matrix as a numpy array.
    """
    # Make predictions on the test data
    preds = model.predict(X_test)

    # Generate classification metrics as a dictionary
    report = classification_report(y_test, preds, output_dict=True)

    # Compute confusion matrix
    cm = confusion_matrix(y_test, preds)

    # Log that evaluation is complete
    logger.info("Evaluation complete")

    # Return both metrics and confusion matrix
    return report, cm