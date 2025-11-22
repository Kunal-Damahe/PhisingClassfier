import pandas as pd
import os
import joblib

def save_object(obj, path):
    """
    Saves a Python object to disk using joblib.

    Parameters:
    - obj: The Python object to save (e.g., model, list, dict).
    - path (str): Path including filename where the object will be saved.

    Notes:
    - Creates the directory if it does not exist.
    """
    # Create directory if it does not exist
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Save the object to disk
    joblib.dump(obj, path)

def load_object(path):
    """
    Loads a Python object from disk using joblib.

    Parameters:
    - path (str): Path including filename where the object is stored.

    Returns:
    - The loaded Python object.
    """
    return joblib.load(path)

def read_csv(path):
    """
    Reads a CSV file into a pandas DataFrame.

    Parameters:
    - path (str): Path to the CSV file.

    Returns:
    - df (DataFrame): Loaded dataset.

    Raises:
    - FileNotFoundError: If the CSV file does not exist.
    """
    # Check if file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    # Read CSV into DataFrame
    return pd.read_csv(path)
