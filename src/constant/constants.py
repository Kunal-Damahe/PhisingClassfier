# Path to the raw dataset CSV file
DATA_PATH = "data/phishing.csv"

# Base directory to store all artifacts (models, transformed data, etc.)
ARTIFACT_DIR = "artifacts"

# Directory to save trained models
MODEL_DIR = ARTIFACT_DIR + "/model_trainer"

# Path to save the trained model object
MODEL_FILE = MODEL_DIR + "/model.pkl"

# Path to save the feature names used in the model
FEATURES_FILE = MODEL_DIR + "/features.pkl"

# Directory to save transformed dataset (features & target)
TRANSFORMED_DATA_DIR = ARTIFACT_DIR + "/data_transformation"
