from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.logger.logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)

def run_training():
    """
    Runs the full training pipeline:
    1. Ingests raw data.
    2. Transforms data (drops unwanted columns, separates features and target).
    3. Trains a RandomForestClassifier.
    4. Saves the trained model and feature names.

    Returns:
    - model: Trained RandomForestClassifier.
    - acc (float): Accuracy on test set.
    """
    # Log start of training pipeline
    logger.info("Starting training pipeline")

    # -------------------------------
    # Step 1: Data Ingestion
    # -------------------------------
    ingestor = DataIngestion()     # Initialize data ingestion
    df = ingestor.ingest_data()    # Load dataset

    # -------------------------------
    # Step 2: Data Transformation
    # -------------------------------
    transformer = DataTransformation()  # Initialize transformer
    X, y = transformer.transform(df)    # Transform dataset into features and target

    # -------------------------------
    # Step 3: Model Training
    # -------------------------------
    trainer = ModelTrainer()        # Initialize model trainer
    model, acc = trainer.train(X, y)  # Train model and get accuracy

    # Log completion of training pipeline
    logger.info("Training pipeline completed")

    # Return trained model and accuracy
    return model, acc

# Entry point for script execution
if __name__ == "__main__":
    run_training()
