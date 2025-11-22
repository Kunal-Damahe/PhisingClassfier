from src.pipelines.training_pipeline import run_training

if __name__ == "__main__":
    """
    Entry point for running the full training pipeline.

    Steps performed:
    1. Ingest raw phishing dataset.
    2. Transform dataset (drop unwanted columns, separate features and target).
    3. Train a RandomForestClassifier.
    4. Save trained model and feature names for later prediction.
    5. Return trained model and accuracy.
    """
    # Run the training pipeline
    model, acc = run_training()

    # Print model accuracy on test set
    print(f"Training finished — accuracy: {acc:.4f}")
