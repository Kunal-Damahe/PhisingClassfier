import logging
import os

def get_logger(name=__name__, log_file="phishing_project.log"):
    """
    Initializes and returns a logger that logs messages to both console and file.

    Parameters:
    - name (str): Name of the logger, typically __name__.
    - log_file (str): Name of the log file to save logs.

    Returns:
    - logger: Configured logging.Logger object.
    """
    # Get a logger instance with the given name
    logger = logging.getLogger(name)

    # If logger already has handlers, return it (avoid duplicate logs)
    if logger.handlers:
        return logger

    # Set the logging level to INFO
    logger.setLevel(logging.INFO)

    # -----------------------
    # Console Handler
    # -----------------------
    ch = logging.StreamHandler()  # Logs to console
    ch.setLevel(logging.INFO)     # Set level for console
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")  # Log format
    ch.setFormatter(fmt)          # Apply format to console handler
    logger.addHandler(ch)         # Add console handler to logger

    # -----------------------
    # File Handler
    # -----------------------
    os.makedirs("logs", exist_ok=True)  # Create logs directory if it doesn't exist
    fh = logging.FileHandler(os.path.join("logs", log_file))  # Log to file
    fh.setLevel(logging.INFO)           # Set level for file
    fh.setFormatter(fmt)                # Apply format to file handler
    logger.addHandler(fh)               # Add file handler to logger

    return logger  # Return the configured logger
