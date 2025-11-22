from src.utils.main_utils import read_csv
from src.constant.constants import DATA_PATH
from src.exception.custom_exception import PhishingException
from src.logger.logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)

class DataIngestion:
    """
    This class handles loading the dataset from the specified CSV file.
    It reads the file and returns it as a pandas DataFrame.
    """

    def __init__(self, data_path=DATA_PATH):
        """
        Constructor for DataIngestion class.

        Parameters:
        - data_path (str): Path to the CSV file containing dataset.
        """
        self.data_path = data_path  # Store the dataset path

    def ingest_data(self):
        """
        Loads the data from CSV file.

        Returns:
        - df (DataFrame): Loaded dataset as a pandas DataFrame.

        Raises:
        - PhishingException: If reading the CSV file fails.
        """
        try:
            # Log the path from where data will be loaded
            logger.info(f"Loading data from: {self.data_path}")

            # Read CSV file using custom read_csv function
            df = read_csv(self.data_path)

            # Log shape of DataFrame for verification
            logger.info(f"Data shape: {df.shape}")

            return df  # Return loaded dataset

        except Exception as e:
            # Log the exception details
            logger.exception("Failed to ingest data")

            # Raise custom exception with detailed error info
            raise PhishingException("Data ingestion failed", e)
