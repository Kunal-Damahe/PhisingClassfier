class PhishingException(Exception):
    """
    Custom exception class for handling errors in the phishing classifier project.

    Attributes:
    - message (str): Description of the error.
    - errors (optional): Original exception or additional error details.
    """

    def __init__(self, message, errors=None):
        # Call the base Exception constructor with the error message
        super().__init__(message)

        # Store additional error details if provided
        self.errors = errors
