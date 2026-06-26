"""
Module: custom_exceptions.py
Description: Defines specific, inheritance-based runtime exceptions for the 
             data analysis pipeline to provide localized, high-confidence error recovery.
"""

class DataPipelineError(Exception):
    """
    Base exception class for the data pipeline. 
    All other user-defined exceptions inherit from this class.
    """
    def __init__(self, message="An error occurred within the data pipeline."):
        self.message = message
        super().__init__(self.message)

class DataFormatError(DataPipelineError):
    """Raised when an input CSV file is missing, empty, or incorrectly formatted."""
    pass

class DatabaseStorageError(DataPipelineError):
    """Raised when SQLAlchemy or SQLite encounters a critical structural or write error."""
    pass

class CalculationError(DataPipelineError):
    """Raised when mathematical calculations fail due to mismatched data arrays."""
    pass