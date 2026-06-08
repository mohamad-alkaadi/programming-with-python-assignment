class DataPipelineError(Exception):
    """
     Base exception class for all errors occurring within this data pipeline. 
    """
    def __init__(self, message="An error occurred within the data pipeline."):
        self.message = message
        super().__init__(self.message)

class DataFormatError(DataPipelineError):
    """
    Raised when an input CSV file contains structure or data validation errors.
    """
    def __init__(self,message="Input data does not conform to the expected format."):
        super.__init__(message)

class CalculationError(DataPipelineError):
    """
    Raised when mathematical calculation fails.
    """
    def __init__(self, message="Mathematical calculations or mapping operations failed."):
        super().__init__(message)