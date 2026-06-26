# Data Analysis and Visualization Pipeline

This project implements a data analysis and visualization pipeline that processes training and test data, identifies ideal functions using a least-squares regression method, and visualizes the results.

## Description

The pipeline performs the following steps:
1.  **Database Initialization**: A SQLite database is created to store the data.
2.  **Data Loading**: Training, ideal, and test data are loaded from CSV files into the database.
3.  **Model Selection**: The best-fitting ideal functions for the training data are determined using a least-squares regression approach.
4.  **Test Data Evaluation**: The test data is evaluated against the selected ideal functions to find the best match.
5.  **Result Storage**: The results of the evaluation are stored in the database.
6.  **Visualization**: The results are visualized using the Bokeh library, showing the test data points mapped to the ideal functions.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

To run the data analysis and visualization pipeline, execute the following command:
```bash
python main.py
```
This will perform the entire pipeline and open a web browser to display the interactive visualization.

## File Descriptions

-   `main.py`: The main entry point of the application. It orchestrates the entire data analysis and visualization pipeline.
-   `data_processor.py`: Contains the core logic for data processing, including the `ModelSelector` class that performs the least-squares regression and test data evaluation.
-   `database_handler.py`: Manages all database operations, including database creation, schema definition, and data loading from CSV files.
-   `custom_exceptions.py`: Defines custom exception classes for specific error handling within the pipeline.
-   `requirements.txt`: Lists the Python dependencies required for the project.
-   `data/`: This directory contains the data files in CSV format.
    -   `train.csv`: Training data.
    -   `ideal.csv`: Ideal functions data.
    -   `test.csv`: Test data.
-   `tests/`: This directory contains the unit tests for the project.
    -   `test_processor.py`: Unit tests for the data processor.

## Testing

To run the unit tests, use the following command:
```bash
pytest
```

## Data

The project uses three CSV files located in the `data/` directory:
-   `train.csv`: Contains the training data with 'x' and 'y' coordinates for four different training functions.
-   `ideal.csv`: Contains the data for 50 ideal functions.
-   `test.csv`: Contains the test data points to be mapped to the ideal functions.

## Dependencies

The project dependencies are listed in the `requirements.txt` file:
-   pandas
-   numpy
-   sqlalchemy
-   bokeh
-   pytest
