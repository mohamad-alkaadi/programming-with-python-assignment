"""
Module: database_handler.py
Description: Manages SQLAlchemy ORM schemas and structural connections. Orchestrates 
             the data ingestion from external CSV layers directly into SQLite tables.
"""
from sqlalchemy import create_engine, Column, Float, String, Integer
from sqlalchemy.orm import declarative_base, sessionmaker
import pandas as pd
from custom_exceptions import DatabaseStorageError, DataFormatError

#  import the declarative_base so when we inherit it in a class detention we tell SQLAlchemy: "Register this class as a database model.
Base = declarative_base()

class TrainingTable(Base):
    """
    SQLAlchemy ORM model representing the training datasets table.

    This class registers the table structure within the declarative base metadata
    and defines the columns used to store the independent variable and its corresponding
    dependent experimental target profiles.

    Attributes:
        - x (Float): The independent variable serving as the table's primary key (X-axis).
        - y1 (Float): The dependent variable tracking the first training profile (Y1).
        - y2 (Float): The dependent variable tracking the second training profile (Y2).
        - y3 (Float): The dependent variable tracking the third training profile (Y3).
        - y4 (Float): The dependent variable tracking the fourth training profile (Y4).
    """
    __tablename__ = 'training_data'
    x = Column(Float, primary_key=True)
    y1 = Column(Float)
    y2 = Column(Float)
    y3 = Column(Float)
    y4 = Column(Float)

class IdealTable(Base):
    """
    SQLAlchemy ORM model representing the 50 ideal reference functions table.

    This class registers the template dataset profile within the declarative base 
    metadata. While the independent variable is declared statically, the fifty 
    dependent mathematical candidate function columns (y1 through y50) are injected 
    dynamically into the database framework during data migration.

    Attributes:
        - x (Float): The independent variable serving as the table's primary key (X-axis).
        - y1...y50 (Float): Fifty dynamically populated columns storing theoretical 
            reference function coordinate values.
    """
    __tablename__ = 'ideal_functions'
    x = Column(Float, primary_key=True)

class TestMappingTable(Base):
    """
    SQLAlchemy ORM model representing the final test data mapping results table.

    This class registers the table structure within the declarative base metadata
    to store individual test coordinate points along with their mathematically 
    minimized deviations and the corresponding ideal function assignments.

    Attributes:
        - id (Integer): Automatic incrementing unique row identifier serving as the primary key.
        - x (Float): The independent coordinate value from the test dataset (X-axis).
        - y (Float): The dependent experimental coordinate value from the test dataset (Y-axis).
        - delta_y (Float): The absolute deviation (residual) between the test Y value 
            and the mapped ideal function's Y value.
        - ideal_func_no (Column): A string indicating the designated ideal function 
            (e.g., 'y1' through 'y50') that satisfied the gatekeeper criteria.
    """
    __tablename__ = 'test_mapping'
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y = Column(Float)
    delta_y = Column(Float)
    ideal_func_no = Column(String)

class DatabaseHandler:
    """
    Database controller executing SQLite infrastructure management and data migrations.

    This class orchestrates SQLAlchemy database engine initialization, executes 
    schema compilation, establishes contextual session connections, and manages 
    the transformation of tabular CSV files into relational data models.
    """
    
    def __init__(self, db_name="sqlite:///project_data.db"):
        """
        Initializes the database connection engine and generates physical tables.

        This constructor binds the database context, deploys the declarative table 
        structures to the targeted engine file system, and instantiates an open 
        working ORM session.

        Args:
            - db_name (str): The connection URI string pointing to the SQLite database.
                Defaults to "sqlite:///project_data.db".

        Raises:
            - DatabaseStorageError: If the SQLAlchemy engine fails to compile or cannot 
                establish connection context with the targeted directory path.
        """
        try:
            self.engine = create_engine(db_name)
            Base.metadata.create_all(self.engine)
            Session = sessionmaker(bind=self.engine)
            self.session = Session()
        except Exception as e:
            raise DatabaseStorageError(f"Failed to initialize database: {e}")

    def load_csv_to_table(self, file_path, table_name):
        """
        Reads an external CSV dataset via Pandas and streams it into a relational table.

        This method acts as a parser layer that validates file existence, ensures 
        the source structural payload is populated, and safely injects the resulting 
        DataFrame rows directly into the database engine.

        Args:
            - file_path (str): The relative or absolute path to the target CSV file.
            - table_name (str): The exact database destination table name target.

        Returns:
            pd.DataFrame: The parsed Pandas DataFrame containing the validated raw values.

        Raises:
            - DataFormatError: If the file path does not exist on the file system or 
                the underlying parsed CSV matrix contains zero records.
            - DatabaseStorageError: If SQLAlchemy encounters low-level transactional 
                write, column data-type mismatch, or structural syntax execution errors.
        """
        try:
            df = pd.read_csv(file_path)
            if df.empty:
                raise DataFormatError(f"The file {file_path} is empty.")
            df.to_sql(table_name, con=self.engine, if_exists='replace', index=False)
            return df
        except FileNotFoundError:
            raise DataFormatError(f"CSV file not found: {file_path}")
        except Exception as e:
            raise DatabaseStorageError(f"Error loading {file_path} to DB: {e}")