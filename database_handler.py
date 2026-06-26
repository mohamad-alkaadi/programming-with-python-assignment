"""
Database management system using SQLAlchemy.
"""
from sqlalchemy import create_engine, Column, Float, String, Integer
from sqlalchemy.orm import declarative_base, sessionmaker
import pandas as pd
from custom_exceptions import DatabaseStorageError, DataFormatError

Base = declarative_base()

class TrainingTable(Base):
    """Models the Training Data dataset."""
    __tablename__ = 'training_data'
    x = Column(Float, primary_key=True)
    y1 = Column(Float)
    y2 = Column(Float)
    y3 = Column(Float)
    y4 = Column(Float)

class IdealTable(Base):
    """Models the 50 Ideal Functions dataset."""
    __tablename__ = 'ideal_functions'
    x = Column(Float, primary_key=True)
    # The 50 columns (y1-y50) are generated dynamically during data insertion.

class TestMappingTable(Base):
    """Models the mapped test data points."""
    __tablename__ = 'test_mapping'
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y = Column(Float)
    delta_y = Column(Float)
    ideal_func_no = Column(String)

class DatabaseHandler:
    """Handles SQLite database creation and data ingestion."""
    
    def __init__(self, db_name="sqlite:///project_data.db"):
        try:
            self.engine = create_engine(db_name)
            Base.metadata.create_all(self.engine)
            Session = sessionmaker(bind=self.engine)
            self.session = Session()
        except Exception as e:
            raise DatabaseStorageError(f"Failed to initialize database: {e}")

    def load_csv_to_table(self, file_path, table_name):
        """Reads a CSV using Pandas and loads it into the specified SQLite table."""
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