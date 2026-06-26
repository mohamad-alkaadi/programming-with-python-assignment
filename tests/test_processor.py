"""
Complete unit tests for mathematical logic and error handling.
"""
import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_processor import ModelSelector
from database_handler import DatabaseHandler
from custom_exceptions import DataFormatError

class TestModelSelector(unittest.TestCase):
    
    def setUp(self):
        """Sets up mock data for testing the math engine."""
        self.train_mock = pd.DataFrame({'x': [1.0, 2.0], 'y1': [10.0, 20.0]})
        
        self.ideal_mock = pd.DataFrame({
            'x': [1.0, 2.0], 
            'y_good': [10.1, 20.1], 
            'y_bad': [50.0, 80.0]    
        })
        
        self.test_mock = pd.DataFrame({'x': [1.0], 'y': [10.15]})
        self.processor = ModelSelector(self.train_mock, self.ideal_mock, self.test_mock)

    def test_find_best_ideal_functions(self):
        """Tests if Least-Squares correctly identifies the closest function."""
        self.processor.find_best_ideal_functions()
        self.assertEqual(self.processor.chosen_functions['y1'], 'y_good')
        
    def test_gatekeeper_rule(self):
        """Tests if the max deviation threshold rejects/accepts points properly."""
        self.processor.find_best_ideal_functions()
        results = self.processor.evaluate_test_data()
        self.assertFalse(results.empty)
        self.assertEqual(results.iloc[0]['ideal_func_no'], 'y_good')

class TestDatabaseHandler(unittest.TestCase):
    
    def test_missing_file_triggers_custom_error(self):
        """Tests if a missing CSV file properly triggers the custom DataFormatError."""
        db = DatabaseHandler("sqlite:///:memory:") 
        
        with self.assertRaises(DataFormatError):
            db.load_csv_to_table("this_file_does_not_exist.csv", "dummy_table")

if __name__ == '__main__':
    unittest.main()