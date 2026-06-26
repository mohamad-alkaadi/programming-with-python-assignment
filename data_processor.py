"""
Mathematical processing and mapping logic.
"""
import numpy as np
import pandas as pd
from custom_exceptions import CalculationError

class BaseDataProcessor:
    """Parent class for processing numerical datasets."""
    def __init__(self, train_df, ideal_df, test_df):
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.test_df = test_df
        self.chosen_functions = {} 
        self.max_deviations = {}   

class ModelSelector(BaseDataProcessor):
    """Specialized class inheriting from BaseDataProcessor to map and test functions."""
    
    def find_best_ideal_functions(self):
        """Uses Least-Squares to find the best 4 ideal functions."""
        try:
            train_cols = [col for col in self.train_df.columns if col != 'x']
            ideal_cols = [col for col in self.ideal_df.columns if col != 'x']
            
            for t_col in train_cols:
                lowest_ssr = float('inf')
                best_ideal = None
                max_dev = 0
                
                for i_col in ideal_cols:
                    deviations = self.train_df[t_col] - self.ideal_df[i_col]
                    ssr = (deviations ** 2).sum()
                    
                    if ssr < lowest_ssr:
                        lowest_ssr = ssr
                        best_ideal = i_col
                        max_dev = deviations.abs().max()
                        
                self.chosen_functions[t_col] = best_ideal
                self.max_deviations[best_ideal] = max_dev * np.sqrt(2)
                
        except Exception as e:
            raise CalculationError(f"Error computing Least-Squares: {e}")
            
    def evaluate_test_data(self):
        """Evaluates test points against the chosen functions and maps them."""
        mapped_results = []
        
        for _, row in self.test_df.iterrows():
            x_val, y_val = row['x'], row['y']
            best_match = None
            smallest_dev = float('inf')
            
            for train_col, ideal_func in self.chosen_functions.items():
                ideal_row = self.ideal_df[self.ideal_df['x'] == x_val]
                if ideal_row.empty:
                    continue
                ideal_y = ideal_row.iloc[0][ideal_func]
                
                actual_dev = abs(y_val - ideal_y)
                threshold = self.max_deviations[ideal_func]
                
                if actual_dev <= threshold:
                    if actual_dev < smallest_dev:
                        smallest_dev = actual_dev
                        best_match = ideal_func
                        
            if best_match:
                mapped_results.append({
                    'x': x_val, 
                    'y': y_val, 
                    'delta_y': smallest_dev, 
                    'ideal_func_no': best_match
                })
                
        return pd.DataFrame(mapped_results)