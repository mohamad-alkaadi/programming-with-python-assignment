"""
Module: data_processor.py
Description: Houses the mathematical processing engines. Inherits architectural states 
             to compute Least-Squares calculations and enforce gatekeeper thresholds.
"""
import numpy as np
import pandas as pd
from custom_exceptions import CalculationError

class BaseDataProcessor:
    """
    Abstract base processor outlining data tracking profiles and workspace attributes.

    This class serves as the foundational parent layer in the data processing 
    inheritance hierarchy. It encapsulates the underlying Pandas DataFrames and 
    establishes shared state dictionaries for tracking chosen mathematical models 
    and their statistical gatekeeper limits.

    Attributes:
        - train_df (pd.DataFrame): Tabular array holding the observed training values.
        - ideal_df (pd.DataFrame): Tabular array containing the 50 reference functions.
        - test_df (pd.DataFrame): Tabular array storing individual test coordinates.
        - chosen_functions (dict): Map linking each training profile column to its 
            best-fitting ideal function name (e.g., {'y1': 'y42'}).
        - max_deviations (dict): Map storing the calculated peak threshold limits 
            allowed for the gatekeeper validation routine.
    """
    def __init__(self, train_df, ideal_df, test_df):
        """
        Initializes the base processor with data matrices and instantiates tracking structures.

        Args:
            - train_df (pd.DataFrame): The structured training dataset containing y1 to y4 curves.
            - ideal_df (pd.DataFrame): The multi-column reference matrix containing y1 to y50 curves.
            - test_df (pd.DataFrame): The scatter point coordinates requiring regression alignment.
        """
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.test_df = test_df
        self.chosen_functions = {} 
        self.max_deviations = {}   

class ModelSelector(BaseDataProcessor):
    """
    Mathematical processing engine executing regression fitting and test data validation.

    This child class inherits from BaseDataProcessor and implements the core pipeline
    math logic. It performs a Least-Squares optimization to find the best 4 fitting 
    ideal curves for the training dataset and enforces the maximum deviation gatekeeper 
    threshold constraint on the incoming test scattered coordinates.
    """
    def find_best_ideal_functions(self):
        """
        Executes a Least-Squares regression analysis to map training sets to ideal curves.

        This method computes the Sum of Squared Residuals (SSR) between each of the 4 
        training profiles and all 50 candidate ideal functions. The closest fitting model 
        is locked into the `chosen_functions` registry, and its peak training absolute deviation 
        multiplied by sqrt(2) is saved as the maximum gatekeeper threshold.

        Raises:
            CalculationError: If vector mathematical arrays are mismatched or an unhandled 
                exception breaks the structural calculation loop.
        """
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
        """
        Validates and maps scattered test data coordinates using the gatekeeper threshold criteria.

        This algorithm iterates over every individual test coordinate row. It computes the absolute 
        residual difference between the test point and each of the 4 previously selected ideal functions. 
        If the minimum deviation fits within the function's individual maximum deviation limit 
        (MaxDev * sqrt(2)), the mapping relationship is successfully logged.

        Returns:
            pd.DataFrame: A structured table containing the valid mapped results, populated 
                with 'x', 'y', 'delta_y' (absolute residual), and 'ideal_func_no'.
        """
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