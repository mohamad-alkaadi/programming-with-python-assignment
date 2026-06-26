"""
Module: main.py
Description: The primary execution coordinator and runtime engine. Triggers database migrations, 
             computes regression allocations, and deploys interactive Bokeh graphics.
"""
from database_handler import DatabaseHandler
from data_processor import ModelSelector
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource
from bokeh.palettes import Category10
import pandas as pd

def visualize_results(train_df, ideal_df, test_results, chosen_functions):
    """
    Generates interactive web-based visualizations mapping test points to ideal curves.

    This function utilizes the Bokeh data visualization engine to construct a dual-layer
    coordinate canvas. It renders continuous regression lines representing the top four 
    mathematically selected ideal functions and overlays a scatter plot layer of all 
    successfully mapped test data coordinates.

    Args:
        - train_df (pd.DataFrame): Tabular array holding the baseline training variables.
        - ideal_df (pd.DataFrame): Tabular reference matrix containing coordinates for all 
            fifty candidate functions.
        - test_results (pd.DataFrame): Tabular matrix containing successfully matched test rows, 
            populated with 'x', 'y', 'delta_y', and 'ideal_func_no' attributes.
        - chosen_functions (dict): Structural dictionary mapping each target training experiment 
            to its chosen ideal reference curve (e.g., {'y1': 'y12', 'y2': 'y42', ...}).

    Returns:
        None: The function directly compiles the plot and launches an automated webpage 
            session via Bokeh's native `show()` routine.
    """
    p = figure(title="Test Data Mapping to Ideal Functions", x_axis_label='X', y_axis_label='Y')
    
    colors = Category10[10]
    for idx, (train_col, ideal_func) in enumerate(chosen_functions.items()):
        p.line(ideal_df['x'], ideal_df[ideal_func], legend_label=f"Ideal: {ideal_func}", color=colors[idx], line_width=2)
    
    if not test_results.empty:
        source = ColumnDataSource(test_results)
        p.scatter('x', 'y', source=source, color="black", size=6, legend_label="Mapped Test Points", alpha=0.6)
        
    show(p)

def main():
    """
    Orchestrates the end-to-end execution of the data analysis pipeline.

    This function serves as the central entry point for the application. It coordinates 
    the complete data lifecycle: initializing the SQLite database, orchestrating 
    CSV data ingestion, executing the Least-Squares mathematical model selection, 
    performing test point validation against chosen ideal functions, persisting 
    the mapping results, and launching the interactive Bokeh visualization suite.

    Execution Flow:
        1. Initializes the DatabaseHandler to establish persistent storage.
        2. Migrates raw CSV datasets (training and ideal functions) into SQL tables.
        3. Invokes the ModelSelector to execute regression analysis.
        4. Validates test points against the gatekeeper threshold criteria.
        5. Archives the final mapping results back to the database.
        6. Compiles and renders the Bokeh interactive dashboard.
    """
    # 1. Initialize DB
    db = DatabaseHandler()
    
    # 2. Load Data (Assumes CSVs are in a folder named 'data')
    train_df = db.load_csv_to_table('data/train.csv', 'training_data')
    ideal_df = db.load_csv_to_table('data/ideal.csv', 'ideal_functions')
    test_df = pd.read_csv('data/test.csv') 
    
    # 3. Process Math
    processor = ModelSelector(train_df, ideal_df, test_df)
    processor.find_best_ideal_functions()
    
    # 4. Map Test Data
    mapped_df = processor.evaluate_test_data()
    
    # 5. Save Results to Database
    mapped_df.to_sql('test_mapping', con=db.engine, if_exists='replace', index=False)
    
    # 6. Visualize
    visualize_results(train_df, ideal_df, mapped_df, processor.chosen_functions)

if __name__ == "__main__":
    main()