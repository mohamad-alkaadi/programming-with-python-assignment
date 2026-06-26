"""
Main execution script for the data pipeline.
"""
from database_handler import DatabaseHandler
from data_processor import ModelSelector
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource
from bokeh.palettes import Category10
import pandas as pd

def visualize_results(train_df, ideal_df, test_results, chosen_functions):
    """Generates Bokeh visualizations mapping test points to ideal curves."""
    p = figure(title="Test Data Mapping to Ideal Functions", x_axis_label='X', y_axis_label='Y')
    
    colors = Category10[10]
    for idx, (train_col, ideal_func) in enumerate(chosen_functions.items()):
        p.line(ideal_df['x'], ideal_df[ideal_func], legend_label=f"Ideal: {ideal_func}", color=colors[idx], line_width=2)
    
    if not test_results.empty:
        source = ColumnDataSource(test_results)
        p.scatter('x', 'y', source=source, color="black", size=6, legend_label="Mapped Test Points", alpha=0.6)
        
    show(p)

def main():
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