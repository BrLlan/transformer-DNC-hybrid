import copy
import warnings
import os
import pandas as pd
from model import build_transformer
from validation import run_validation
from get_ds_multiple_sources import get_ds_multiple_sources
from utils import greedy_decode
from config import get_config
from pathlib import Path

def compare_models(train_functions, config):
    """
    Train multiple models with the same configuration and compare their performance.

    Args:
        train_functions (list): List of train functions to call.
        config (dict): Configuration dictionary with hyperparameters, data paths, and other settings.

    Returns:
        results (dict): Dictionary containing results for each model.
    """
    results = {}
    
    # Ensure all models get the exact same data split
    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds_multiple_sources(config)
    config['train_dataloader'] = train_dataloader
    config['val_dataloader'] = val_dataloader
    config['tokenizer_src'] = tokenizer_src
    config['tokenizer_tgt'] = tokenizer_tgt

    #print("config:",config)

    #Load all aprquet files
    """
    Updates the 'data_sources' entry in the config dictionary with all Parquet files found in the specified folders.

    Parameters:
    - config (dict): The configuration dictionary to be updated.
    - folder_paths (list of str): A list of paths to the folders containing Parquet files.

    Returns:
    - dict: The updated configuration dictionary.
    """

    folder_paths = config['data_folder_paths']

    all_parquet_files = []

    for folder_path in folder_paths:
        # Ensure folder_path is a Path object
        folder_path = Path(folder_path)
        
        # Check if the folder exists
        if not folder_path.exists() or not folder_path.is_dir():
            raise ValueError(f"Provided folder path '{folder_path}' does not exist or is not a directory.")
        
        # Find all Parquet files in the folder
        parquet_files = list(folder_path.glob("*.parquet"))
        
        # Convert Path objects to strings and add to the main list
        all_parquet_files.extend([str(file) for file in parquet_files])
    
    print("perquet files", all_parquet_files)

    # Update the 'data_sources' entry in the config dictionary
    if 'data_sources' in config:
        config['data_sources'] = all_parquet_files
    else:
        raise KeyError("'data_sources' key not found in the config dictionary.")
    
    # Open log file
    log_file = 'training_log.txt'
    with open(log_file, 'w') as log:
        log.write('Training log\n')
    
    for idx, train_fn in enumerate(train_functions):
        # Copy the config to avoid modifying the original
        config_copy = copy.deepcopy(config)
        
        # Set a unique experiment name or identifier
        config_copy['experiment_name'] = f"experiment_{idx + 1}"
        
        # Train the model
        train_fn(config_copy)
        
        # Log the completion of the training run
        with open(log_file, 'a') as log:
            log.write(f"Completed training run for {config_copy['experiment_name']}\n")
 
    return results

def main():
    # Import the train functions from external sources
    #from train_functions.train_model_1 import train_model as train_model_1
    from train import run_train
    # Define the list of train functions
    train_functions = [run_train, run_train]

    # Load the configuration
    config = get_config()

    # Call compare_models with the train functions and configuration
    results = compare_models(train_functions, config)

    # Print or save the results
    for experiment_name, result in results.items():
        print(f"Results for {experiment_name}:")
        print(result)

if __name__ == "__main__":
    main()
