import pandas as pd
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from dataset import BilingualDataset
from torch.utils.data import DataLoader
import pyarrow.parquet as pq
import torch
from datetime import datetime

# This function retrieves all sentences from a dataset specific to a language.
def get_all_sentences(ds, lang):
    for sentence in ds['Sentence']:
        yield sentence

# This function either loads an existing tokenizer or creates and trains a new one if it doesn't exist.
def get_or_build_tokenizer(ds, lang, tokenizer_file, load_existing):
    if not tokenizer_file.exists():
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        print("Dataset length for tokenizer. If it is too small, vocabulary size will be too short!: ", len(ds))
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        print(f"Saving Tokenizer for {lang} to {tokenizer_file}")
        #if load_existing == True:
        tokenizer.save(str(tokenizer_file))  # Save tokenizer to file
        print(f"Tokenizer for {lang} saved to {tokenizer_file}")
        print("Tokeniuzer shape",tokenizer.get_vocab_size())
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_file))  # Load tokenizer from file
        print("Tokeniuzer shape",tokenizer.get_vocab_size())
        print(f"Tokenizer for {lang} loaded from {tokenizer_file}")
    return tokenizer

# Loads multiple Parquet files and creates a mapping of rows to their original files.
def prepare_data_access(base_path, file_names):
    line_map = {}
    total_rows = 0
    for file_name in file_names:
        full_path = base_path / file_name
        # Use Parquet metadata to count rows without loading the file
        file_metadata = pq.ParquetFile(full_path).metadata
        num_rows = file_metadata.num_rows
        line_map[file_name] = (total_rows, total_rows + num_rows - 1)
        total_rows += num_rows
    print("in prepare data access", total_rows)
    return line_map, total_rows

# Handles folder-based data access
def prepare_data_access_from_folder(base_path, folder_names):
    line_map = {}
    total_rows = 0
    file_names = []  # To store dynamically found file names
    
    # Ensure folder_names is a list
    if isinstance(folder_names, str):
        folder_names = [folder_names]
    
    # Iterate through each folder
    for folder_name in folder_names:
        folder = Path(base_path) / folder_name
        print("current folder name: ", str(base_path)+folder_name)
        print("current path",folder)
        if not folder.exists():
                print(f"Error: Folder {folder} does not exist.")
                continue
        # Get all parquet files in the folder
        parquet_files = list(folder.rglob("*.parquet"))
        #print(len(parquet_files))
        for parquet_file in parquet_files:
            # Use Parquet metadata to count rows without loading the file
            file_metadata = pq.ParquetFile(parquet_file).metadata
            num_rows = file_metadata.num_rows
            file_name = parquet_file.relative_to(base_path).as_posix()  # Get the file path relative to base_path
            #print(file_name)
            # Map the file to its row range
            #HERE THE GLOBAL INDICES AND LOCAL INDICES ARE MAPPED
            line_map[file_name] = (total_rows, total_rows + num_rows - 1)
            total_rows += num_rows
            
            # Append the relative path of the file to file_names
            file_names.append(file_name)
    
    print("Total rows across all files:", total_rows)
    return line_map, total_rows, file_names

# Generates indices for dataset based on total data, desired usage percentage, and weighted selection.
def weighted_random_selection(line_map, file_weights, num_samples,total_rows,line_selection, config):

    # Step 1: Create the range of numbers
    #Indice! 0 or 1!?
    numbers = torch.arange(0, total_rows)

    # Step 2: Define the weights
    weights = torch.ones_like(numbers, dtype=float)  # Default weight is 1

    # Apply weights based on the line_map and config
    for file_name, weight in config['file_weights'].items():
        if file_name in line_map:
            start, end = line_map[file_name]
            weights[start:end + 1] *= weight

    # Step 3: Normalize the weights to create a probability distribution
    probabilities = weights / torch.sum(weights)
    #print("porb type",type(probabilities))

    # Step 4: Calculate num_samples as a percentage of the total length
    percentage = config['use_percentage']
    print("percentage", percentage)
    num_samples = int((percentage / 100) * total_rows)
    print("num samples",num_samples)

    # Step 5: Sample from this distribution
    #sampled_numbers = torch.multinomial(probabilities, num_samples, replacement=False)

    # Step 5: Sample from this distribution using numpy instead of torch
    sampled_numbers = np.random.choice(numbers, size=num_samples, replace=False, p=probabilities)

    # Step 6: Filter out even or odd lines in blocks where that is necessary (for instance, for MMLU)
    filtered_numbers = []
    for number in sampled_numbers:
        for file_name, (start, end) in line_map.items():
            # .item() method extracts the value from this single-element tensor
            # -1 for index adjustment. Line map uses 0-number, sampled_numbers use 1 to number
            #if start <= number.item() - 1 <= end:
            if start <= number <= end:
                selection_type = line_selection.get(file_name)
                if (selection_type == 'even' and number.item() % 2 == 0) or (selection_type == 'odd' and number.item() % 2 != 0) or not selection_type:
                    filtered_numbers.append(number)
                break
    #print("filtered num", len(filtered_numbers))
    return filtered_numbers


# Main function to generate datasets. It sets up data loaders and tokenizers, and handles data splitting.
def get_ds_multiple_sources(config, load_existing = True):
    print(f"{datetime.now().strftime('%H:%M:%S')}: Starting get ds.")
    base_path = Path(config['base_path'])
    #file_names = config['data_sources']
    folder_names = config['data_folders']
    line_selection = config['line_selection']
    file_weights = config['file_weights']
    num_samples = config['use_percentage'] # This should be updated if meant to represent percentage
    
    # Directory for saving/loading DataLoaders and Tokenizers
    dataloader_save_path = Path(config['dataloader_save_path'])
    dataloader_save_path.mkdir(parents=True, exist_ok=True)
    
    train_dataloader_file = dataloader_save_path / 'train_dataloader.pth'
    val_dataloader_file = dataloader_save_path / 'val_dataloader.pth'
    tokenizer_src_file = dataloader_save_path / 'tokenizer_src.json'
    tokenizer_tgt_file = dataloader_save_path / 'tokenizer_tgt.json'

    # Check if saved DataLoaders and tokenizers exist
    if load_existing == True and train_dataloader_file.exists() and val_dataloader_file.exists() and tokenizer_src_file.exists() and tokenizer_tgt_file.exists():
        print("Loading DataLoaders from saved files...")
        #print(train_dataloader_file)
        train_dataloader = torch.load(train_dataloader_file)
        val_dataloader = torch.load(val_dataloader_file)

        #tokenizer_src = torch.load(tokenizer_src_file)
        tokenizer_src = Tokenizer.from_file(str(tokenizer_src_file))
        #tokenizer_tgt = torch.load(tokenizer_tgt_file)
        tokenizer_tgt = Tokenizer.from_file(str(tokenizer_tgt_file))

        return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt
    
    print("Creating Dataloaders")
    #line_map, total_rows = prepare_data_access(base_path, file_names)
    # If DataLoaders don't exist, build them from scratch
    line_map, total_rows, file_names = prepare_data_access_from_folder(base_path, folder_names)
    selected_indices = weighted_random_selection(line_map, file_weights, num_samples, total_rows, line_selection, config)
    
    # Set display options to show full text
    # Necessary or str get cut off !!!
    pd.set_option('display.max_colwidth', None)
    # Pre-map selected indices to corresponding files in a dictionary to reduce redundant lookups
    file_indices_map = {file_name: [] for file_name in file_names}

    # Step 1: Efficiently map each selected global index to the correct file and local index
    for idx in selected_indices:
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Processing indices")

        for file_name, (start_idx, end_idx) in line_map.items():
            if start_idx <= idx <= end_idx:
                # Append the local index (global index - file start index) to the correct file
                file_indices_map[file_name].append(idx - start_idx)
                break  # Stop once we find the file

    # Process data based on the pre-mapped indices
    df_list = []
    for file_name in file_names:
        full_path = base_path / file_name  # Construct the full path for the current file
        
        # Get the pre-filtered local indices for this file
        local_indices = file_indices_map[file_name]
        
        if local_indices:  # Check if there are any indices for the current file
            # Load the Parquet file and convert it to a pandas DataFrame
            table = pq.read_table(full_path).to_pandas()


            # Check if the dataset has more than one column
            if len(table.columns) > 1:
                # Separate the last column Assume the last column is the 'Answer'
                last_column = table.iloc[local_indices, -1]  # Assuming the last column contains the answer
                # Concatenate all columns except the last one into a single column                
                df_first_part = table.iloc[local_indices, :-1].apply(lambda row: ' '.join(row.dropna().astype(str)), axis=1)
                # Create the transformed DataFrame
                df_filtered = pd.DataFrame({
                    'Sentence': df_first_part,
                    'Answer': last_column.astype(str)
                })
            else:
                # If there's only one column, treat the next line as the 'Answer'
                src_text_list = []
                tgt_text_list = []
                for index in local_indices:
                    # check if target is within bounds of pd file. if src_index is alst entry, +1 would be an error
                    #print("index",type(index.item()))
                    if index < len(table) -1:
                        tgt_text = table.iloc[index + 1].values[0]
                    else:
                        tgt_text = 'End of text'
                    #print(index.item(),len(df_filtered))
                    src_text = table.iloc[index].values[0]
                    src_text_list.append(str(src_text))
                    tgt_text_list.append(str(tgt_text))

                # Create the DataFrame
                df_filtered = pd.DataFrame({
                    'Sentence': src_text_list,
                    'Answer': tgt_text_list
                })
            # Append the filtered DataFrame to the list of DataFrames
            df_list.append(df_filtered)

    # Concatenate all the DataFrames into a single DataFrame
    ds_raw = pd.concat(df_list, ignore_index=True)

    #print(config)
    parquet_path = config['parquet_path']    
    # Remove the old parquet file if it exists
    if Path(parquet_path).exists():
        Path(parquet_path).unlink()
    ds_raw.to_parquet(parquet_path, engine='pyarrow')
    print("Parquet file saved:", parquet_path)

    # Build or load tokenizers
    tokenizer_src = get_or_build_tokenizer(ds_raw, 'Sentence',tokenizer_src_file, load_existing)
    tokenizer_tgt = get_or_build_tokenizer(ds_raw, 'Sentence',tokenizer_tgt_file, load_existing)


    # Keep 90% for training, 10% for validation
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size

    # Generate random starting indices for training and validation sets
    indices = list(range(len(ds_raw)))
    np.random.shuffle(indices)

    train_indices = indices[:train_ds_size]
    val_indices = indices[train_ds_size:]

    #print("train_indices",len(train_indices))
    #print("val_indices",len(val_indices))

    # Create datasets
    train_ds = BilingualDataset(ds_raw, train_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])
    val_ds = BilingualDataset(ds_raw, val_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])

    # Create DataLoaders
    #train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=False, pin_memory=True)
    #val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, pin_memory=True)
    
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, pin_memory=True, drop_last=True,     num_workers=6,prefetch_factor=16)
    val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=True, pin_memory=True, drop_last=True,    num_workers=6,prefetch_factor=16)

    # Save the DataLoaders
    if load_existing == True:
        torch.save(train_dataloader, train_dataloader_file)
        torch.save(val_dataloader, val_dataloader_file)
    print(f"DataLoaders saved to {dataloader_save_path}")

    print(f"{datetime.now().strftime('%H:%M:%S')}: Ending get ds")
    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

# Configuration example
"""config = {
    'base_path': 'pathUni/Masterarbeit/',
    'data_sources': ['MMLU/data/dev/anatomy_dev.parquet', 'MMLU/data/dev/astronomy_dev.parquet'
                     , 'parquet_test_data/CC-MAIN-20240412101354-20240412131354-00000.parquet'],
    'line_selection': {
        'anatomy_dev.parquet': 'even',
        'astronomy_dev.parquet': 'odd'
    },
    'file_weights': {
        'anatomy_dev.parquet': 2,  # Weight this file twice as heavily
        'astronomy_dev.parquet': 1
    },
    'tokenizer_file': 'tokenizer_{0}.json',
    'max_sequence_length': 128,
    'batch_size': 16,
    'use_percentage': 20,
}"""

#train_loader, val_loader, tokenizer_src, tokenizer_tgt, selected_indices, line_map = get_ds_multiple_sources(config)
#from config import get_config
#train_loader, val_loader, tokenizer_src, tokenizer_tgt = get_ds_multiple_sources(get_config())
