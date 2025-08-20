import torch
import random
from torch.utils.data import DataLoader
from config import get_config

def print_random_entries(dataloader, num_entries=5):
    """
    Load and print a few random entries from a DataLoader.
    """
    if len(dataloader) == 0:
        print("The DataLoader is empty.")
        return

    all_entries = []
    for batch in dataloader:
        all_entries.extend(batch)
    
    if len(all_entries) == 0:
        print("No valid entries found in the DataLoader.")
        return

    # Print the first entry for debugging
    print("Debugging entry structure:")
    print(all_entries[0])  # Print one entry to see its structure    print(all_entries[0])  # Print one entry to see its structure
    print(type(all_entries[0]))  # Print one entry to see its structure

    return

if __name__ == "__main__":
    # Load the filtered DataLoader
    save_path = get_config()['save_path_mmlu']
    #filtered_test_dataloader = torch.load(save_path)
    
    # Load the filtered dataset and DataLoader configuration
    checkpoint = torch.load(save_path)

    filtered_data = checkpoint['filtered_data']
    batch_size = checkpoint['batch_size']
    shuffle = checkpoint['shuffle']
    num_workers = checkpoint['num_workers']

    # Recreate the DataLoader
    filtered_test_dataloader = DataLoader(
        filtered_data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    # Print a few random entries
    print_random_entries(filtered_test_dataloader)
