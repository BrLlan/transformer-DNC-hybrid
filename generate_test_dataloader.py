import torch
from torch.utils.data import DataLoader
from config import get_config

def find_overlapping_data(train_dataloader, test_dataloader):
    """
    Find overlapping data between two dataloaders and return overlapping keys.
    """
    def get_data_content(dataloader):
        """
        Extracts meaningful content from a dataloader for comparison.
        """
        data_content = {}
        for batch in dataloader:
            for i in range(len(batch["src_text"])):
                src_text = batch["src_text"][i]
                tgt_text = batch["tgt_text"][i]
                content = {'src_text': src_text, 'tgt_text': tgt_text}
                content_hash = str(content)
                data_content[content_hash] = content
        return data_content

    train_data_content = get_data_content(train_dataloader)
    test_data_content = get_data_content(test_dataloader)

    train_keys = set(train_data_content.keys())
    test_keys = set(test_data_content.keys())
    overlapping_keys = train_keys.intersection(test_keys)

    print(f"Found {len(overlapping_keys)} overlapping data points.")
    return overlapping_keys


def filter_test_dataset(test_dataset, overlapping_keys):
    """
    Filters the test dataset to exclude overlapping data.
    """
    filtered_data = []
    for data_point in test_dataset:
        # Debugging: Check the structure of data_point
        if not isinstance(data_point, dict):
            print(f"Unexpected data point structure: {type(data_point)}. Expected a dictionary.")
            continue

        # Hash the source and target text for filtering
        content_hash = str({'src_text': data_point['src_text'], 'tgt_text': data_point['tgt_text']})

        # Exclude overlapping entries
        if content_hash not in overlapping_keys:
            filtered_data.append(data_point)

    return filtered_data

def debug_filtered_data(filtered_data):
    """
    Debug the structure of the filtered dataset.
    """
    if len(filtered_data) == 0:
        print("Filtered dataset is empty.")
        return

    print(f"Filtered dataset size: {len(filtered_data)}")
    print("Sample data point structure:")
    print(filtered_data[0])  # Print the structure of the first data point

def create_filtered_dataloader(original_dataloader, overlapping_keys):
    """
    Creates a new DataLoader with overlapping data filtered out.
    """
    # Filter the dataset
    filtered_data = filter_test_dataset(original_dataloader.dataset, overlapping_keys)

    # Debugging: Check the filtered data
    debug_filtered_data(filtered_data)

    print(f"Original test dataset size: {len(original_dataloader.dataset)}")
    print(f"Filtered test dataset size: {len(filtered_data)}")

    # Create a new DataLoader using the filtered data
    filtered_dataloader = DataLoader(
        filtered_data,
        batch_size=original_dataloader.batch_size,
        shuffle=False,
        num_workers=original_dataloader.num_workers
    )

    return filtered_dataloader,filtered_data


if __name__ == "__main__":
    # Load existing dataloaders (replace with actual paths or loading logic)
    train_dataloader = torch.load(get_config()['train_dataloader'])
    test_dataloader = torch.load(get_config()['test_dataloader'])
    # Find overlapping data
    overlapping_keys = find_overlapping_data(train_dataloader, test_dataloader)

    # Create the filtered test dataloader
    filtered_test_dataloader,filtered_data = create_filtered_dataloader(test_dataloader, overlapping_keys)
    for batch in filtered_test_dataloader:
        print("Structure of a batch before saving:")
        print(batch)
        break  # Only inspect the first batch
    # Save the filtered DataLoader
    save_path = get_config()['save_path_mmlu']
    torch.save(filtered_test_dataloader, save_path)
    torch.save({
    'filtered_data': filtered_data,
    'batch_size': test_dataloader.batch_size,
    'shuffle': False,  # Ensure deterministic order
    'num_workers': test_dataloader.num_workers
    }, save_path)
    print(f"Filtered test dataloader saved to {save_path}")
