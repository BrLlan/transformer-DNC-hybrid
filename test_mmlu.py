from datasets import load_from_disk
import pandas as pd
import os
from config import get_config

def convert_all_subjects_to_csv_no_headers(dataset_path, output_folder):
    """
    Converts all splits of the dataset into subject-specific CSV files with
    each subject's questions and answers, without column headers.

    Args:
        dataset_path (str): Path to the folder containing the Arrow dataset.
        output_folder (str): Path to the folder where the CSV files will be saved.
    """
    # Load the dataset
    dataset = load_from_disk(dataset_path)
    print("Dataset loaded successfully!")
    
    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Process each split
    for split_name, split_data in dataset.items():
        # Convert the split to a pandas DataFrame
        df = split_data.to_pandas()

        # Get unique subjects
        unique_subjects = df['subject'].unique()
        print(f"Processing split '{split_name}' with {len(unique_subjects)} unique subjects.")

        # Create a CSV for each subject
        for subject in unique_subjects:
            # Filter rows for the current subject
            subject_df = df[df['subject'] == subject]

            # Format the data without column headers
            formatted_data = []
            for _, row in subject_df.iterrows():
                formatted_row = [
                    row['question'],
                    *row['choices'],
                    row['answer']
                ]
                formatted_data.append(formatted_row)

            # Create a DataFrame with no headers
            formatted_df = pd.DataFrame(formatted_data)

            # Define the output CSV path
            subject_csv_path = os.path.join(output_folder, f"{split_name}_{subject}.csv")
            print(f"Saving subject '{subject}' from split '{split_name}' to {subject_csv_path}...")

            # Save the DataFrame as a CSV file without column names
            formatted_df.to_csv(subject_csv_path, index=False, header=False)
            print(f"Saved {len(formatted_df)} rows for subject '{subject}'.")

# Path to the Arrow dataset and the output folder
arrow_dataset_path = get_config()["arrow_dataset_path"]
output_csv_folder = get_config()["output_csv_folder"]  # Folder to save the subject-based CSV files

# Convert all splits to subject-specific CSV files
convert_all_subjects_to_csv_no_headers(arrow_dataset_path, output_csv_folder)
