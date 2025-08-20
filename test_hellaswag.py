import os
import pandas as pd
from datasets import load_dataset
from config import get_config

def download_and_save_hellaswag(output_dir):
    # Step 1: Load the dataset
    dataset = load_dataset("hellaswag", split="train")  # Replace "train" with "validation" or "test" as needed

    # Convert to a Pandas DataFrame for processing
    df = pd.DataFrame(dataset)

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Step 2: Group the dataset by activity_label
    grouped = df.groupby('activity_label')

    # Step 3: Process each activity label
    for activity, group in grouped:
        # Create a DataFrame with the desired structure
        activity_df = pd.DataFrame()

        # Add the full question (`ctx`) as the first column
        activity_df['question'] = group['ctx']

        # Add the possible answers (`endings`) as separate columns
        endings = group['endings'].apply(list)  # Ensure endings are in list format
        for i in range(len(endings.iloc[0])):  # Assume all rows have the same number of endings
            activity_df[f'answer_{i+1}'] = endings.apply(lambda x: x[i])

        # Add the label column
        activity_df['label'] = group['label']

        # Save to a CSV file named after the activity label
        filename = f"{activity.replace(' ', '_')}.csv"
        activity_df.to_csv(os.path.join(output_dir, filename), index=False, header=False)

    print(f"CSV files saved to {output_dir}")

# Example usage
output_dir = get_config()['save_path_hellaswag']
download_and_save_hellaswag(output_dir)
