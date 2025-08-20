import os
import pandas as pd
from config import get_config
def convert_csv_to_parquet(csv_file_path, parquet_file_path):
    """
    Converts a CSV file to Parquet format with specified transformations.
    """
    # Load the CSV file
    data = pd.read_csv(csv_file_path, header=None)
    # Create lists to hold questions, options, and answer keys
    questions = []
    options = []
    answer_keys = []
    # Iterate over the data
    for i in range(0, len(data), 2):
        question_data = data.iloc[i]
        question = question_data[0]
        answer_options = question_data[1:5].tolist()
        answer_key = question_data[5]
        questions.append(question)
        options.append(answer_options)
        answer_keys.append(answer_key)
    # Create a DataFrame from the lists
    df = pd.DataFrame({
        'question': questions,
        'options': options,
        'answer_key': answer_keys
    })
    # Save the DataFrame as a Parquet file
    df.to_parquet(parquet_file_path, engine='pyarrow')

def process_folder(input_folder, output_folder):
    """
    Processes all CSV files in a folder, converting them to Parquet format.
    """
    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Iterate over all files in the input folder
    for file_name in os.listdir(input_folder):
        if file_name.endswith('.csv'):  # Only process CSV files
            csv_file_path = os.path.join(input_folder, file_name)
            parquet_file_path = os.path.join(output_folder, file_name.replace('.csv', '.parquet'))
            print(f"Converting {csv_file_path} to {parquet_file_path}...")
            convert_csv_to_parquet(csv_file_path, parquet_file_path)
            print(f"Conversion completed: {parquet_file_path}")

# Specify the input folder containing CSV files and the output folder for Parquet files
input_folder = get_config()['input_folder_mmlu']
output_folder = get_config()['output_folder_mmlu']
    
# Process the folder and convert all CSV files to Parquet
process_folder(input_folder, output_folder)

