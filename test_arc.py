from datasets import load_dataset
import os
import csv  # Use the CSV module for proper handling
from config import get_config

# Load ARC2 dataset
dataset = load_dataset("ai2_arc", "ARC-Challenge")  # Replace "ARC-Challenge" with "ARC-Easy" for the Easy set

# Function to save a CSV for each label
def save_as_csv(dataset, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "validation", "test"]:
        if split in dataset:
            data = dataset[split]
            rows = []

            for example in data:
                # Extract question and choices
                question = example["question"]
                choices = example["choices"]["text"]
                label_index = example["answerKey"]  # The correct answer key (e.g., "A")

                # Convert label to index
                try:
                    label = example["choices"]["label"].index(label_index)
                except ValueError:
                    label = None  # Handle cases where label is missing or incorrect

                # Ensure we have exactly 4 choices; fill missing choices with empty strings
                choices = choices + [""] * (4 - len(choices))

                # Create row: question + choices (A, B, C, D) + label index
                row = [question] + choices + ([label] if label is not None else [""])
                rows.append(row)

            # Write CSV without headers
            output_path = os.path.join(output_dir, f"{split}.csv")
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)  # Ensure proper quoting
                for row in rows:
                    writer.writerow(row)  # Write each row
            print(f"Saved {split} split to {output_path}")

# Convert and save
save_as_csv(dataset, get_config()['ARC_path'])
