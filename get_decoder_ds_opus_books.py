import pandas as pd
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import DataLoader, random_split
import torch
from datetime import datetime
from datasets import load_dataset

class DecoderDataset(torch.utils.data.Dataset):
    def __init__(self, ds, indices, tokenizer, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.ds = ds
        self.indices = indices
        self.tokenizer = tokenizer
        self.sos_token = tokenizer.token_to_id("[SOS]")
        self.eos_token = tokenizer.token_to_id("[EOS]")
        self.pad_token = tokenizer.token_to_id("[PAD]")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # Access data from the DataFrame using indices, assuming Sentence and Answer fields
        src_text = self.ds.iloc[self.indices[idx]]['Sentence']
        tgt_text = self.ds.iloc[self.indices[idx]]['Answer']

        # Concatenate src and tgt with [EOS]
        combined_text = src_text + " [EOS] " + tgt_text
        #combined_text = src_text + tgt_text
        tokens = self.tokenizer.encode(combined_text).ids

        # Truncate or pad tokens
        if len(tokens) > self.seq_len - 1:
            tokens = tokens[:self.seq_len - 1]
        num_padding_tokens = self.seq_len - len(tokens) - 1  # For [SOS]

        # Prepare input and labels
        input_tokens = [self.sos_token] + tokens + [self.pad_token] * num_padding_tokens
        labels = tokens + [self.pad_token] * (num_padding_tokens + 1)  # Shifted labels

        input_tensor = torch.tensor(input_tokens, dtype=torch.int64)
        label_tensor = torch.tensor(labels, dtype=torch.int64)

        # Attention mask
        attention_mask = (input_tensor != self.pad_token).unsqueeze(0).int() & causal_mask(self.seq_len)

        return {
            "input_ids": input_tensor,
            "attention_mask": attention_mask,
            "labels": label_tensor,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

def causal_mask(size):
    return torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int) == 0

# Function to build or load tokenizer
def get_or_build_tokenizer(ds, column, tokenizer_file):
    tokenizer_path = Path(tokenizer_file)
    if not tokenizer_path.exists():
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        print(f"Building tokenizer from column '{column}'...")
        tokenizer.train_from_iterator(ds[column].values, trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        print(f"Tokenizer saved to {tokenizer_path}")
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        print(f"Tokenizer loaded from {tokenizer_path}")
    return tokenizer

# Main function to generate datasets
def get_ds_opus_books(config):
    print(f"{datetime.now().strftime('%H:%M:%S')}: Loading opus_books dataset...")
    ds_raw = load_dataset('opus_books', f"{config['lang_src']}-{config['lang_tgt']}", split='train')

    # Convert the dataset into a DataFrame with Sentence and Answer fields
    df = pd.DataFrame({
        'Sentence': [item['translation'][config['lang_src']] for item in ds_raw],
        'Answer': [item['translation'][config['lang_tgt']] for item in ds_raw]
    })

    # Save the DataFrame as a Parquet file if required
    parquet_path = Path(config['parquet_path'])
    # Remove the old Parquet file if it exists
    if parquet_path.exists():
        parquet_path.unlink()
    df.to_parquet(parquet_path, engine='pyarrow')
    print(f"Parquet file saved at {parquet_path}")

    # Build or load the tokenizer
    tokenizer_file = Path(config['dataloader_save_path']) / "tokenizer_decoder.json"
    tokenizer = get_or_build_tokenizer(df, 'Sentence', tokenizer_file)

    # Split into training and validation sets
    train_size = int(0.9 * len(df))
    val_size = len(df) - train_size
    indices = list(range(len(df)))
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # Create DecoderDataset instances
    train_ds = DecoderDataset(df, train_indices, tokenizer, config['max_sequence_length'])
    val_ds = DecoderDataset(df, val_indices, tokenizer, config['max_sequence_length'])

    # DataLoader creation
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, pin_memory=True, drop_last=True)
    val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, pin_memory=True, drop_last=True)
    
    """for batch in train_dataloader:
        print("encoder_input shape:", batch['encoder_input'].shape)
        print("decoder_input shape:", batch['decoder_input'].shape)
        print("label shape:", batch['label'].shape)
        break  # Only check the first batch for now"""
    # Save DataLoaders and Tokenizers
    dataloader_save_path = Path(config['dataloader_save_path'])
    dataloader_save_path.mkdir(parents=True, exist_ok=True)
    train_dataloader_file = dataloader_save_path / 'train_dataloader.pth'
    val_dataloader_file = dataloader_save_path / 'val_dataloader.pth'

    print(f"{datetime.now().strftime('%H:%M:%S')}: Datasets and DataLoaders created successfully.")
    return train_dataloader, val_dataloader, tokenizer

# Example configuration
"""if __name__ == "__main__":
    config = {
        'parquet_path': 'path/to/opus_books.parquet',
        'dataloader_save_path': 'path/to/save/dataloaders',
        'lang_src': 'en',     # Source language
        'lang_tgt': 'de',     # Target language
        'max_sequence_length': 128,
        'batch_size': 32,
    }

    train_loader, val_loader, tokenizer = get_ds_opus_books(config)
    print("DataLoaders created successfully.")"""
