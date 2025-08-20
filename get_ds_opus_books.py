import pandas as pd
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import DataLoader
import torch
from datetime import datetime
from datasets import load_dataset
import pyarrow.parquet as pq
import math

# Define your BilingualDataset class here if not already defined
class BilingualDataset(torch.utils.data.Dataset):
    def __init__(self, ds, indices, tokenizer_src, tokenizer_tgt, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.ds = ds
        self.indices = indices
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        # Convert tokens to numbers
        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):
        return len(self.indices)

    
    
    def __getitem__(self, idx):
        src_index = self.indices[idx]
        src_text = self.ds.iloc[src_index]['Sentence']
        tgt_text = self.ds.iloc[src_index]['Answer']

        # Tokenize the texts
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # Ensure the sequences are not longer than seq_len
        if len(enc_input_tokens) > self.seq_len - 2:
            enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
        if len(dec_input_tokens) > self.seq_len - 1:
            dec_input_tokens = dec_input_tokens[:self.seq_len - 1]

        # Calculate padding
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2  # For SOS and EOS
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1  # For SOS

        # Build encoder input
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64),
        ], dim=0)

        #Build decoder input
        decoder_input = torch.cat([
            self.sos_token,
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
        ], dim=0)

        # Build label
        label = torch.cat([
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
        ], dim=0)


        # Ensure tensors are of correct size
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        # Build masks
        encoder_mask = (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(1).int()

        # Decoder padding mask
        decoder_pad_mask = (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(1).int()  # Shape: (1, 1, seq_len)

        # Causal mask
        seq_len = decoder_input.size(0)
        causal_mask_tensor = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))  # Shape: (seq_len, seq_len)

        # Combine masks
        decoder_mask = decoder_pad_mask & causal_mask_tensor.unsqueeze(0)  # Shape: (1, seq_len, seq_len)

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0

# Function to get all sentences for tokenizer training
def get_all_sentences(ds, lang):
    for sentence in ds[lang]:
        yield sentence

# Function to build or load tokenizer
def get_or_build_tokenizer(ds, lang, tokenizer_file):
    tokenizer_path = Path(tokenizer_file)
    if not tokenizer_path.exists():
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        print(f"Building tokenizer for {lang} language...")
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        print(f"Tokenizer saved to {tokenizer_path}")
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        print(f"Tokenizer for {lang} loaded from {tokenizer_path}")
    return tokenizer

# Main function to generate datasets
def get_ds_opus_books(config):
    print(f"{datetime.now().strftime('%H:%M:%S')}: Starting get_ds_opus_books.")

    # Load the opus_books dataset
    print("Loading opus_books dataset...")
    ds_raw = load_dataset('opus_books', f"{config['lang_src']}-{config['lang_tgt']}", split='train')

    # Convert the dataset into a DataFrame
    df = pd.DataFrame({
        'Sentence': [item['translation'][config['lang_src']] for item in ds_raw],
        'Answer': [item['translation'][config['lang_tgt']] for item in ds_raw]
    })

    # Save the DataFrame as a Parquet file
    parquet_path = Path(config['parquet_path'])
    # Remove the old Parquet file if it exists
    if parquet_path.exists():
        parquet_path.unlink()
    df.to_parquet(parquet_path, engine='pyarrow')
    print(f"Parquet file saved at {parquet_path}")

    # Build or load tokenizers
    #tokenizer_src_file = Path(config['dataloader_save_path']) / f"tokenizer_{config['lang_src']}.json"
    #tokenizer_tgt_file = Path(config['dataloader_save_path']) / f"tokenizer_{config['lang_tgt']}.json"
    tokenizer_src_file = Path(config['dataloader_save_path']) / f"tokenizer_src.json"
    tokenizer_tgt_file = Path(config['dataloader_save_path']) / f"tokenizer_tgt.json"
    tokenizer_src = get_or_build_tokenizer(df, 'Sentence', tokenizer_src_file)
    tokenizer_tgt = get_or_build_tokenizer(df, 'Answer', tokenizer_tgt_file)


    # Keep 90% for training, 10% for validation
    total_size = len(df)
    percentage = config['use_percentage']
    num_samples = int((percentage / 100) * total_size)
    print("num samples",num_samples)
    train_size = int(0.9 * num_samples)
    val_size = num_samples - train_size
    print("val_size",val_size)

    # Generate random indices for training and validation sets
    indices = list(range(total_size))
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # Create datasets
    train_ds = BilingualDataset(df, train_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])
    val_ds = BilingualDataset(df, val_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])

    # Create DataLoaders
    #train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, pin_memory=True)
    #val_dataloader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, pin_memory=True)
    
    # Create DataLoaders with , drop_last=True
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

    torch.save(train_dataloader, train_dataloader_file)
    torch.save(val_dataloader, val_dataloader_file)
    print(f"DataLoaders saved to {dataloader_save_path}")

    print("Source vocabulary size:", tokenizer_src.get_vocab_size())
    print("Target vocabulary size:", tokenizer_tgt.get_vocab_size())
    print(f"{datetime.now().strftime('%H:%M:%S')}: Ending get_ds_opus_books.")
    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

"""# Example configuration
config = {
    'base_path': 'path/to/your',                # Base path for data
    'parquet_path': 'path/to/your/opus_books.parquet',
    'dataloader_save_path': 'path/to/save/dataloaders',
    'lang_src': 'en',                           # Source language
    'lang_tgt': 'de',                           # Target language
    'max_sequence_length': 128,                 # Maximum sequence length
    'batch_size': 32,                           # Batch size
}

if __name__ == "__main__":
    train_loader, val_loader, tokenizer_src, tokenizer_tgt = get_ds_opus_books(config)
    print("DataLoaders have been created successfully.")"""
