# get_ds.py
import pandas as pd
import random
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from dataset import BilingualDataset
from torch.utils.data import DataLoader

def get_all_sentences(ds, lang):
    #for item in ds:
    # yield item['translation'][lang]
    #for pandas
    for sentence in ds['sentence']:
        yield sentence

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        # Most code taken from: https://huggingface.co/docs/tokenizers/quicktour
        #if tokenizer sees word it does not know, or it is replaced by this token
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        #pad: fill,start of sentence and end of sentence 
        #min freq: for a word to appear in vocabulary, it needs freq of at least 2 
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    # It only has the train split, so we divide it ourselves
    #config lang src etc: get subset of datset, dynamically constructed so we can change languages
    #ds_raw = load_dataset(f"{config['datasource']}", f"{config['lang_src']}-{config['lang_tgt']}", split='train')
    #pandas variant
    #file_path = 'path_to_your_parquet_file.parquet'
    ds_raw = pd.read_parquet(config['datasource'])

    # Build tokenizers
    #tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    #tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    #for pandas
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, 'sentence')
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, 'sentence')

    # Keep 90% for training, 10% for validation
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size

    total_pairs = len(ds_raw) - 1 # Total possible consecutive pairs

    # Determine the number of training and validation pairs
    #train_ds_size = int(0.9 * total_pairs)
    #val_ds_size = total_pairs - train_ds_size

    # Generate random starting indices for training and validation sets
    #indices = list(range(total_pairs))
    #random.shuffle(indices)

    percentage = 1  # Change this value to the desired percentage

    # Generate random starting indices for training and validation sets
    indices = list(range(total_pairs))
    random.shuffle(indices)

    print("From get_ds: ", "total pairs:", type(total_pairs), "indices: ", type(indices))
    # Calculate the number of pairs to include based on the percentage
    subset_size = int(total_pairs * (percentage / 100))

    # Adjust train_ds_size and val_ds_size based on the subset_size
    train_ds_size = int(subset_size * 0.9)  # 80% for training
    val_ds_size = subset_size - train_ds_size  # 20% for validation


    train_indices = indices[:train_ds_size]
    val_indices = indices[train_ds_size:]

    train_ds = BilingualDataset(ds_raw, train_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])
    val_ds = BilingualDataset(ds_raw, val_indices, tokenizer_src, tokenizer_tgt, config['max_sequence_length'])

    # Find the maximum length of each sentence in the source and target sentence
    max_len_src = 0
    max_len_tgt = 0

    #when we have maximum sentence size, we can adjust seq length to be slightly bigger
    #for item in ds_raw:
    #src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
    #tgt_ids = tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
    #for pandas
    for _, item in ds_raw.iterrows():
        src_ids = tokenizer_src.encode(item['sentence']).ids
        tgt_ids = tokenizer_tgt.encode(item['sentence']).ids 
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f'Max length of source sentence: {max_len_src}')
    print(f'Max length of target sentence: {max_len_tgt}')
    #Also from huggingface
    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=False)
    #batch_size=1, each sentence processed one by one
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=False)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt