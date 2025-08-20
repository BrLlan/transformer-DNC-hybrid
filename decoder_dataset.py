import torch
from torch.utils.data import Dataset
import math

class DecoderDataset(Dataset):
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
	#print(f"__getitem__ called with idx: {idx}")  # Debugging statement
        #pair of text samples
        
        """src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]"""
        
        """item = self.ds[self.indices[idx]]
        src_text = item["Sentence"]
        tgt_text = item["Answer"]"""

        # Get the index and corresponding data
        index = self.indices[idx]
        src_text = self.ds.iloc[index]['Sentence']
        tgt_text = self.ds.iloc[index]['Answer']
	# Debugging: print the original sentences
        #print(f"Original src_text: {src_text}")
        #print(f"Original tgt_text: {tgt_text}")

        # Debugging: print the original sentences
        # print(f"Original src_text: {src_text}")
        # print(f"Original tgt_text: {tgt_text}")

        # Tokenize target text
        tgt_tokens = self.tokenizer.encode(tgt_text).ids + [self.eos_token]

        if len(tgt_tokens) > self.seq_len - 2:  # Answer is too long
            tgt_tokens = tgt_tokens[:self.seq_len - 2]  # Reserve space for [SOS] and [EOS]
            src_tokens = []
        else:
            # Tokenize source text
            src_tokens = self.tokenizer.encode(src_text).ids
            max_src_len = self.seq_len - len(tgt_tokens) - 2  # -2 for [SOS] and [EOS]

            if len(src_tokens) > max_src_len:  # Source is too long
                src_tokens = src_tokens[:max_src_len]

        # Combine source and target tokens
        tokens = src_tokens + tgt_tokens

        # Truncate or pad tokens
        num_padding_tokens = self.seq_len - len(tokens) - 2  # For [SOS] at the beginning and EOS int he end

        # Prepare input and labels
        input_tokens = [self.sos_token] + tokens + [self.eos_token] + [self.pad_token] * num_padding_tokens
        labels = tgt_tokens + [self.eos_token] + [self.pad_token] * (self.seq_len - len(tgt_tokens) -1)  # Padded target labels

        input_tensor = torch.tensor(input_tokens, dtype=torch.int64)
        label_tensor = torch.tensor(labels, dtype=torch.int64)

        # Create attention mask
        attention_mask = (input_tensor != self.pad_token).unsqueeze(0).int() & causal_mask(self.seq_len)

	    # Double check the size of the tensors to make sure they are all seq_len long
        assert input_tensor.size(0) == self.seq_len
        assert label_tensor.size(0) == self.seq_len

        return {
            "input_ids": input_tensor,            # (seq_len)
            "attention_mask": attention_mask,     # (1, seq_len, seq_len)
            "labels": label_tensor,               # (seq_len)
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

def causal_mask(size):
    #values on and above diagonal must become zero int he end
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0
