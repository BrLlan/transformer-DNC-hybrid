import torch
from tokenizers import Tokenizer

# Function to check DataLoader output
def check_dataloader(dataloader, tokenizer_src, tokenizer_tgt, num_samples=5):
    # Set model to evaluation mode and prevent gradients from being calculated
    for i, batch in enumerate(dataloader):
        if i >= num_samples:
            break
        
        # Extract the encoder input, decoder input, and labels
        encoder_input = batch['encoder_input']  # Source sentence input
        decoder_input = batch['decoder_input']  # Target sentence input
        labels = batch['label']  # Target sentence output (shifted)

        # Decode back to text using the tokenizers
        for j in range(min(len(encoder_input), num_samples)):
            source_tokens = encoder_input[j].cpu().numpy()
            target_tokens = decoder_input[j].cpu().numpy()
            label_tokens = labels[j].cpu().numpy()

            # Convert tokens back to sentences
            src_sentence = tokenizer_src.decode(source_tokens, skip_special_tokens=True)
            tgt_sentence = tokenizer_tgt.decode(target_tokens, skip_special_tokens=True)
            label_sentence = tokenizer_tgt.decode(label_tokens, skip_special_tokens=True)

            print(f"Sample {j + 1}:")
            print(f"Source Sentence: {src_sentence}")
            print(f"Target Sentence (Input): {tgt_sentence}")
            print(f"Target Sentence (Label): {label_sentence}")
            print('-' * 50)

if __name__ == "__main__":
    # Load the saved DataLoader and tokenizers
    train_dataloader = torch.load('path_to_saved_train_dataloader.pth')
    val_dataloader = torch.load('path_to_saved_val_dataloader.pth')

    tokenizer_src = Tokenizer.from_file('path_to_saved_tokenizer_src.json')
    tokenizer_tgt = Tokenizer.from_file('path_to_saved_tokenizer_tgt.json')

    # Check the train DataLoader
    print("Checking Train DataLoader:")
    check_dataloader(train_dataloader, tokenizer_src, tokenizer_tgt, num_samples=5)

    # Check the validation DataLoader
    print("\nChecking Validation DataLoader:")
    check_dataloader(val_dataloader, tokenizer_src, tokenizer_tgt, num_samples=5)
