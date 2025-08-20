import torch
from dataset import BilingualDataset, causal_mask
from pathlib import Path


# Runs encoder only once
def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask)
    # Initialize the decoder input with the sos token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1) == max_len:
            break

        # build mask for target
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        # calculate output
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        # get next token
        # prob of next token after the one we gave to decoder
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        decoder_input = torch.cat(
            # we add previous word to new input
            [decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1
        )

        if next_word == eos_idx:
            break

    # we remove batch dimension
    return decoder_input.squeeze(0)

def greedy_decode_batch(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    #print("source",source.shape)

    
    batch_size = source.size(0)
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask).to(device)
    #print("encoder_output",encoder_output.shape)



    # Initialize the decoder input with the sos token for each sequence in the batch
    decoder_input = torch.full((batch_size, 1), sos_idx, dtype=source.dtype).to(device)
    #print("decoder_input",decoder_input.shape)            

    # Keep track of which sequences are finished
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)

    # Maximum number of decoding steps
    for seq in range(max_len):
        # Build mask for target
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        try:
            out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        except Exception as e:
            print(f"Error: {e}")
            print("seq",seq)
            print("encoder_output",encoder_output.shape)
            print("decoder_input",decoder_input.shape)            
        # Get next token probabilities
        prob = model.project(out[:, -1])

        # Get the most probable next token for each sequence
        next_word = torch.argmax(prob, dim=1)

        # Update the decoder input by appending the next word
        decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)

        # Update finished sequences
        finished |= next_word.eq(eos_idx)

        # If all sequences are finished, stop decoding
        if finished.all():
            break

    # Remove the initial SOS token and truncate sequences at EOS token
    decoded_sequences = []
    for seq in decoder_input:
        seq = seq[1:]  # Remove SOS token
        # Convert tensor to list
        seq_list = seq.tolist()
        # Truncate at EOS token if present
        if eos_idx in seq_list:
            eos_position = seq_list.index(eos_idx)
            seq_list = seq_list[:eos_position]
        decoded_sequences.append(seq_list)

    return decoded_sequences

def dnc_greedy_decode_batch_testing(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device, dnc):
    print("\nStarting greedy decode with DNC...")
    print(f"Source shape: {source.shape}, Source mask shape: {source_mask.shape}")

    # Initialize variables
    batch_size = source.size(0)
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')
    pad_idx = tokenizer_tgt.token_to_id('[PAD]')
    decoder_input = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    # Debug: Verify initial decoder input
    print(f"Initial decoder input shape: {decoder_input.shape}")

    encoder_output = model.encode(source, source_mask).to(device)
    print(f"Encoder output shape: {encoder_output.shape}")

    dnc.detach_state()

    # Decoding loop
    for step in range(max_len):
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        decoder_out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        prob = model.project(decoder_out[:, -1])
        next_word = torch.argmax(prob, dim=1)
        decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)

        # Debug: Print shapes at each step
        print(f"Step {step + 1}: Decoder input shape: {decoder_input.shape}, Next word: {next_word.tolist()}")

        finished |= next_word.eq(eos_idx)
        if finished.all():
            break

    # Post-process outputs
    decoded_sequences = []
    for seq in decoder_input:
        seq_list = seq.tolist()
        if eos_idx in seq_list:
            seq_list = seq_list[:seq_list.index(eos_idx)]
        decoded_sequences.append(seq_list)

    # Debug: Print the first few decoded sequences
    print(f"Decoded sequences: {decoded_sequences[:3]}")
    return decoded_sequences


def dnc_greedy_decode_batch(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device, dnc):
    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask).to(device)

    #print("source",tokenizer_tgt.decode(source[0].cpu().tolist()))


    #print("source",encoder_output.shape)
    batch_size = source.size(0)
    seq_len = source.size(1)
    d_model = encoder_output.size(2)
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    #Detach DNC state between batches
    dnc.detach_state()

    #print("encoder_output",encoder_output.shape)

    dnc_output = dnc(encoder_output.to(device))  # Output shape: (1, B, seq_len * d_model)

    dnc_output_seq = dnc_output.view(batch_size, seq_len, d_model)  # Shape: (B, seq_len, d_model)


    # Initialize the decoder input with the sos token for each sequence in the batch
    decoder_input = torch.full((batch_size, 1), sos_idx, dtype=source.dtype).to(device)
    #print("decoder_input",decoder_input.shape)            

    # Keep track of which sequences are finished
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)

    # Maximum number of decoding steps
    for seq in range(max_len):
        # Build mask for target
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        try:
            out = model.decode(dnc_output_seq, source_mask, decoder_input, decoder_mask)
        except Exception as e:
            print(f"Error: {e}")
            print("seq",seq)
            print("encoder_output",encoder_output.shape)
            print("decoder_input",decoder_input.shape)            
        # Get next token probabilities
        prob = model.project(out[:, -1])

        # Get the most probable next token for each sequence
        next_word = torch.argmax(prob, dim=1)

        # Update the decoder input by appending the next word
        decoder_input = torch.cat([decoder_input, next_word.unsqueeze(1)], dim=1)

        # Update finished sequences
        finished |= next_word.eq(eos_idx)

        # If all sequences are finished, stop decoding
        if finished.all():
            break

    # Remove the initial SOS token and truncate sequences at EOS token
    decoded_sequences = []
    for seq in decoder_input:
        seq = seq[1:]  # Remove SOS token
        # Convert tensor to list
        seq_list = seq.tolist()
        # Truncate at EOS token if present
        if eos_idx in seq_list:
            eos_position = seq_list.index(eos_idx)
            seq_list = seq_list[:eos_position]
        decoded_sequences.append(seq_list)

    return decoded_sequences


def dnc_decoder_greedy_decode_batch(model, source, source_mask, tokenizer_tgt, max_len, device, dnc):
    # Precompute the encoder output and reuse it for every step
    #encoder_output = model.encode(source, source_mask).to(device)
    encoder_output = model.src_embed(source)
    #print("encoder_output",encoder_output)
    #print("source",tokenizer_tgt.decode(source[0].cpu().tolist()))


    #print("source",encoder_output.shape)
    batch_size = source.size(0)
    seq_len = source.size(1)
    d_model = encoder_output.size(2)
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')
    pad_idx = tokenizer_tgt.token_to_id('[PAD]')

    #Detach DNC state between batches
    dnc.detach_state()

    

    # Initialize the decoder input with the sos token for each sequence in the batch
    #decoder_input = torch.full((batch_size, 1), sos_idx, dtype=source.dtype).to(device)
    decoder_input = torch.full((batch_size, seq_len), pad_idx, dtype=torch.long).to(device)
    decoder_input[:, 0] = sos_idx
    
    #print("decoder_input",decoder_input.shape)            

    # Keep track of which sequences are finished
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)

    
    # Maximum number of decoding steps
    for seq in range(max_len):
        # Build mask for target, ensuring padding tokens are ignored and causality is preserved
        decoder_mask = (decoder_input != pad_idx).unsqueeze(1).unsqueeze(2) & causal_mask(max_len).to(device)

        try:
            # Decode using the current decoder input and masks
            decoder_out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        except Exception as e:
            print(f"Error: {e}")
            print("seq", seq)
            print("encoder_output", encoder_output.shape)
            print("decoder_input", decoder_input.shape)

        # Get next token probabilities by projecting the output at the current position
        prob = model.project(decoder_out[:, seq])  # Use the output at the current position

        # Get the most probable next token for each sequence
        next_word = torch.argmax(prob, dim=1)

        # Replace the padding token at the current position with the predicted token
        if seq + 1 < max_len:  # Avoid index error for the last step
            decoder_input[:, seq + 1] = next_word

        # Update finished sequences where [EOS] is predicted
        finished |= next_word.eq(eos_idx)

        # If all sequences are finished, stop decoding
        if finished.all():
            break

    # Remove the initial SOS token and truncate sequences at EOS token
    decoded_sequences = []
    for seq in decoder_input:
        seq = seq[1:]  # Remove SOS token
        # Convert tensor to list
        seq_list = seq.tolist()
        # Truncate at EOS token if present
        if eos_idx in seq_list:
            eos_position = seq_list.index(eos_idx)
            seq_list = seq_list[:eos_position]
        decoded_sequences.append(seq_list)

    return decoded_sequences

def memory_greedy_decode_batch(model, source, source_mask, tokenizer_src,tokenizer_tgt, max_len, device):
    # Precompute the encoder output and reuse it for every step
    encoder_output = model.encode(source, source_mask).to(device)
  

    #print("source",encoder_output.shape)
    batch_size = source.size(0)
    seq_len = source.size(1)
    d_model = encoder_output.size(2)
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')
    pad_idx = tokenizer_tgt.token_to_id('[PAD]')

    #Detach DNC state between batches
    model.get_dnc().detach_state()


    # Initialize the decoder input with the sos token for each sequence in the batch
    #decoder_input = torch.full((batch_size, 1), sos_idx, dtype=source.dtype).to(device)
    decoder_input = torch.full((batch_size, seq_len), pad_idx, dtype=torch.long).to(device)
    decoder_input[:, 0] = sos_idx
    
    #print("decoder_input",decoder_input.shape)            

    # Keep track of which sequences are finished
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)

    
    # Maximum number of decoding steps
    for seq in range(max_len):
        # Build mask for target, ensuring padding tokens are ignored and causality is preserved
        decoder_mask = (decoder_input != pad_idx).unsqueeze(1).unsqueeze(2) & causal_mask(max_len).to(device)

        try:
            # Decode using the current decoder input and masks
            decoder_out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        except Exception as e:
            print(f"Error: {e}")
            print("seq", seq)
            print("encoder_output", encoder_output.shape)
            print("decoder_input", decoder_input.shape)

        # Get next token probabilities by projecting the output at the current position
        prob = model.project(decoder_out[:, seq])  # Use the output at the current position

        # Get the most probable next token for each sequence
        next_word = torch.argmax(prob, dim=1)

        # Replace the padding token at the current position with the predicted token
        if seq + 1 < max_len:  # Avoid index error for the last step
            decoder_input[:, seq + 1] = next_word

        # Update finished sequences where [EOS] is predicted
        finished |= next_word.eq(eos_idx)

        # If all sequences are finished, stop decoding
        if finished.all():
            break

    # Remove the initial SOS token and truncate sequences at EOS token
    decoded_sequences = []
    for seq in decoder_input:
        seq = seq[1:]  # Remove SOS token
        # Convert tensor to list
        seq_list = seq.tolist()
        # Truncate at EOS token if present
        if eos_idx in seq_list:
            eos_position = seq_list.index(eos_idx)
            seq_list = seq_list[:eos_position]
        decoded_sequences.append(seq_list)

    return decoded_sequences

def get_weights_file_path(config, experiment_name, model_name, epoch: str):
    weights_folder = f"{config['weights_path']}_{model_name}_{experiment_name}_weights"    
    #model_filename = f"{model_name}_{experiment_name}_{epoch}.pt"
    model_filename = f"{model_name}_{experiment_name}"
    return str(Path('.') / weights_folder / model_filename)

# Find the latest weights file in the weights folder
def latest_weights_file_path(config, experiment_name, model_name):
    #model_folder = f"{config['datasource']}_{config['model_folder']}"
    #model_filename = f"{config['model_basename']}*"
    weights_folder = f"{config['weights_path']}_{model_name}_{experiment_name}_weights"    
    weights_wildcard = f"{model_name}_{experiment_name}*"

    weights_files = list(Path(weights_folder).glob(weights_wildcard))
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])

def update_data_sources(config, folder_paths):
    """
    Updates the 'data_sources' entry in the config dictionary with all Parquet files found in the specified folders.

    Parameters:
    - config (dict): The configuration dictionary to be updated.
    - folder_paths (list of str): A list of paths to the folders containing Parquet files.

    Returns:
    - dict: The updated configuration dictionary.
    """
    all_parquet_files = []

    for folder_path in folder_paths:
        # Ensure folder_path is a Path object
        folder_path = Path(folder_path)
        
        # Check if the folder exists
        if not folder_path.exists() or not folder_path.is_dir():
            raise ValueError(f"Provided folder path '{folder_path}' does not exist or is not a directory.")
        
        # Find all Parquet files in the folder
        parquet_files = list(folder_path.glob("*.parquet"))
        
        # Convert Path objects to strings and add to the main list
        all_parquet_files.extend([str(file) for file in parquet_files])
    
    # Update the 'data_sources' entry in the config dictionary
    if 'data_sources' in config:
        config['data_sources'] = all_parquet_files
    else:
        raise KeyError("'data_sources' key not found in the config dictionary.")
    
    return config