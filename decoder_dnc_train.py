import argparse
import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import warnings
import pandas as pd
import random
import torch.profiler as profiler
from tqdm import tqdm

from decoder_dnc_model import build_transformer
from dataset import BilingualDataset, causal_mask
from config import get_config
from utils import latest_weights_file_path, get_weights_file_path

from decoder_validation import run_validation
from get_ds_multiple_sources import get_ds_multiple_sources

from get_decoder_ds_opus_books import get_ds_opus_books
from datetime import datetime
import sys
import os
import torch.cuda.amp as amp  # Import for mixed precision training
from utils import greedy_decode
# Import the get_ds_decoder function
from decision_dnc import DNC
from decoder_language_metrics import calculate_metrics_and_log

# Huggingface tokenizers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

# Ensure train.py defines a train function that accepts the config parameters
#def train(config):
#print("running train.py")
LOGGING = get_config()['LOGGING']
TRAIN = False

def parse_args():
    parser = argparse.ArgumentParser(description="Train a translation model.")
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--num_encoder_layers", type=int, default=6)
    parser.add_argument("--num_decoder_layers", type=int, default=6)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--max_sequence_length", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=3)
    return parser.parse_args()

def count_parameters(model):#, dnc):
    #dnc_params = sum(p.numel() for p in dnc.parameters() if p.requires_grad)
    transformer_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = transformer_params# + dnc_params    
    return total_params

def log_memory_usage(step, phase, stage):
    if LOGGING:
        allocated_memory = torch.cuda.memory_allocated() / (1024 ** 3) # Convert to GB
        reserved_memory = torch.cuda.memory_reserved() / (1024 ** 3) # Convert to GB
        mlflow.log_metric(f"{phase}_{stage}_memory_allocated_gb", allocated_memory, step=step)
        mlflow.log_metric(f"{phase}_{stage}_memory_reserved_gb", reserved_memory, step=step)
        #print(f"Step {step} - {phase} {stage} memory allocated: {allocated_memory:.2f} GB, reserved: {reserved_memory:.2f} GB")

def log_memory_summary(step, phase, stage):
    if torch.cuda.is_available():
        summary = torch.cuda.memory_summary()
        print(f"Memory Summary at Step {step} - {phase} {stage}:\n{summary}\n")

"""def get_model(config):
    #seq len of source and target langugae: we use the same
    #model = build_transformer(vocab_src_len, vocab_tgt_len, config["seq_len"], config['seq_len'], d_model=config['d_model'])
    model = build_transformer(config).to(device)
    return model"""

#config: configuration of model
#lang: language
#path coems from pathlib
#
def get_dnc(config, seq_len, d_model,device):
    """
    Initialize the Differentiable Neural Computer (DNC) model.

    Args:
    - config (dict): Configuration dictionary containing DNC parameters.
    - seq_len (int): Sequence length of the transformer output.
    - d_model (int): Dimension of the model from the transformer output.

    Returns:
    - dnc (DNC): Initialized DNC model.
    """
    # Calculate input and output sizes based on the transformer output dimensions
    input_size = seq_len * d_model  # Input size for DNC
    output_size = seq_len * d_model  # Output size for DNC
    #input_size = d_model  # Input size for DNC
    #output_size = d_model  # Output size for DNC
    # Controller configuration for DNC
    controller_config = {
        'hidden_size': config['DNC_hidden_size'],
        'num_layers': config['DNC_num_layers']
    }

    # Memory configuration for DNC
    memory_config = {
        'memory_size': config['DNC_memory_size'],
        'word_size': config['DNC_word_size'],
        'num_reads': config['DNC_num_reads'],
        'num_writes': config['DNC_num_writes']
    }

    # Initialize the DNC
    dnc = DNC(
        input_size=input_size,
        output_size=output_size,
        controller_config=controller_config,
        memory_config=memory_config,
        device = device,
        Controller=nn.LSTM  # or any other controller
    )

    return dnc

def train_model(config):

    torch.autograd.set_detect_anomaly(True)
    
    #print("train model")
    print("config train", config)
 
    params_to_include = [
        'batch_size', 'learning_rate', 'embedding_size',
        'num_attention_heads'
    ] 
    param_str = '_'.join([f"{key}-{config[key]}" for key in params_to_include if key in config])
    full_experiment_name = param_str
    #print("full_experiment_name",full_experiment_name)
    
    # Start MLflow run
    # Keep commented out when using hyperopt, since it has it's own mlflow run
    if LOGGING and TRAIN:
        #print("Train mlflow started")
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Starting MLflow run.")
        #mlflow.start_run()
        mlflow.start_run(run_name="decoder_dnc" + full_experiment_name)

    # Define the device
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Defining the device.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.has_mps or torch.backends.mps.is_available() else "cpu"
    #device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #print("Using device:", device)
    if (device == 'cuda'):
        print(f"{datetime.now().strftime('%H:%M:%S')}: Using device - CUDA, Device name: {torch.cuda.get_device_name(device.index)}")
        print(f"{datetime.now().strftime('%H:%M:%S')}: Device memory: {torch.cuda.get_device_properties(device.index).total_memory / (1024 ** 3)} GB")
    elif (device == 'mps'):
        print(f"{datetime.now().strftime('%H:%M:%S')}: Using device - MPS")
    else:
        print("NOTE: If you have a GPU, consider using it for training.")
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Using CPU. Consider using a GPU for faster training.")
        print(" On a Windows machine with NVidia GPU, check this video: https://www.youtube.com/watch?v=GMSjDTU8Zlc")
        print(" On a Mac machine, run: pip3 install --pre torch torchvision torchaudio torchtext --index-url https://download.pytorch.org/whl/nightly/cpu")
    device = torch.device(device)
    #print("device type", type(device))

    # Make sure the weights folder exists
    Path(f"{config['weights_path']}_{'decoder_dnc'}_{full_experiment_name}_weights").mkdir(parents=True, exist_ok=True)

    # Use the dataloaders from the config if available, otherwise generate new ones
    dataloader_save_path = Path(config['dataloader_save_path'])
    train_dataloader_file = dataloader_save_path / 'train_dataloader.pth'
    val_dataloader_file = dataloader_save_path / 'val_dataloader.pth'
    tokenizer_src_file = dataloader_save_path / 'tokenizer_src.json'
    tokenizer_tgt_file = dataloader_save_path / 'tokenizer_tgt.json'

    
    train_dataloader, val_dataloader, tokenizer_tgt = get_ds_opus_books(config)
    model = build_transformer(config).to(device)
    writer = SummaryWriter(config['experiment_name'])

    # Initialize DNC dynamically using the seq_len and d_model
    # Initialize DNC once, outside the training loop
    seq_len = config['max_sequence_length']
    d_model = config['embedding_size']
    #dnc = get_dnc(config, seq_len, d_model, device).to(device)

    optimizer = torch.optim.Adam(list(model.parameters()),# + list(dnc.parameters()),
                                 lr=config['learning_rate'], 
                                 eps=1e-9)
    # Log parameters to MLflow
    if LOGGING:
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Logging parameters to MLflow.")
        """mlflow.log_params({
        "learning_rate": config['learning_rate'],
        "batch_size": config['batch_size'],
        "embedding_size": config['embedding_size'],
        "num_attention_heads": config['num_attention_heads'],
        "num_encoder_layers": config['num_encoder_layers'],
        "num_decoder_layers": config['num_decoder_layers'],
        "dim_feedforward": config['dim_feedforward'],
        "dropout_rate": config['dropout_rate'],
        "label_smoothing": config['label_smoothing'],
        "max_sequence_length": config['max_sequence_length'],
        "num_epochs": config['num_epochs']
        })"""

        # Log the parameter count to MLflow
        num_params = count_parameters(model)
        mlflow.log_param("num_params", num_params)
        print(f"{datetime.now().strftime('%H:%M:%S')}: Total number of parameters in the model: {num_params}")

    # If the user specified a model to preload before training, load it
    #restore model and optimizer
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Checking for model preloading.")
    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    model_filename = latest_weights_file_path(config,full_experiment_name, "decoder_dnc") if preload == 'latest' else get_weights_file_path(config, full_experiment_name, "decoder_dnc",preload) if preload else None
    print("file name", model_filename)
    if model_filename:
        print(f"{datetime.now().strftime('%H:%M:%S')}: Preloading model from {model_filename}.")

        state = torch.load(model_filename)
        model.load_state_dict(state['model_state_dict'])
        #dnc.load_state_dict(state['dnc_state_dict'])
        #dnc.memory.set_memory_state(state['dnc_memory_state'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
    else:
        print(f"{datetime.now().strftime('%H:%M:%S')}:No model to preload, starting from scratch")
    
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_tgt.token_to_id('[PAD]')).to(device)
    
    # Simple check for interactive mode
    # to show if prgoram runs in another cotnext, to deactivate tqdm, sicne it will clutter output
    is_interactive = not hasattr(sys, 'ps1') or sys.stdout.isatty()
    
    for epoch in range(initial_epoch, initial_epoch + config['num_epochs']):
        torch.cuda.empty_cache()
        print(f"{datetime.now().strftime('%H:%M:%S')}: Starting epoch {epoch}.") 
        
        # Open the trianing file for language anylsis inside the loop
        #Opening it inw rite mode overwrites it for each new run
        language_metrics_file = open("decoder_dnc_language_metrics_file.txt", "w")
        
        model.train()
        
        batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}", disable= is_interactive)
        #batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}", disable=False)        
        epoch_start_time = datetime.now()  # Record start time of the epoch

        # Logging memory summary at the start of each epoch
        #log_memory_summary(global_step, "train", f"start_of_epoch_{epoch}")

        # Open the file outside the loop to append data
        output_file = open("decoder_dnc_decoded_outputs.txt", "w")

        for batch_idx, batch in enumerate(batch_iterator):
            batch_start_time = datetime.now()  # Record start time of the batch
            
            model.get_dnc().detach_state()

            encoder_input = batch['encoder_input'].to(device, non_blocking=True) # (B, seq_len)
            decoder_input = batch['decoder_input'].to(device, non_blocking=True) # (B, seq_len)
            encoder_mask = batch['encoder_mask'].to(device, non_blocking=True) # (B, 1, 1, seq_len)
            decoder_mask = batch['decoder_mask'].to(device, non_blocking=True) # (B, 1, seq_len, seq_len)
            

            # Embed the inputs directly using the model's embedding layers
            embedded_encoder_input = model.src_embed(encoder_input)
            #embedded_decoder_input = model.tgt_embed(decoder_input)

            # Positional encoding (if needed, but often included in the model's encode/decode methods)
            embedded_encoder_input = model.src_pos(embedded_encoder_input)
            #embedded_decoder_input = model.tgt_pos(embedded_decoder_input)

            decoder_outputs = model.decode(embedded_encoder_input, encoder_mask, decoder_input, decoder_mask) # (B, seq_len, d_model)
            #decoder_outputs = model.decode(input_ids, attention_mask)

            # Flatten and reshape encoder output to match DNC input requirements
            batch_size, seq_len, d_model = decoder_outputs.shape

            proj_output = model.project(decoder_outputs) # (B, seq_len, vocab_size)
            
            label = batch['label'].to(device) # (B, seq_len)


            # Get the predicted tokens (argmax over vocabulary size)
            predicted_tokens = torch.argmax(proj_output, dim=-1) # (B, seq_len)

            # Decode the tensors into text
            for i in range(decoder_input.size(0)):  # Loop over the batch
                # Copy and send to CPU for decoding
                encoder_input_copy = encoder_input[i].clone().cpu().tolist()  # Clone before sending to CPU
                decoder_input_copy = decoder_input[i].clone().cpu().tolist()
                predicted_tokens_copy = predicted_tokens[i].clone().cpu().tolist()
                label_copy = label[i].clone().cpu().tolist()
                #model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, config['max_sequence_length'], device)

                #tokens back to text
                #model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())
                # Write to file
                output_file.write(f"Epoch {epoch}, Batch {batch_idx}, Example {i}:\n")
                output_file.write(f"Encoder Input: {tokenizer_src.decode(encoder_input_copy)}\n")
                output_file.write(f"Decoder Input: {tokenizer_tgt.decode(decoder_input_copy)}\n")
                output_file.write(f"Model Output (Decoded): {tokenizer_tgt.decode(predicted_tokens_copy)}\n")
                #output_file.write(f"Older model_out_text: {model_out_text}\n")
                output_file.write(f"Label: {tokenizer_tgt.decode(label_copy)}\n\n")
                
                # Write to file
                language_metrics_file.write(f"Epoch {epoch}, Batch {batch_idx}, Example {i}:\n")
                language_metrics_file.write(f"Encoder Input: {tokenizer_src.decode(encoder_input_copy)}\n")
                language_metrics_file.write(f"Decoder Input: {tokenizer_tgt.decode(decoder_input_copy)}\n")
                language_metrics_file.write(f"Model Output (Decoded): {tokenizer_tgt.decode(predicted_tokens_copy)}\n")
                #output_file.write(f"Older model_out_text: {model_out_text}\n")
                language_metrics_file.write(f"Label: {tokenizer_tgt.decode(label_copy)}\n\n")
                
            # Compute the loss using a simple cross entropy
            #(B, seq_len, target_vocab.size) -> (B * seq_len, target_vocab.size)
            #loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))
            
            try:
                loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))
            except Exception as e:
                print(f"Error: {e}")
                print("proj_output.shape:", proj_output.shape)
                print("label.shape:", label.shape)
                raise
            
            #print(f"{datetime.now().strftime('%H:%M:%S')}: Loss computed for batch {batch_idx} - Loss: {loss.item():.3f}")

            # Show loss on progress bar
            #batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            # Log the loss to MLflow and Tensorboard
            if LOGGING:
                mlflow.log_metric("train_loss", loss.item(), step=global_step)

            # Log the loss to Tensorboard
            #writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            #scaler.scale(loss).backward()  # Backpropagation with gradient scaling
            
            # Apply gradient clipping
            max_norm = config['gradient_clipping']  # Define in your config
            #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            """torch.nn.utils.clip_grad_norm_(
                list(model.parameters()),
                max_norm
            )"""


            loss.backward()

        
            # Update the weights
            #Comment out if scaler.step(optimizer) is already called
            optimizer.step()
          
            optimizer.zero_grad(set_to_none=True)

            # Mostly for Tensorboard
            global_step += 1
            
            batch_end_time = datetime.now()
            #print(f"{batch_end_time.strftime('%H:%M:%S')}: Finished processing batch {batch_idx}. Duration: {batch_end_time - batch_start_time}")

        # End of epoch logging
        epoch_end_time = datetime.now()
        print(f"{epoch_end_time.strftime('%H:%M:%S')}: Finished epoch {epoch}. Duration: {epoch_end_time - epoch_start_time}")

        
        
        # Save the model at the end of every epoch
        model_filename = get_weights_file_path(config, full_experiment_name, "decoder_dnc", f"{epoch:02d}")
        #print("file name 2", model_filename)

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            #'dnc_state_dict': dnc.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            #'dnc_memory_state': dnc.memory.get_memory_state(),  # Save the memory state here
            'global_step': global_step
        }, model_filename)
        ##print(f"{datetime.now().strftime('%H:%M:%S')}: Model saved for epoch {epoch}.")

      
    # End the MLflow run
    # Keep commented out when using hyperopt, since it has it's own mlflow run
    if LOGGING and TRAIN:
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Ending MLflow run.")
        mlflow.end_run()

    #If profiler is used:
    #prof.step()
    #print(f"{datetime.now().strftime('%H:%M:%S')}: Training complete.")
    return loss

def run_train(config):
    warnings.filterwarnings("ignore")
    
    try:
        accuracy = train_model(config)
        #print(f"{datetime.now().strftime('%H:%M:%S')}: run_train completed successfully.")
        return accuracy
    except Exception as e:
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Training failed with exception: {str(e)}")
        raise e  # Re-raise the exception to propagate it properly


if __name__ == '__main__':

    warnings.filterwarnings("ignore")
    TRAIN = True
    #args = parse_args()
    config = get_config()
    #config['batch_size'] = 2
    #config.update(vars(args))
    train_model(config)
