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
from model import build_transformer
from dataset import BilingualDataset, causal_mask
from config import get_config
from utils import latest_weights_file_path, get_weights_file_path

from validation import run_validation
from get_ds import get_ds
from get_ds_multiple_sources import get_ds_multiple_sources
from datetime import datetime
import sys
import torch.cuda.amp as amp  # Import for mixed precision training
from utils import greedy_decode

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

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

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

def get_model(config):
    #seq len of source and target langugae: we use the same
    #model = build_transformer(vocab_src_len, vocab_tgt_len, config["seq_len"], config['seq_len'], d_model=config['d_model'])
    model = build_transformer(config).to(device)
    return model


def preload_batches(data_loader, device):
    """
    Preloads all batches from a DataLoader into memory.
    Args:
        data_loader (DataLoader): The PyTorch DataLoader.
        device (torch.device): The device to move data to (e.g., CUDA).
    Returns:
        List[Dict]: A list of batches preloaded into memory.
    """
    preloaded_batches = []
    #print(f"{datetime.now().strftime('%H:%M:%S')}: Batch preload start")
    for batch in data_loader:
        preloaded_batch = {
            'encoder_input': batch['encoder_input'].to(device, non_blocking=True),
            'decoder_input': batch['decoder_input'].to(device, non_blocking=True),
            'encoder_mask': batch['encoder_mask'].to(device, non_blocking=True),
            'decoder_mask': batch['decoder_mask'].to(device, non_blocking=True),
            'label': batch['label'].to(device, non_blocking=True)
        }
        preloaded_batches.append(preloaded_batch)
    #print(f"{datetime.now().strftime('%H:%M:%S')}: Batch preload end")
    return preloaded_batches

def train_model(config):
    torch.autograd.set_detect_anomaly(True)
   
        
    print("config train", config)
    
    params_to_include = [
        'batch_size', 'num_epochs', 'learning_rate', 'embedding_size',
        'num_attention_heads'
    ] 
    param_str = '_'.join([f"{key}-{config[key]}" for key in params_to_include if key in config])
    full_experiment_name = param_str
    if LOGGING and TRAIN:
        #print("Train mlflow started")
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Starting MLflow run.")
        #mlflow.start_run()
        mlflow.start_run(run_name=full_experiment_name)

    # Define the device
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Defining the device.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.has_mps or torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)
    device = torch.device(device)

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

    Path(f"{config['weights_path']}_{'transformer'}_{full_experiment_name}_weights").mkdir(parents=True, exist_ok=True)

    # Use the dataloaders from the config if available, otherwise generate new ones
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Loading datasets and tokenizers.")
    if 'train_dataloader' in config and 'val_dataloader' in config and 'tokenizer_src' in config and 'tokenizer_tgt' in config:
        train_dataloader = config['train_dataloader']
        val_dataloader = config['val_dataloader']
        tokenizer_src = config['tokenizer_src']
        tokenizer_tgt = config['tokenizer_tgt']
    else:
        print("loaders are being generated")
        #train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
        train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds_multiple_sources(config)
    
    # Model transferred to device here
    #model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Building the model.")
    model = build_transformer(config).to(device)
    writer = SummaryWriter(config['experiment_name'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-9)

    # Log parameters to MLflow
    if LOGGING:
        

        # Log the parameter count to MLflow
        num_params = count_parameters(model)
        mlflow.log_param("num_params", num_params)
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Total number of parameters in the model: {num_params}")

    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    model_filename = latest_weights_file_path(config,full_experiment_name, "transformer") if preload == 'latest' else get_weights_file_path(config, full_experiment_name, "transformer",preload) if preload else None
    #print("file name", model_filename)
    if model_filename:
        ##print(f"{datetime.now().strftime('%H:%M:%S')}: Preloading model from {model_filename}.")
        state = torch.load(model_filename)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
    else:
        print(f"{datetime.now().strftime('%H:%M:%S')}:No model to preload, starting from scratch")
    
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=config['label_smoothing']).to(device)
    
    # Simple check for interactive mode
    # to show if prgoram runs in another cotnext, to deactivate tqdm, sicne it will clutter output
    is_interactive = not hasattr(sys, 'ps1') or sys.stdout.isatty()
    #print("is interactive: ", is_interactive)

    scaler = amp.GradScaler()  # Initialize GradScaler for mixed precision training
    #print("before epoch", config['num_epochs'],initial_epoch, config['use_percentage'])
    for epoch in range(initial_epoch, initial_epoch + config['num_epochs']):
        torch.cuda.empty_cache()
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Starting epoch {epoch}.")
        model.train()
        
        preloaded_batches = preload_batches(train_dataloader, device)  # Preload batches into memory
        
        epoch_start_time = datetime.now()
        
        # Logging memory summary at the start of each epoch
        log_memory_summary(global_step, "train", f"start_of_epoch_{epoch}")

        for batch_idx, batch in enumerate(preloaded_batches):
            batch_start_time = datetime.now()# Record start time of the batch
            #print(f"{batch_start_time.strftime('%H:%M:%S')}: Processing batch {batch_idx} of epoch {epoch}.")
            
            encoder_input = batch['encoder_input'] # (B, seq_len)
            decoder_input = batch['decoder_input'] # (B, seq_len)
            encoder_mask = batch['encoder_mask'] # (B, 1, 1, seq_len)
            decoder_mask = batch['decoder_mask'] # (B, 1, seq_len, seq_len)

            encoder_output = model.encode(encoder_input, encoder_mask) # (B, seq_len, d_model)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask) # (B, seq_len, d_model)
            
            # Map it to vocabulary                
            proj_output = model.project(decoder_output) # (B, seq_len, vocab_size)
            label = batch['label'].to(device) # (B, seq_len)

            loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))
            if LOGGING:
                mlflow.log_metric("train_loss", loss.item(), step=global_step)

            # Log the loss to Tensorboard
            #writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            scaler.scale(loss).backward()  # Backpropagation with gradient scaling
            scaler.step(optimizer)  # Update the weights
            scaler.update()  # Update the scaler for the next iteration

            
            # Update the weights
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            
            batch_end_time = datetime.now()
            #print(f"{batch_end_time.strftime('%H:%M:%S')}: Finished processing batch {batch_idx}. Duration: {batch_end_time - batch_start_time}")

        # End of epoch logging
        epoch_end_time = datetime.now()
        print(f"{epoch_end_time.strftime('%H:%M:%S')}: Finished epoch {epoch}. Duration: {epoch_end_time - epoch_start_time}")

        # Logging memory summary at the end of each epoch
        log_memory_summary(global_step, "train", f"end_of_epoch_{epoch}")

        run_validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config['max_sequence_length'], device, print, global_step, writer)        
        model_filename = get_weights_file_path(config, full_experiment_name, "transformer", f"{epoch:02d}")
        print("file name 2", model_filename)

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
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
    #args = parse_args()
    #config.update(vars(args))
    #train_model(config)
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
    #config.update(vars(args))
    train_model(config)
