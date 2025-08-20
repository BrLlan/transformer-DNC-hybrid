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
#from config import get_config, get_weights_file_path, latest_weights_file_path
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

from dnc_with_transformer_controller import DNC
from decoder_language_metrics import calculate_metrics_and_log

# Huggingface tokenizers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace


LOGGING = get_config()['LOGGING']
TRAIN = False

# Print message function
def print_msg(msg):
    print(msg)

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



def train_model(config):

    torch.autograd.set_detect_anomaly(True)
    
   
        
    # Start of model training setup
    #print(f"{datetime.now().strftime('%H:%M:%S')}: Starting model training setup.")
    
    #print("train model")
    print("config train", config)
    
    params_to_include = [
        'batch_size', 'learning_rate', 'embedding_size',
        'num_attention_heads'
    ] 
    param_str = '_'.join([f"{key}-{config[key]}" for key in params_to_include if key in config])
    full_experiment_name = param_str
    
    # Start MLflow run
    # Keep commented out when using hyperopt, since it has it's own mlflow run
    if LOGGING and TRAIN:
        #print("Train mlflow started")
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Starting MLflow run.")
        #mlflow.start_run()
        mlflow.start_run(run_name="validation_decoder_dnc" + full_experiment_name)

    # Define the device
    ##print(f"{datetime.now().strftime('%H:%M:%S')}: Defining the device.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.has_mps or torch.backends.mps.is_available() else "cpu"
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
    Path(f"{config['weights_path']}_{'decoder_dnc'}_{full_experiment_name}_weights").mkdir(parents=True, exist_ok=True)

    dataloader_save_path = Path(config['dataloader_save_path'])
    
    model = build_transformer(config).to(device)
    #print("model keys",model.state_dict().keys())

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
    

        # Log the parameter count to MLflow
        num_params = count_parameters(model)
        mlflow.log_param("num_params", num_params)
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Total number of parameters in the model: {num_params}")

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
        print(f"{datetime.now().strftime('%H:%M:%S')}:Error, no model to preload!")
    
    config['data_folders'] = config['val_dataloader_path']
    validation_dataloader, secondary_dataloader, tokenizer_src, tokenizer_tgt = get_ds_multiple_sources(config, load_existing = False)

    print("type(validation_dataloader)",type(validation_dataloader))
    tokenizer_src_file = dataloader_save_path / 'tokenizer_src.json'
    tokenizer_tgt_file = dataloader_save_path / 'tokenizer_tgt.json'
    #tokenizer_src = torch.load(tokenizer_src_file)
    tokenizer_src = Tokenizer.from_file(str(tokenizer_src_file))
    #tokenizer_tgt = torch.load(tokenizer_tgt_file)
    tokenizer_tgt = Tokenizer.from_file(str(tokenizer_tgt_file))

    
    
    #print(f"Current device index (ordinal)3: {device.index}")
    print(f"{datetime.now().strftime('%H:%M:%S')}: Starting validation.")
    #run_validation(model, validation_dataloader, tokenizer_src, config['max_sequence_length'], device=device, print_msg=lambda msg: batch_iterator.write(msg), global_step=global_step, dnc=dnc, writer=writer)
    
    dnc = model.get_dnc()
    
    run_validation(model, "decoder_dnc", validation_dataloader, tokenizer_src, config['max_sequence_length'], device=device, print_msg=print_msg, global_step=global_step, dnc=dnc, writer=writer)
    print(f"{datetime.now().strftime('%H:%M:%S')}: Validation ended.")    #os.environ["TOKENIZERS_PARALLELISM"] = "true"

    os.environ["TOKENIZERS_PARALLELISM"] = "true"   
    # End the MLflow run
    # Keep commented out when using hyperopt, since it has it's own mlflow run
    if LOGGING and TRAIN:
        #print(f"{datetime.now().strftime('%H:%M:%S')}: Ending MLflow run.")
        mlflow.end_run()

    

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
    #config['batch_size'] = 2
    #config.update(vars(args))
    train_model(config)
