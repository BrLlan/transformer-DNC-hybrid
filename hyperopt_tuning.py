import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import mlflow
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, STATUS_FAIL
import logging
import time
#from train import run_train
from train_dncv1 import run_train
from config import get_config
from get_ds_multiple_sources import get_ds_multiple_sources
from get_ds_opus_books import get_ds_opus_books

from contextlib import nullcontext

logging.basicConfig(level=logging.INFO)

# Load the base config
base_config = get_config()

def objective(params):
    with mlflow.start_run() if base_config.get("LOGGING", True) else nullcontext():
        # Update the existing config dictionary with the parameters
        config = base_config.copy()
        config.update({
            'learning_rate': params['learning_rate'],
            'batch_size': params['batch_size'],
            'embedding_size': params['embedding_size'],
            'num_attention_heads': params['num_attention_heads'],
            'num_encoder_layers': params['num_encoder_layers'],
            'num_decoder_layers': params['num_decoder_layers'],
            #'dim_feedforward': params['dim_feedforward'],
            #'dropout_rate': params['dropout_rate'],
            #'label_smoothing': params['label_smoothing'],
            #'max_sequence_length': params['max_sequence_length'],
            'num_epochs': params['num_epochs'],
            # Include DNC parameters
            'DNC_hidden_size': params['DNC_hidden_size'],
            'DNC_num_layers': params['DNC_num_layers'],
            'dnc_iterations': params['dnc_iterations'],
            'DNC_memory_size': params['DNC_memory_size'],
            'DNC_word_size': params['DNC_word_size'],
            'DNC_num_writes': params['DNC_num_writes'],
            'DNC_num_reads': params['DNC_num_reads'],
            'epsilon': params['epsilon'],
        })

      

        # Log parameters if logging is enabled
        if base_config.get("LOGGING", False):
            mlflow.log_params(params)
        
        try:
            # Call the train function directly
            logging.info("Starting training with params: %s", params)
            print("before train")
            start_time = time.time()  # Start the interval timer
            print(f"Batch size in hyperopt run: {params['batch_size']}, {config['batch_size']}")
            accuracy = run_train(config)
            end_time = time.time()  # End the interval timer
            print("after train")

            # Calculate the elapsed time for this interval
            interval_time = end_time - start_time
            logging.info(f"Elapsed time for this interval: {interval_time:.2f} seconds")
            logging.info(f"Completed trial with params: {params} and accuracy: {accuracy}")
            print(f"Completed trial with accuracy: {accuracy}")

            # Log the accuracy if logging is enabled
            if base_config.get("LOGGING", True):
                mlflow.log_metric('accuracy', accuracy)
            return {'loss': -accuracy, 'status': STATUS_OK}

        except Exception as e:
            logging.error("Training failed with exception: %s", str(e))
            # Return STATUS_FAIL to indicate the trial failed
            return {'loss': float('inf'), 'status': STATUS_FAIL}
        finally:
            if base_config.get("LOGGING", True):
                mlflow.end_run()  # Ensure the run is ended

def main():
    search_space = {
        'learning_rate': hp.choice('learning_rate', [0.0001, 0.001, 0.00001]),
        'batch_size': hp.choice('batch_size', [64, 128]),  # Adjust based on your GPU memory
        'embedding_size': hp.choice('embedding_size', [256, 512]),
        'num_attention_heads': hp.choice('num_attention_heads', [8, 16]),
        'num_encoder_layers': hp.choice('num_encoder_layers', [6]),
        'num_decoder_layers': hp.choice('num_decoder_layers', [6]),
        'dim_feedforward': hp.choice('dim_feedforward', [2048]),
        'num_epochs': hp.choice('num_epochs', [2, 3]),
        # DNC parameters
        'DNC_hidden_size': hp.choice('DNC_hidden_size', [128, 256, 512]),
        'DNC_num_layers': hp.choice('DNC_num_layers', [1, 2]),
        'dnc_iterations': hp.choice('dnc_iterations', [1, 3, 5]),
        'DNC_memory_size': hp.choice('DNC_memory_size', [8, 16, 32]),
        'DNC_word_size': hp.choice('DNC_word_size', [64, 128, 256]),
        'DNC_num_writes': hp.choice('DNC_num_writes', [1, 2]),
        'DNC_num_reads': hp.choice('DNC_num_reads', [1, 2, 4]),
        'epsilon': hp.choice('epsilon', [1e-6, 1e-7, 1e-8]),
    }


    
    trials = Trials()

    start_time = time.time() # Start the total timer
    best = fmin(fn=objective, space=search_space, algo=tpe.suggest, max_evals=60, trials=trials)
    end_time = time.time() # End the total timer

    total_elapsed_time = end_time - start_time # Calculate the total elapsed time
    logging.info(f"Total elapsed time: {total_elapsed_time:.2f} seconds")

    # Map indices back to actual values
    best_mapped = {
        'learning_rate': [0.0001, 0.001, 0.00001][best['learning_rate']],
        'batch_size': [64, 128][best['batch_size']],
        'embedding_size': [256, 512][best['embedding_size']],
        'num_attention_heads': [8, 16][best['num_attention_heads']],
        'num_encoder_layers': [6][best['num_encoder_layers']],
        'num_decoder_layers': [6][best['num_decoder_layers']],
        'dim_feedforward': [1024, 2048][best['dim_feedforward']],
        #'dropout_rate': [0.1, 0.2][best['dropout_rate']],
        #'label_smoothing': [0.0, 0.1][best['label_smoothing']],
        'num_epochs': [2, 3][best['num_epochs']],
        # DNC parameters
        'DNC_hidden_size': [128, 256, 512][best['DNC_hidden_size']],
        'DNC_num_layers': [1, 2][best['DNC_num_layers']],
        'dnc_iterations': [1, 3, 5][best['dnc_iterations']],
        'DNC_memory_size': [8, 16, 32][best['DNC_memory_size']],
        'DNC_word_size': [64, 128, 256][best['DNC_word_size']],
        'DNC_num_writes': [1, 2][best['DNC_num_writes']],
        'DNC_num_reads': [1, 2, 4][best['DNC_num_reads']],
        'epsilon': [1e-6, 1e-7, 1e-8][best['epsilon']],
    }
    logging.info(f"Best hyperparameters: {best_mapped}")

    # Print details of all trials
    for i, trial in enumerate(trials.trials):
        logging.info(f"Trial {i}: {trial}")

if __name__ == "__main__":
    main()


