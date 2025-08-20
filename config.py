from pathlib import Path

def get_config():
    config = {
        "batch_size": 32,
        "num_epochs": 2,
        'use_percentage': 10,
        "learning_rate": 10**-4,
        "embedding_size": 256,
        "num_attention_heads": 8,
        "num_encoder_layers": 6,
        "num_decoder_layers": 6,
        "dim_feedforward": 2048,
        "dropout_rate": 0.1,
        "weight_decay": 0.01,
        "optimizer_type": "Adam",
        "gradient_clipping": 1.0,
        "positional_encoding_type": "sinusoidal",
        "attention_dropout_rate": 0.1,
        "attention_type": "scaled_dot_product",
        "vocabulary_size": 30000,
        "max_sequence_length": 350,
        "label_smoothing": 0.05,
        "beam_size": 5,
        "layer_normalization_type": "pre-layer",
        "initialization_method": "xavier",
        "lang_src": "en",
        "lang_tgt": "it",
        "weights_path": "/path/to/your/parquet_test_data/",
        "model_basename": "tmodel_",
        # for restarting training
        "preload": "latest",  # options: 'latest', 'specific_file', None
        "tokenizer_file": "tokenizer_{0}.json",
        # for tensorboard
        "experiment_name": "runs/tmodel",
        'dataloader_save_path': '/path/to/your/dataloaders',
        'base_path': '/path/to/the/folder/containing/Transformer',
        'output_directory': '/path/to/your/Transformer',
        'metrics_file_path': "/path/to/your/Transformer/validation_metrics.txt",
        'train_dataloader': "/path/to/your/dataloaders/train_dataloader.pth",
        'test_dataloader': "/path/to/your/mmlu_subjects_no_headers/test_train_dataloader.pth",
        'input_folder_mmlu': "/path/to/your/train_dataloader.pth",
        'output_folder_mmlu': "/path/to/your/mmlu_subjects_no_headers/test_train_dataloader.pth",
        'pd.read_parquet':"/path/to/your/Arc/test-00000-of-00001(2).parquet",
        'ARC_path':"/path/to/your/Arc",
        'save_path_mmlu': "/path/to/your/mmlu_subjects_no_headers/filtered_test_dataloader.pth",
        'save_path_hellaswag':'/path/to/your/Hellaswag/CSVs',
        'arrow_dataset_path':"/path/to/your/MMLU/mmlu_dataset",
        'output_csv_folder':"/path/to/your/MMLU/mmlu_subjects_no_headers",
        'path_to_your_parquet_file':"/path/to/your/parquet_test_data/CC-MAIN-20240412101354-20240412131354-00001.parquet",
        

    
        #'data_folders': ['parquet_test_data'],
        #'data_folders': ['MMLU/mmlu_subjects_no_headers'],
        #'data_folders': ['Hellaswag/CSVs'],
        'data_folders': ['Arc'],
        'data_sources': ['MMLU/data/dev/anatomy_dev.parquet', 'MMLU/data/dev/astronomy_dev.parquet'
                     , 'parquet_test_data/CC-MAIN-20240412101354-20240412131354-00000.parquet'],
        #Concatenated with base path later
        'val_dataloader_path': 'Validation_Set/arc_validation',        
        'line_selection': {
            'anatomy_dev.parquet': 'even',
            'astronomy_dev.parquet': 'odd'
        },
        'file_weights': {
            'anatomy_dev.parquet': 80,  # Weight this file twice as heavily
            'astronomy_dev.parquet': 1
        },
        'use_percentage': 100,
        "LOGGING": True,
        'parquet_path': '/path/to/your/parquet_test_data/ds_raw.parquet',
        'data_folder_paths': ['/path/to/your/parquet_test_data'],

        # Note: 0 sets the seed to torch's initial seed
        "random_seed": 10,

        # Controller configurations
        # Must be three time word/embedding size
        "DNC_hidden_size": 768,
        "DNC_num_layers": 1,
        "dnc_iterations": 3,

        # Memory configurations
        "DNC_memory_size": 350,
        #Has to be identical to embedding_size
        "DNC_word_size": 256,
        "DNC_num_writes": 8,
        "DNC_num_reads": 32,
        "epsilon": 1e-6,

	#Loop configuration
	'dnc_max_iterations': 10,       # Maximum number of DNC iterations
        'decision_threshold': 0.5,      # Threshold for the decision gate
    }
    return config


