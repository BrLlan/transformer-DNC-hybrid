import mlflow
import torch
from decoder_language_metrics import calculate_metrics_and_log

# File containing language metrics
language_metrics_file = "decoder_language_metrics_file.txt"

# MLflow experiment name
mlflow_experiment_name = "Decoder Language Metrics Analysis"

# Define the device (use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Start MLflow session
def log_language_metrics_to_mlflow(file_path, device):
    try:
        # Set MLflow experiment name
        mlflow.set_experiment(mlflow_experiment_name)

        # Start an MLflow run
        with mlflow.start_run(run_name="Language Metrics Logging"):
            print(f"Logging language metrics from {file_path} to MLflow...")

            # Call the calculate_metrics_and_log function to log metrics
            calculate_metrics_and_log(file_path, device)

            print("Logging complete. Check MLflow for results.")

    except FileNotFoundError:
        print(f"File {file_path} not found. Ensure the training script has generated the file.")
    except Exception as e:
        print(f"An error occurred while logging metrics to MLflow: {str(e)}")
    finally:
        # End MLflow run (not strictly necessary due to `with` context)
        mlflow.end_run()

# Execute the logging function
if __name__ == "__main__":
    log_language_metrics_to_mlflow(language_metrics_file, device)
