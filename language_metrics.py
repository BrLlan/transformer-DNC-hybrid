# language_metrics.py

import re
import torch
import torchmetrics
import mlflow
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from nltk.translate.meteor_score import meteor_score
from nltk.metrics import edit_distance
import nltk
from config import get_config
from torchmetrics.text.rouge import ROUGEScore
from sentence_transformers import SentenceTransformer
from nltk.translate.meteor_score import meteor_score
from nltk.metrics import edit_distance
from torchmetrics.text.bert import BERTScore
import multiprocessing as mp
import os
from datetime import datetime

# Ensure necessary downloads for NLTK
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('wordnet', quiet=True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

LOGGING = get_config()['LOGGING']

# Detect the GPU device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def log_time(metric_name, start=True):
        current_time = datetime.now().strftime("%H:%M:%S")
        if start:
            print(f"Starting {metric_name} test at {current_time}")
        else:
            print(f"Completed {metric_name} test at {current_time}")


# Define helper functions for POS tag similarity and lexical diversity
def pos_tag_similarity(pred, ref):
    pred_tokens = nltk.word_tokenize(pred)
    ref_tokens = nltk.word_tokenize(ref)
    pred_tags = [tag for word, tag in nltk.pos_tag(pred_tokens)]
    ref_tags = [tag for word, tag in nltk.pos_tag(ref_tokens)]
    min_len = min(len(pred_tags), len(ref_tags))
    if min_len == 0:
        return 0
    match_count = sum(1 for i in range(min_len) if pred_tags[i] == ref_tags[i])
    return match_count / min_len

def lexical_diversity(text):
    tokens = text.split()
    return len(set(tokens)) / len(tokens) if tokens else 0

# Function to parse examples from the file
def parse_examples(file_path):
    examples = []
    with open(file_path, 'r') as file:
        data = file.read()
        
        # Regular expression to match each example in the file
        pattern = r"Batch \d+, Example \d+:\nEncoder Input: (.*?)\nDecoder Input: .*?\nModel Output \(Decoded\): (.*?)\nLabel: (.*?)\n"
        matches = re.findall(pattern, data, re.DOTALL)
        
        for match in matches:
            encoder_input, model_output, label = match
            examples.append({
                "encoder_input": encoder_input.strip(),
                "model_output": model_output.strip(),
                "label": label.strip()
            })
    return examples

def parse_examples_to_lists(file_path):
    source_texts = []
    expected = []
    predicted = []

    with open(file_path, 'r') as file:
        data = file.read()
        
        # Regular expression to match each example in the file
        pattern = (
            r"Epoch \d+, Batch \d+, Example \d+:\n"
            r"Encoder Input: (.*?)\n"
            r"Decoder Input: .*?\n"
            r"Model Output \(Decoded\): (.*?)\n"
            r"Label: (.*?)\n"
        )
        
        matches = re.findall(pattern, data, re.DOTALL)
        
        for match in matches:
            encoder_input, model_output, label = match
            source_texts.append(encoder_input.strip())  # Append to source_texts
            predicted.append(model_output.strip())      # Append to predicted
            expected.append(label.strip())              # Append to expected

    return source_texts, expected, predicted

# Main function to calculate metrics and log to MLflow
def calculate_metrics_and_log(file_path, device):

    
    # Now compute the metrics
    metrics_results = {}

    source_texts, expected, predicted = parse_examples_to_lists(file_path)

    print("exopected", len(predicted))

    # Load tokenizers and models for embeddings
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    
    #predicted_tokens = tokenizer(predicted, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
    #expected_tokens = tokenizer(expected, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)


  
    # METEOR (using NLTK)
    nltk.download('wordnet', quiet=True)
    meteor_scores = [meteor_score([nltk.word_tokenize(ref)], nltk.word_tokenize(pred)) for pred, ref in zip(predicted, expected)]    
    #meteor_scores = [meteor_score([ref], pred) for pred, ref in zip(predicted, expected)]
    meteor_score_mean = sum(meteor_scores) / len(meteor_scores)
    #metrics_results['meteor'] = meteor_score_mean
    metrics_results['meteor'] = meteor_scores
    #log_time('METEOR', start=False)


    rouge_metric = ROUGEScore()

    # Store individual scores
    rougeL_fmeasure_per_pair = []

    # Loop through each predicted-reference pair
    for pred, ref in zip(predicted, expected):
        # Compute ROUGE scores for the single pair
        pair_scores = rouge_metric([pred], [ref])
        
        # Extract ROUGE-L F-measure for the pair
        rougeL_fmeasure_per_pair.append(pair_scores['rougeL_fmeasure'].item())

    # Save the per-pair ROUGE-L F-measure scores
    metrics_results['rougeL_fmeasure'] = rougeL_fmeasure_per_pair

    # Embedding-based metrics (Cosine Similarity using SentenceTransformer)
    embeddings_pred = sbert_model.encode(predicted, convert_to_tensor=True, device=device)
    embeddings_ref = sbert_model.encode(expected, convert_to_tensor=True, device=device)
    cosine_scores = torch.nn.functional.cosine_similarity(embeddings_pred, embeddings_ref, dim=1)
    cosine_similarity_mean = cosine_scores.mean().item()
    #metrics_results['cosine_similarity'] = cosine_similarity_mean
    metrics_results['cosine_similarity'] = cosine_scores.tolist()
    #log_time('Cosine Similarity', start=False)

    # Edit Distance (Levenshtein Distance)
 
    # Use multiprocessing to calculate edit distance across the entire predicted and expected lists
    with mp.Pool(mp.cpu_count()) as pool:
        distances = pool.starmap(edit_distance, zip(predicted, expected))

    # Compute the final average edit distance
    """#log_time('Edit Distance', start=True)
    total_distance = sum(distances)
    total_samples = len(distances)
    average_distance = total_distance / total_samples if total_samples else 0
    """
    average_distance = sum(distances) / len(distances) if distances else 0
    #metrics_results['edit_distance'] = average_distance
    metrics_results['edit_distance'] = distances
    #log_time('Edit Distance', start=False)

    # Lexical Diversity
    #log_time('Lexical Diversity', start=True)

    diversities = [lexical_diversity(output) for output in predicted]
    #average_diversity = sum(diversities) / len(diversities) if diversities else 0
    average_diversity = sum(diversities) / len(diversities)
    #metrics_results['lexical_diversity'] = average_diversity
    metrics_results['lexical_diversity'] = diversities
    #log_time('Lexical Diversity', start=False)


    # Initialize a list to store token accuracy per pair
    token_accuracies = []

    # Loop through each prediction-reference pair
    for pred, exp in zip(predicted, expected):
        pred_tokens = pred.split()  # Tokenize predicted sentence
        exp_tokens = exp.split()    # Tokenize reference sentence
        min_len = min(len(pred_tokens), len(exp_tokens))  # Use the shorter length for comparison

        # Calculate correct tokens for this pair
        correct_tokens = sum(1 for i in range(min_len) if pred_tokens[i] == exp_tokens[i])
        token_accuracy = correct_tokens / min_len if min_len > 0 else 0  # Avoid division by zero

        # Append this pair's token accuracy to the list
        token_accuracies.append(token_accuracy)

    # Store the per-pair token accuracies in metrics_results
    metrics_results['token_accuracy'] = token_accuracies

    #metrics_results['token_accuracy'] = token_accuracy
    #log_time('Token Accuracy', start=False)

    # POS Tag Similarity
    #log_time('POS Tag Similarity', start=True)
    #nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    

    # Use multiprocessing for POS tagging similarity
    with mp.Pool(mp.cpu_count()) as pool:
        pos_similarities = pool.starmap(pos_tag_similarity, zip(predicted, expected))

    # Calculate the average POS tag similarity
    average_pos_similarity = sum(pos_similarities) / len(pos_similarities)
    #metrics_results['pos_tag_similarity'] = average_pos_similarity
    metrics_results['pos_tag_similarity'] = pos_similarities


    # Log metrics to MLflow
    if LOGGING:
        # Iterate through each metric in metrics_results
        for metric_name, metric_values in metrics_results.items():
            if not isinstance(metric_values, list):
                # Print the name of the metric that is not a list for debugging
                print(f"Metric '{metric_name}' is not a list. Its type is: {type(metric_values)}")
    
            for idx, metric_value in enumerate(metric_values):
                # Log each metric value using idx as the step
                mlflow.log_metric(f"validation_{metric_name}", metric_value, step=idx)


if __name__ == "__main__":
    # Run the metrics calculation and logging
    file_path = "train_decoded_outputs.txt"
    calculate_metrics_and_log(file_path, device)
