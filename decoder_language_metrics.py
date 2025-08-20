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
#print(f"Using device: {device}")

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
            r"Decoder Input: .*?\n"
            r"Model Output \(Decoded\): (.*?)\n"
            r"Label: (.*?)\n"
        )
        
        matches = re.findall(pattern, data, re.DOTALL)
        
        for match in matches:
            model_output, label = match
            predicted.append(model_output.strip())      # Append to predicted
            expected.append(label.strip())              # Append to expected

    return source_texts, expected, predicted

# Main function to calculate metrics and log to MLflow
def calculate_metrics_and_log(file_path, device):
    # Parse the examples

    # Now compute the metrics
    metrics_results = {}
    
    source_texts, expected, predicted = parse_examples_to_lists(file_path)

    print("Expected size:", len(predicted))

    # Load tokenizers and models for embeddings
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    # METEOR (using NLTK)
    log_time('METEOR', start=True)
    nltk.download('wordnet', quiet=True)
    meteor_scores = [meteor_score([nltk.word_tokenize(ref)], nltk.word_tokenize(pred)) for pred, ref in zip(predicted, expected)]    
    meteor_score_mean = sum(meteor_scores) / len(meteor_scores)
    metrics_results['meteor'] = meteor_scores
    log_time('METEOR', start=False)

    # ROUGE Score
    rouge_metric = ROUGEScore()

    # Store individual scores
    rougeL_fmeasure_per_pair = []

    # Loop through each predicted-reference pair
    for pred, ref in zip(predicted, expected):
        # Compute ROUGE scores for the single pair
        pair_scores = rouge_metric([pred], [ref])
        rougeL_fmeasure_per_pair.append(pair_scores['rougeL_fmeasure'].item())

    metrics_results['rougeL_fmeasure'] = rougeL_fmeasure_per_pair
    log_time('ROUGEScore', start=False)

    # Embedding-based metrics (Cosine Similarity using SentenceTransformer)
    embeddings_pred = sbert_model.encode(predicted, convert_to_tensor=True, device=device)
    embeddings_ref = sbert_model.encode(expected, convert_to_tensor=True, device=device)

    cosine_scores = torch.nn.functional.cosine_similarity(embeddings_pred, embeddings_ref, dim=1)
    cosine_similarity_mean = cosine_scores.mean().item()
    metrics_results['cosine_similarity'] = cosine_scores.tolist()
    log_time('Cosine Similarity', start=False)

    # Edit Distance
    log_time('Edit Distance', start=True)
    distances = [edit_distance(p, e) for p, e in zip(predicted, expected)]
    average_distance = sum(distances) / len(distances) if distances else 0
    metrics_results['edit_distance'] = distances
    log_time('Edit Distance', start=False)

    # Lexical Diversity
    log_time('Lexical Diversity', start=True)
    diversities = [lexical_diversity(output) for output in predicted]
    metrics_results['lexical_diversity'] = diversities
    log_time('Lexical Diversity', start=False)

    # Token Accuracy
    log_time('Token Accuracy', start=True)
    token_accuracies = []
    for pred, exp in zip(predicted, expected):
        pred_tokens = pred.split()
        exp_tokens = exp.split()
        min_len = min(len(pred_tokens), len(exp_tokens))
        correct_tokens = sum(1 for i in range(min_len) if pred_tokens[i] == exp_tokens[i])
        token_accuracy = correct_tokens / min_len if min_len > 0 else 0
        token_accuracies.append(token_accuracy)
    metrics_results['token_accuracy'] = token_accuracies
    log_time('Token Accuracy', start=False)

    # POS Tag Similarity
    log_time('POS Tag Similarity', start=True)
    pos_similarities = [pos_tag_similarity(p, e) for p, e in zip(predicted, expected)]
    metrics_results['pos_tag_similarity'] = pos_similarities
    log_time('POS Tag Similarity', start=False)

    # Log metrics to MLflow
    if LOGGING:
        for metric_name, metric_values in metrics_results.items():
            if isinstance(metric_values, list):
                for idx, metric_value in enumerate(metric_values):
                    mlflow.log_metric(f"validation_{metric_name}", metric_value, step=idx)
