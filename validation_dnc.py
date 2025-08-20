# validation.py

import torch
import torchmetrics
import os
from tqdm import tqdm
from config import get_config
import mlflow
from transformers import AutoTokenizer
from datetime import datetime
from Levenshtein import distance as edit_distance
import multiprocessing as mp

# Ensure to import necessary methods and classes
from utils import dnc_greedy_decode_batch

# Additional imports
from torchmetrics.text.bert import BERTScore
from bert_score import score
# from torchmetrics.text.meteor import METEORScore
from torchmetrics.text.rouge import ROUGEScore
from sentence_transformers import SentenceTransformer
from nltk.translate.meteor_score import meteor_score
from nltk.metrics import edit_distance
import nltk
from config import get_config

LOGGING = get_config()['LOGGING']
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def log_time(metric_name, start=True):
        current_time = datetime.now().strftime("%H:%M:%S")
        if start:
            print(f"Starting {metric_name} test at {current_time}")
        else:
            print(f"Completed {metric_name} test at {current_time}")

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

def run_validation_testing(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step, writer, dnc, num_examples=2):
    # Debugging Logs
    print("\nStarting validation...")
    print(f"Max sequence length: {max_len}")
    print(f"Device: {device}")

    # Put model into evaluation mode
    model.eval()

    # Initialize tracking variables
    source_texts, expected, predicted = [], [], []
    total_questions, correct_answers = 0, 0

    try:
        console_width = int(os.popen('stty size', 'r').read().split()[1])
    except Exception:
        console_width = 80

    with torch.no_grad():
        for batch_idx, batch in enumerate(validation_ds):
            # Debug: Print batch index
            print(f"\nProcessing batch {batch_idx + 1}/{len(validation_ds)}...")

            # Get batch size and increment counters
            batch_size = batch["encoder_input"].size(0)
            total_questions += batch_size
            print(f"Batch size: {batch_size}")

            # Move data to the device
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            # Debug: Print shapes
            print(f"Encoder input shape: {encoder_input.shape}")
            print(f"Encoder mask shape: {encoder_mask.shape}")

            # Perform decoding
            decoded_sequences = dnc_greedy_decode_batch(
                model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device, dnc
            )

            # Debug: Print a sample of decoded sequences
            print(f"Decoded sequences (sample): {decoded_sequences[:3]}")

            # Retrieve texts
            source_text_batch = batch["src_text"]
            target_text_batch = batch["tgt_text"]

            # Decode predictions to text
            model_out_texts = [
                tokenizer_tgt.decode(seq, skip_special_tokens=True)
                for seq in decoded_sequences
            ]

            # Debug: Print the first source, target, and prediction for this batch
            print_msg('-' * console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text_batch[0]}")
            print_msg(f"{f'TARGET: ':>12}{target_text_batch[0]}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_texts[0]}")

            # Append to overall results
            source_texts.extend(source_text_batch)
            expected.extend(target_text_batch)
            predicted.extend(model_out_texts)

            # Calculate accuracy for this batch
            for pred, exp in zip(model_out_texts, target_text_batch):
                if pred.strip() == exp.strip():
                    correct_answers += 1

        # Compute overall accuracy
        accuracy = correct_answers / total_questions if total_questions > 0 else 0
        print(f"\nValidation Accuracy: {accuracy:.4f}")

def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step, writer, dnc ,num_examples=2):
    #log_time('Start validation', start=True)
    
    # Put model into evaluation mode
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    try:
        # Get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80

    #print("Validation runs")
    # No gradient calculation
    with torch.no_grad():
        #log_time('Batches', start=True)
        total_questions = 0
        correct_answers = 0  # Initialize counter for correct answers
        for batch in validation_ds:
            #log_time('Batches', start=True)

            count += 1
            batch_size = batch["encoder_input"].size(0)
            total_questions += batch_size  # Count total number of questions

            # Move inputs to device
            encoder_input = batch["encoder_input"].to(device)  # (batch_size, seq_len)
            encoder_mask = batch["encoder_mask"].to(device)    # (batch_size, 1, 1, seq_len)
            
            decoded_sequences = dnc_greedy_decode_batch(
                model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device, dnc
            )
            #log_time('model out', start=True)

            # Get source and target texts
            source_text_batch = batch["src_text"]  # List of strings
            target_text_batch = batch["tgt_text"]  # List of strings (correct answers)

            model_out_texts = [
                tokenizer_tgt.decode(seq, skip_special_tokens=True)
                for seq in decoded_sequences
            ]
            # Append batch results to lists
            source_texts.extend(source_text_batch)
            expected.extend(target_text_batch)
            predicted.extend(model_out_texts)

            # Calculate number of correct answers in the current batch
            for pred, exp in zip(model_out_texts, target_text_batch):
                if pred.strip() == exp.strip():  # Compare predicted and expected answers
                    correct_answers += 1

        
    # Compute overall accuracy
    accuracy = correct_answers / total_questions if total_questions > 0 else 0
    
    # Print accuracy
    print(f"Total Questions: {total_questions}")
    print(f"Correct Answers: {correct_answers}")
    print(f"Accuracy: {accuracy:.4f}")

    # Store accuracy in the metrics results
    metrics_results = {}
    metrics_results['accuracy'] = accuracy


    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    predicted_tokens = tokenizer(predicted, padding=True, truncation=True, max_length=512, return_tensors='pt')
    expected_tokens = tokenizer(expected, padding=True, truncation=True, max_length=512, return_tensors='pt')


    # BERTScore

    #log_time('BERTScore', start=True)
    bert_metric = BERTScore(model_name_or_path='bert-base-uncased', device=device)
    bert_scores = score(predicted,expected, lang='en')
    #bert_f1 = bert_scores['f1'].mean().item()
    bert_f1 = bert_scores[2].mean().item()
    metrics_results['bert_score'] = bert_f1
    #log_time('BERTScore', start=False)

    nltk.download('wordnet', quiet=True)
    meteor_scores = [meteor_score([nltk.word_tokenize(ref)], nltk.word_tokenize(pred)) for pred, ref in zip(predicted, expected)]    
    #meteor_scores = [meteor_score([ref], pred) for pred, ref in zip(predicted, expected)]
    meteor_score_mean = sum(meteor_scores) / len(meteor_scores)
    metrics_results['meteor'] = meteor_score_mean
    #log_time('METEOR', start=False)

    # ROUGE Score
    #log_time('ROUGE', start=True)
    rouge_metric = ROUGEScore()
    rouge_scores = rouge_metric(predicted, expected)
    #rougeL_fmeasure = rouge_scores['rougeL_fmeasure'].item()    
    rougeL_fmeasure = rouge_scores['rougeL_fmeasure'].mean().item()
    metrics_results['rougeL_fmeasure'] = rougeL_fmeasure
    #log_time('ROUGE', start=False)

    # Embedding-based metrics (Cosine Similarity using SentenceTransformer)
    #log_time('Cosine Similarity', start=True)
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    embeddings_pred = sbert_model.encode(predicted, convert_to_tensor=True)
    embeddings_ref = sbert_model.encode(expected, convert_to_tensor=True)
    cosine_scores = torch.nn.functional.cosine_similarity(embeddings_pred, embeddings_ref, dim=1)
    cosine_similarity_mean = cosine_scores.mean().item()
    metrics_results['cosine_similarity'] = cosine_similarity_mean
    #log_time('Cosine Similarity', start=False)

    # Use multiprocessing to calculate edit distance across the entire predicted and expected lists
    with mp.Pool(mp.cpu_count()) as pool:
        distances = pool.starmap(edit_distance, zip(predicted, expected))

    average_distance = sum(distances) / len(distances) if distances else 0
    metrics_results['edit_distance'] = average_distance
    #log_time('Edit Distance', start=False)

    # Lexical Diversity
    #log_time('Lexical Diversity', start=True)

    diversities = [lexical_diversity(output) for output in predicted]
    #average_diversity = sum(diversities) / len(diversities) if diversities else 0
    average_diversity = sum(diversities) / len(diversities)
    metrics_results['lexical_diversity'] = average_diversity
    #log_time('Lexical Diversity', start=False)

    # Token Accuracy
    #log_time('Token Accuracy', start=True)
    total_tokens = 0
    correct_tokens = 0
    for pred, exp in zip(predicted, expected):
        pred_tokens = pred.split()
        exp_tokens = exp.split()
        min_len = min(len(pred_tokens), len(exp_tokens))
        total_tokens += min_len
        correct_tokens += sum(1 for i in range(min_len) if pred_tokens[i] == exp_tokens[i])
    token_accuracy = correct_tokens / total_tokens if total_tokens else 0
    metrics_results['token_accuracy'] = token_accuracy
    #log_time('Token Accuracy', start=False)

    nltk.download('averaged_perceptron_tagger', quiet=True)
    
    # Use multiprocessing for POS tagging similarity
    with mp.Pool(mp.cpu_count()) as pool:
        pos_similarities = pool.starmap(pos_tag_similarity, zip(predicted, expected))

    # Calculate the average POS tag similarity
    average_pos_similarity = sum(pos_similarities) / len(pos_similarities)
    metrics_results['pos_tag_similarity'] = average_pos_similarity

    # Store metrics in a text file and log it as an artifact
    experiment_name = get_config().get('experiment_name')
    metrics_file_path = get_config()['metrics_file_path']
    with open(metrics_file_path, 'w') as metrics_file:
        metrics_file.write(f"Experiment: {experiment_name}\n\n")
        for metric_name, metric_value in metrics_results.items():
            metrics_file.write(f"{metric_name}: {metric_value:.4f}\n")


    # Log the metrics file as an artifact in MLflow
    mlflow.log_artifact(metrics_file_path)


    # Specify the output file name
    artifact_file_path = f"dnc_source_expected_predicted.txt"

    # Clean up the local file after logging to avoid clutter
    #os.remove(output_file_path)"""

    # Write the source, expected, and predicted texts to the file
    with open(artifact_file_path, 'w') as artifact_file:
        artifact_file.write(f"Experiment: {experiment_name}\n\n")
        for i, (src, exp, pred) in enumerate(zip(source_texts, expected, predicted)):
            artifact_file.write(f"Sample {i + 1}:\n")
            artifact_file.write(f"  Source: {src}\n")
            artifact_file.write(f"  Expected: {exp}\n")
            artifact_file.write(f"  Predicted: {pred}\n")
            artifact_file.write("\n")  # Add a blank line for readability

    #print(mlflow.get_experiment_by_name('experiment_name'))
    # Log the file as an artifact in MLflow
    mlflow.log_artifact(artifact_file_path)
