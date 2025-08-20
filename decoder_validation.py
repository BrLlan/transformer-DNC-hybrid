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
from decoder_dataset import causal_mask
from utils import dnc_decoder_greedy_decode_batch
#from utils import greedy_decode_batch
from torchmetrics.text.bert import BERTScore
from torchmetrics.text.rouge import ROUGEScore
from sentence_transformers import SentenceTransformer
from nltk.translate.meteor_score import meteor_score
import nltk
from bert_score import score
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

import torch


def run_validation(model, model_name,validation_ds, tokenizer, max_len, device, print_msg, global_step, writer, dnc, num_examples=2):
    model.eval()
    source_texts = []
    expected = []
    predicted = []
    count = 0
    model_name = model_name
    #print("type device", type(device))
    #print(f"Current device index (ordinal)4: {device.index}")
    try:
        # Get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80
    # No gradient calculation
    with torch.no_grad():
        #log_time('Batches', start=True)
        total_questions = 0
        correct_answers = 0  # Initialize counter for correct answers
        for batch in validation_ds:
            #for key, value in batch.items() :
                #print (key)            
            
            #log_time('Batches', start=True)

            count += 1
            
            batch_size = batch["encoder_input"].size(0)
            total_questions += batch_size  # Count total number of questions
            #print(f"Current device index (ordinal)5: {device.index}")

            # Move inputs to device
            input_ids = batch["encoder_input"].to(device)  # (batch_size, seq_len)
            attention_mask = batch["encoder_mask"].to(device)  # (batch_size, seq_len)

            #print("input_ids",input_ids)

            # Get source and target texts
            source_text_batch = batch["src_text"]  # List of strings
            target_text_batch = batch["tgt_text"]  # List of strings


            
            # Perform decoding for the batch
            decoded_sequences = dnc_decoder_greedy_decode_batch(model, input_ids,attention_mask, tokenizer,max_len, device , dnc)
              
            # Decode model outputs to text
            model_out_texts = [
                tokenizer.decode(seq, skip_special_tokens=True)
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

            
            

        # Optionally print some examples
        for i in range(min(num_examples, batch_size)):
        #for i in range(4):
            print_msg('-' * console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text_batch[i]}")
            print_msg(f"{f'TARGET: ':>12}{target_text_batch[i]}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_texts[i]}")

        ##log_time('tokens back to text', start=False)

        #log_time('Batches End', start=False)
 
    
        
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

    # POS Tag Similarity
    #log_time('POS Tag Similarity', start=True)
    #nltk.download('averaged_perceptron_tagger_eng', quiet=True)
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
    artifact_file_path = f"{model_name}_source_expected_predicted.txt"
    print("artifact_file_path",artifact_file_path)

    # Write the source, expected, and predicted texts to the file
    with open(artifact_file_path, 'w') as artifact_file:
        artifact_file.write(f"Experiment: {experiment_name}\n\n")
        for i, (src, exp, pred) in enumerate(zip(source_texts, expected, predicted)):
            artifact_file.write(f"Sample {i + 1}:\n")
            artifact_file.write(f"  Source: {src}\n")
            artifact_file.write(f"  Expected: {exp}\n")
            artifact_file.write(f"  Predicted: {pred}\n")
            artifact_file.write("\n")  # Add a blank line for readability

    print(mlflow.get_experiment_by_name('experiment_name'))
    # Log the file as an artifact in MLflow
    mlflow.log_artifact(artifact_file_path)
