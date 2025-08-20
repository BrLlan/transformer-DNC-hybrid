# validation.py

import torch
import torchmetrics
import os
from tqdm import tqdm
from config import get_config
import mlflow
from transformers import AutoTokenizer
from datetime import datetime

# Ensure to import necessary methods and classes
from utils import greedy_decode

# Additional imports
from torchmetrics.text.bert import BERTScore
# from torchmetrics.text.meteor import METEORScore
from torchmetrics.text.rouge import ROUGEScore
from sentence_transformers import SentenceTransformer
from nltk.translate.meteor_score import meteor_score
from nltk.metrics import edit_distance
import nltk

LOGGING = get_config()['LOGGING']

def log_time(metric_name, start=True):
        current_time = datetime.now().strftime("%H:%M:%S")
        if start:
            print(f"Starting {metric_name} test at {current_time}")
        else:
            print(f"Completed {metric_name} test at {current_time}")


def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step, writer, num_examples=2):
    # put model into evaluation mode
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    try:
        # get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80

    print("Validation runs")
    # no gradient calculation
    with torch.no_grad():
        log_time('Batches', start=True)
        for batch in validation_ds:
            count += 1
            # batch size, b, = 1
            encoder_input = batch["encoder_input"].to(device)  # (b, seq_len)
            encoder_mask = batch["encoder_mask"].to(device)  # (b, 1, 1, seq_len)

            # check that the batch size is 1
            #assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)
            log_time('model out', start=True)

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            # tokens back to text
            model_out_cloned = model_out.clone()  # Clone the original tensor
            model_out_text = tokenizer_tgt.decode(model_out_cloned.detach().cpu().numpy())
            log_time(' tokens back to text', start=True)

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)
            
        log_time('Batches End', start=False)


    # Now compute the metrics
    metrics_results = {}

    # CER
    log_time('CER', start=True)
    cer_value = torchmetrics.functional.char_error_rate(predicted, expected).item()
    metrics_results['cer'] = cer_value
    log_time('CER', start=False)

    # WER
    log_time('WER', start=True)
    wer_value = torchmetrics.functional.word_error_rate(predicted, expected).item()
    metrics_results['wer'] = wer_value
    log_time('WER', start=False)

    # BLEU
    log_time('BLEU', start=True)
    bleu_value = torchmetrics.functional.bleu_score(predicted, expected).item()
    metrics_results['bleu'] = bleu_value
    log_time('BLEU', start=False)

    # BERTScore
    log_time('BERTScore', start=True)
    bert_metric = BERTScore(model_name_or_path='bert-base-uncased', device=device)
    
    # Tokenize with truncation and padding
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    predicted_tokens = tokenizer(predicted, padding=True, truncation=True, max_length=512, return_tensors='pt')
    expected_tokens = tokenizer(expected, padding=True, truncation=True, max_length=512, return_tensors='pt')

    bert_scores = bert_metric(predicted_tokens, expected_tokens)
    bert_f1 = bert_scores['f1'].mean().item()
    metrics_results['bert_score'] = bert_f1
    log_time('BERTScore', start=False)

    # METEOR (using NLTK)
    log_time('METEOR', start=True)
    # Download necessary NLTK data
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

    # Tokenize the sentences into words
    pred_tokens = []
    exp_tokens = []
    for pred_word in predicted:
        pred_tokens.append(nltk.word_tokenize(pred_word))
    
    for exp_word in expected:
        exp_tokens.append(nltk.word_tokenize(exp_word))
    meteor_scores = [meteor_score([ref], pred) for pred, ref in zip(pred_tokens, exp_tokens)]
    meteor_score_mean = sum(meteor_scores) / len(meteor_scores)
    metrics_results['meteor'] = meteor_score_mean
    log_time('METEOR', start=False)

    # ROUGE
    log_time('ROUGE', start=True)
    rouge_metric = ROUGEScore()
    rouge_scores = rouge_metric(predicted, expected)
    rougeL_fmeasure = rouge_scores['rougeL_fmeasure'].mean().item()
    metrics_results['rougeL_fmeasure'] = rougeL_fmeasure
    log_time('ROUGE', start=False)

    # Embedding-based metrics (Cosine Similarity using SentenceTransformer)
    log_time('Cosine Similarity', start=True)
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    embeddings_pred = sbert_model.encode(predicted, convert_to_tensor=True)
    embeddings_ref = sbert_model.encode(expected, convert_to_tensor=True)
    cosine_scores = torch.nn.functional.cosine_similarity(embeddings_pred, embeddings_ref, dim=1)
    cosine_similarity_mean = cosine_scores.mean().item()
    metrics_results['cosine_similarity'] = cosine_similarity_mean
    log_time('Cosine Similarity', start=False)

    # Edit Distance (Levenshtein Distance)
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    distances = [edit_distance(p, e) for p, e in zip(predicted, expected)]
    average_distance = sum(distances) / len(distances)
    metrics_results['edit_distance'] = average_distance
    log_time('Edit Distance', start=False)

    # Lexical Diversity
    log_time('Lexical Diversity', start=True)
    def lexical_diversity(text):
        tokens = text.split()
        return len(set(tokens)) / len(tokens) if tokens else 0

    diversities = [lexical_diversity(output) for output in predicted]
    average_diversity = sum(diversities) / len(diversities)
    metrics_results['lexical_diversity'] = average_diversity
    log_time('Lexical Diversity', start=False)

    # Token Accuracy
    log_time('Token Accuracy', start=True)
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
    log_time('Token Accuracy', start=False)

    # POS Tag Similarity
    log_time('POS Tag Similarity', start=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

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

    pos_similarities = [pos_tag_similarity(p, e) for p, e in zip(predicted, expected)]
    average_pos_similarity = sum(pos_similarities) / len(pos_similarities)
    metrics_results['pos_tag_similarity'] = average_pos_similarity
    log_time('POS Tag Similarity', start=False)

    # Log metrics to MLflow
    if LOGGING:
        print("Logging validation metrics to MLflow")
        for metric_name, metric_value in metrics_results.items():
            mlflow.log_metric(f"validation_{metric_name}", metric_value, step=global_step)

    # Log metrics to TensorBoard
    if writer:
        for metric_name, metric_value in metrics_results.items():
            writer.add_scalar(f'validation/{metric_name}', metric_value, global_step)
        writer.flush()
