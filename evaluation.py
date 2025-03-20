import os
import json
import argparse
from utils import *

import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter

import warnings
warnings.filterwarnings("ignore")


def read_json(path: str):
    try:
        with open(path, encoding='utf-8') as file:
            data= json.load(file)
    except:
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
    
    return data


def make_directory(directory: str) -> str:
    try:
        if not os.path.isdir(directory):
            os.makedirs(directory)
            msg = f"Create directory {directory}"

        else:
            msg = f"{directory} already exists"

    except OSError as e:
        msg = f"Fail to create directory {directory} {e}"

    return msg


def get_numbers(article, find_number):
    number_span = find_number(article, deduplication=False)
    try:
        nums, _ = zip(*number_span)
    except:
        nums = []

    return nums


def evaluate_metrics(prediction, label):
    # Accuracy
    accuracy = len(set(prediction) & set(label)) / len(label)

    prediction_counter = Counter(prediction)
    label_counter = Counter(label)

    # Precision
    true_positive = sum((prediction_counter & label_counter).values())
    precision = true_positive / len(prediction) if len(prediction) > 0 else 0
    
    # Recall
    recall = true_positive / len(label)
    
    # F1 Score
    if precision + recall > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0
    
    return accuracy, precision, recall, f1_score  


def do_eval(gold_label_list, target_article_list, find_number):
    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    for gold_label, target_article in tqdm(zip(gold_label_list, target_article_list), total=len(gold_label_list)):
        target_nums = get_numbers(target_article, find_number)
        accuracy, precision, recall, f1 = evaluate_metrics(target_nums, gold_label)
        
        accuracy_scores.append(accuracy)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return np.mean(accuracy_scores)*100, np.mean(precision_scores)*100, np.mean(recall_scores)*100, np.mean(f1_scores)*100


def evaluation(data, save_path, find_number):
    gold_label_list = [[nums['gold_label'] for nums in d['article_numbers']] for d in data]

    not_corrected_article_list = [d['generated_article'] for d in data]
    corrected_article_list = [d['corrected_article'] for d in data]

    not_corrected_acc, not_corrected_prec, not_corrected_rec, not_corrected_f1 = do_eval(gold_label_list, not_corrected_article_list, find_number)
    corrected_acc, corrected_prec, corrected_rec, corrected_f1 = do_eval(gold_label_list, corrected_article_list, find_number)
        
    df_scores = pd.DataFrame([[not_corrected_acc, not_corrected_prec, not_corrected_rec, not_corrected_f1], [corrected_acc, corrected_prec, corrected_rec, corrected_f1]],
                             index=['not_corrected', 'corrected'],
                             columns=['accuracy', 'precision', 'recall', 'f1'])
    
    df_scores.to_csv(f'{save_path}/evaluation_scores.csv', encoding='utf-8')

    print("="*20)
    print(f"Not corrected article ACCURACY: {not_corrected_acc:.2f}")
    print(f"Not corrected article PRECISION: {not_corrected_prec:.2f}")
    print(f"Not corrected article RECALL: {not_corrected_rec:.2f}")
    print(f"Not corrected article F1: {not_corrected_f1:.2f}")
    print("="*20)
    print(f"Corrected article ACCURACY: {corrected_acc:.2f}")
    print(f"Corrected article PRECISION: {corrected_prec:.2f}")
    print(f"Corrected article RECALL: {corrected_rec:.2f}")
    print(f"Corrected article F1: {corrected_f1:.2f}")
    print("="*20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='multi-longt5')
    parser.add_argument('--task', type=str, default='filings') # 'ko-filings'
    parser.add_argument('--version', type=str, default='1', help='train version')
    parser.add_argument('--mode', type=str, default='final', help='set the mode (teacher, student or final)')
    parser.add_argument('--weak_ratio', type=float, default=10.0, help='weakly labeled data ratio')  # 0.5, 1.0, 2.0, 5.0, 10.0
    args = parser.parse_args()

    if args.task == 'ko-filings':
        find_number = KoFindNumber()
    elif args.task == 'filings':
        find_number = FindNumber()

    if args.mode == 'teacher':
        save_path = f'{args.task}/{args.mode}/{args.model_name}/train_v{args.version}'
    else:
        save_path = f'{args.task}/{args.mode}/{args.model_name}/train_v{args.version}/weak_ratio={args.weak_ratio}'

    result_path = f'result/{save_path}'
    make_directory(result_path)

    corrected_data = read_json(f'./{result_path}/evaluate_article.json')
    evaluation(corrected_data, result_path, find_number)