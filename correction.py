import os
import json
import argparse

import torch
import torch.nn as nn
from collections import OrderedDict
from tqdm import tqdm

from transformers import AutoTokenizer

from utils import *
from model import NumberClassifier

from num_convert import ConvertNumber, KoConvertNumber
from transformers import AutoTokenizer

import warnings
warnings.filterwarnings("ignore")


def read_json(path: str):
    with open(path, encoding='utf-8') as file:
        data= json.load(file)
    
    return data


def save_json(path: str, json_inputs: dict):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(json_inputs, indent='\t', ensure_ascii=False))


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


def get_model(model, checkpoint_path):
    if isinstance(model, nn.DataParallel):  # GPU 병렬사용 적용
        model.load_state_dict(torch.load(checkpoint_path)['state_dict'])
    else: # GPU 병렬사용을 안할 경우
        state_dict = torch.load(checkpoint_path)['state_dict']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] # remove `module.`  ## module 키 제거
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)
    
    return model


def preprocess(filing, article, find_number):
    '''
    Preprocessing the English Filing Data
    '''
    len_article = len(tokenizer.encode(article))
    len_filing = len(tokenizer.decode(tokenizer.encode(filing)[:4095-len_article], skip_special_tokens=True))
    truncated_filing = filing[:len_filing]
    
    input_text = truncated_filing + tokenizer.eos_token + article

    candinum_token_ids, target_token_ids, candidate_num_span, article_num_span = get_span_idx(input_text, tokenizer, find_number)

    inputs = {}
    inputs['input_ids'] = torch.LongTensor(tokenizer(input_text, max_length=4096, truncation=True).input_ids).reshape(1, -1)
    inputs['candinum_token_ids'] = torch.LongTensor(candinum_token_ids).reshape(1, -1)
    inputs['target_token_ids'] = torch.LongTensor(target_token_ids).reshape(1, -1)

    return inputs, candidate_num_span, article_num_span


def en_article_correction(data, model, device):
    find_number = FindNumber()
    convert_num = ConvertNumber()
    model.eval()

    def preprocess_data(data_item):
        filing = data_item['filing_content'][:10000]
        article = data_item['generated_article']
        article_numbers = data_item['article_numbers']

        inputs, candidate_num_span, article_num_span = preprocess(filing, article, find_number)
        no_need_cal_ind = [
            j for j, num in enumerate(article_numbers)
            if num.get('need_calculation', 'Yes') == "No"
        ]
        units = convert_num.find_unit(data_item['filing_content'])
        candinum_list = [
            num if num != tokenizer.eos_token else 'no answer'
            for num, _ in candidate_num_span
        ]

        return inputs, article, article_num_span, no_need_cal_ind, units, candinum_list
    
    evaluate_article = []
    for data_item in tqdm(data, desc="Correcting Articles"):
        # Step 1: Preprocessing
        inputs, article, article_num_span, no_need_cal_ind, units, candinum_list = preprocess_data(data_item)

        # Step 2: Model Prediction
        model_input = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            output = model.predict(**model_input)
            num_preds_idx = output['num_preds_idx'].view(-1).cpu().tolist()

        # Step 3: Postprocessing and Correction
        corrected_article = article
        for j, (art_num, _) in enumerate(article_num_span):
            if j not in no_need_cal_ind:
                continue

            num_pred = candinum_list[num_preds_idx[j]]
            converted_num = convert_num.change_readable_num(num_pred, art_num, units)

            hal_pred = 1 if art_num != converted_num else 0
            if hal_pred == 1: # 할루시네이션인 경우만 수정
                num_compare = convert_num.compare_values(art_num, num_pred, units)
                if num_compare != 1 or num_pred == 'no answer':
                    converted_num = art_num
                    hal_pred = 0
            else:
                converted_num = art_num
                hal_pred = 0      

            # Apply corrected number to article
            num_spans = find_number(corrected_article, deduplication=False)
            s_idx, e_idx = num_spans[j][1]  # Extract span indices
            corrected_article = (
                corrected_article[:s_idx] + str(converted_num) + corrected_article[e_idx:]
            )

        # Step 4: Save results
        evaluate_article.append({
            "generated_article": data_item['generated_article'],
            "corrected_article": corrected_article,
            "article_numbers": data_item['article_numbers']
        })

    return evaluate_article


def ko_article_correction(data, model, device):
    find_number = KoFindNumber()
    convert_num = KoConvertNumber()
    model.eval()

    def preprocess_data(data_item):
        """전처리 및 필수 데이터 추출."""
        filing = data_item['filing_content']
        article = data_item['generated_article']

        inputs, candidate_num_span, article_num_span = preprocess(filing, article, find_number)
        units = convert_num.find_unit(filing)
        candinum_list = [
            num if num != tokenizer.eos_token else '답없음' 
            for num, _ in candidate_num_span
        ]

        return inputs, article, article_num_span, units, candinum_list
    
    evaluate_article = []
    for data_item in tqdm(data, desc="Correcting Articles"):
        # Step 1: Preprocessing
        inputs, article, article_num_span, units, candinum_list = preprocess_data(data_item)
        model_input = {k: v.to(device) for k, v in inputs.items()}

        # Step 2: Model Prediction
        with torch.no_grad():
            output = model.predict(**model_input)
            num_preds_idx = output['num_preds_idx'].view(-1).cpu().tolist()

        # Step 3: Postprocessing and Correction
        corrected_article = article
        for j, (art_num, _) in enumerate(article_num_span):
            num_pred = candinum_list[num_preds_idx[j]]

            # Convert the predicted number to readable number
            try:
                converted_num = convert_num.convert_number(num_pred, art_num, units)
            except:
                converted_num = num_pred

            # Hallucination Detection
            hal_pred = 1 if art_num != converted_num else 0
            if hal_pred == 1: # 할루시네이션인 경우만 수정
                if num_pred == '답없음':
                    converted_num = art_num
            else:
                converted_num = art_num

            # Apply corrected number to article
            num_spans = find_number(corrected_article, deduplication=False)
            s_idx, e_idx = num_spans[j][1]  # 숫자 위치 인덱스
            corrected_article = (
                corrected_article[:s_idx] + str(converted_num) + corrected_article[e_idx:]
            )

        # Step 4: Save results
        evaluate_article.append({
            "generated_article": data_item['generated_article'],
            "corrected_article": corrected_article,
            "article_numbers": data_item['article_numbers']
        })

    return evaluate_article


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--data_path', type=str, default='./data')
    parser.add_argument('--model_name', type=str, default='multi-longt5')
    parser.add_argument('--task', type=str, default='filings') # 'ko-filings'
    parser.add_argument('--version', type=str, default='1', help='train version')
    parser.add_argument('--mode', type=str, default='final', help='set the mode (teacher, student or final)')
    parser.add_argument('--weak_ratio', type=float, default=10.0, help='weakly labeled data ratio')  # 0.5, 1.0, 2.0, 5.0, 10.0
    parser.add_argument('--threshold', type=float, default=None, help='set the model prediction probability threshold')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f'Current cuda device: {torch.cuda.current_device()}')

    if args.model_name == 'longt5':
        tokenizer = AutoTokenizer.from_pretrained("google/long-t5-local-base")
    elif args.model_name == 'multi-longt5':
        tokenizer = AutoTokenizer.from_pretrained("agemagician/mlong-t5-tglobal-base")

    if args.mode == 'teacher':
        save_path = f'{args.task}/{args.mode}/{args.model_name}/train_v{args.version}'
    else:
        save_path = f'{args.task}/{args.mode}/{args.model_name}/train_v{args.version}/weak_ratio={args.weak_ratio}'

    checkpoint_path = f'checkpoints/{save_path}/last.ckpt'
    base_model = NumberClassifier(args).to(device)
    model = get_model(base_model, checkpoint_path)
    
    result_path = f'result/{save_path}'
    make_directory(result_path)

    if args.task == 'filings':
        data = read_json(f"{args.data_path}/raw/SEC/test.json")
        evaluate_article = en_article_correction(data, model, device)
    elif args.task == 'ko-filings':
        data = read_json(f"{args.data_path}/raw/DART/test.json")
        evaluate_article = ko_article_correction(data, model, device)
        
    save_json(f"{result_path}/evaluate_article.json", evaluate_article)