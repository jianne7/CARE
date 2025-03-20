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

import warnings
warnings.filterwarnings("ignore")


def read_json(path: str):
    with open(path, encoding='utf-8') as file:
        data= json.load(file)
    
    return data


def save_json(path: str, json_inputs: dict):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(json_inputs, indent='\t', ensure_ascii=False))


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

def preprocess(data):
    article = data['generated_article']
    filing = data['filing_content']
    candinum_token_ids = data['candinum_token_ids']
    target_token_ids = data['target_token_ids']

    input_text = filing + tokenizer.eos_token + article
    input_ids = tokenizer(input_text)['input_ids']

    inputs = {}
    inputs['input_ids'] = torch.LongTensor(input_ids).reshape(1, -1)
    inputs['candinum_token_ids'] = torch.LongTensor(candinum_token_ids).reshape(1, -1)
    inputs['target_token_ids'] = torch.LongTensor(target_token_ids).reshape(1, -1)

    return inputs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--data_path', type=str, default='./data')
    parser.add_argument('--ckpt_path', type=str, default='./checkpoints', help='load checkpoint')
    parser.add_argument('--model_name', type=str, default='multi-longt5') # 'longt5', 'multi-longt5'
    parser.add_argument('--task', type=str, default='filings') # 'ko-filings'  
    parser.add_argument('--threshold', type=float, default=None, help='set the model prediction probability threshold')
    parser.add_argument('--version', type=str, default='1', help='train version')
    args = parser.parse_args()


    device = torch.device(args.device)
    print(f'Current cuda device: {torch.cuda.current_device()}')

    path = f"{args.data_path}/{args.task}/{args.model_name}/train_weak.json"
    data = read_json(path)

    if args.model_name == 'longt5':
        tokenizer = AutoTokenizer.from_pretrained("google/long-t5-local-base")
    elif args.model_name == 'multi-longt5':
        tokenizer = AutoTokenizer.from_pretrained("agemagician/mlong-t5-tglobal-base")
    elif args.model_name == 'ko-longt5':
        tokenizer = AutoTokenizer.from_pretrained("KETI-AIR/long-ke-t5-base")
    
    checkpoint_path = f'{args.ckpt_path}/{args.task}/teacher/{args.model_name}/train_v{args.version}/best_loss.ckpt'

    print(f"Checkpoint Path : {checkpoint_path}")
    base_model = NumberClassifier(args).to(device)
    model = get_model(base_model, checkpoint_path)      
    model.eval()
    
    if args.task == 'filings':
        find_number = FindNumber()
    elif args.task == 'ko-filings':
        find_number = KoFindNumber()
    
    error = []
    for i in tqdm(range(len(data))):
        try:
            inputs = preprocess(data[i])
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output = model.predict(**inputs)
                pred_list = output['num_preds_idx']
                pred_list = [pred_list[i].item() for i in range(pred_list.size(0))]

            if args.task == 'filings':
                candinum_span = find_number(data[i]['filing_content'], deduplication=True) + [('no answer', (None, None))]
            else:
                candinum_span = find_number(data[i]['filing_content'], deduplication=True) + [('답없음', (None, None))]
            
            candinum = [num for num, _ in candinum_span]

            for j in range(len(data[i]['article_numbers'])):
                data[i]['article_numbers'][j]['label'] = candinum[pred_list[j]]
                data[i]['article_numbers'][j]['label_class'] = pred_list[j]
        except Exception as e :
            error.append(i)
            print(f"Exception Error : {e}")
    
    print(f"raw_data : {len(data)}")
    data = [data[i] for i in range(len(data)) if i not in error]
    print(f"preprocessed_data : {len(data)}")

    save_json(path, data)
    print("Saved the weak labeled data!!")
