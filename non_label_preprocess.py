import os
import json
import argparse

from utils import *
from tqdm import tqdm

from transformers import AutoTokenizer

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='multi-longt5') # 'longt5'
    parser.add_argument('--task', type=str, default='filings') # 'ko-filings'
    parser.add_argument('--max_len', type=int, default=4096)
    args = parser.parse_args()
    
    if args.model_name == 'longt5':
        tokenizer = AutoTokenizer.from_pretrained("google/long-t5-local-base")
    elif args.model_name == 'multi-longt5':
        tokenizer = AutoTokenizer.from_pretrained("agemagician/mlong-t5-tglobal-base")
    elif args.model_name == 'ko-longt5':
        tokenizer = AutoTokenizer.from_pretrained("KETI-AIR/long-ke-t5-base")

    print(f"model_name: {args.model_name}")
    print(f"task: {args.task}")

    if args.task == 'filings':
        file_name = "SEC"
        find_number = FindNumber()
    elif args.task == 'ko-filings':
        file_name = "DART"
        find_number = KoFindNumber()
        
    path = f"./data/raw/{file_name}/train_weak.json"
    data = read_json(path)[:100]

    for index in tqdm(range(len(data))):
        filing = data[index]['filing_content'][:10000]
        article = data[index]['generated_article']
        article_numbers = data[index]['article_numbers']
        len_article = len(tokenizer.encode(article))
        len_filing = len(tokenizer.decode(tokenizer.encode(filing)[:(args.max_len-1)-len_article], skip_special_tokens=True))
        truncated_filing = filing[:len_filing]

        data[index]['filing_content'] = truncated_filing
        
        input_text = truncated_filing + tokenizer.eos_token + article

        article_num_span = []
        for j in range(len(article_numbers)):
            art_num = article_numbers[j]['number']
            art_span = article_numbers[j]['span']
            article_num_span.append((art_num, art_span))

        data[index]['article_numbers'] = article_numbers
        candinum_token_ids, target_token_ids, _, _ = get_span_idx(input_text, tokenizer, find_number, article_num_span) 

        data[index]['candinum_token_ids'] = candinum_token_ids.tolist()
        data[index]['target_token_ids'] = target_token_ids.tolist()

    savepath = f"./data/{args.task}/{args.model_name}"
    make_directory(savepath)
    save_json(f"{savepath}/train_weak.json", data)
