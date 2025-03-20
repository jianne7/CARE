import os
import json
import argparse
import random

from utils import *
from tqdm import tqdm

from transformers import AutoTokenizer


def read_json(path: str):
    with open(path, encoding='utf-8-sig') as file:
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


def en_preprocess(data):
    '''
    Preprocessing the English Filing Data
    '''
    find_number = FindNumber()

    error = []
    for index in tqdm(range(len(data))):
        filing = data[index]['filing_content'][:10000]
        article = data[index]['generated_article']
        article_numbers = data[index]['article_numbers']
        len_article = len(tokenizer.encode(article))
        len_filing = len(tokenizer.decode(tokenizer.encode(filing)[:4095-len_article], skip_special_tokens=True))
        truncated_filing = filing[:len_filing]

        data[index]['filing_content'] = truncated_filing
        
        input_text = truncated_filing + tokenizer.eos_token + article
        candidate_num_span = find_number(truncated_filing, deduplication=True) + [('no answer', (None, None))]
        candinum = [num for num, _ in candidate_num_span]

        article_num_span = []
        remove = []
        for j in range(len(article_numbers)):
            if article_numbers[j]['need_calculation'] == "No":
                num_label = article_numbers[j]['label'].strip()
                try:
                    article_numbers[j]['label_class'] = candinum.index(num_label)
                except:
                    article_numbers[j]['label_class'] = candinum.index('no answer')
                    article_numbers[j]['label'] = 'no answer'
                    article_numbers[j]['hallucination'] = "Yes"

                art_num = article_numbers[j]['number'].strip()
                art_span = article_numbers[j]['span']
                article_num_span.append((art_num, art_span))
            else:
                remove.append(j)

        article_numbers = [article_numbers[i] for i in range(len(article_numbers)) if i not in remove]
        data[index]['article_numbers'] = article_numbers

        candinum_token_ids, target_token_ids, _, _ = get_span_idx(input_text, tokenizer, find_number, article_num_span)

        tgtnum_span_list = find_token_ids_range(target_token_ids)

        if len(article_numbers) != len(tgtnum_span_list):
            error.append(index)

        data[index]['candinum_token_ids'] = candinum_token_ids.tolist()
        data[index]['target_token_ids'] = target_token_ids.tolist()
    
    data = [data[i] for i in range(len(data)) if i not in error]
    
    return data

def ko_preprocess(data):
    '''
    Preprocessing the Korean Filing Data
    '''
    find_number = KoFindNumber()

    error = []
    for index in tqdm(range(len(data))):
        filing = data[index]['filing_content']
        article = data[index]['generated_article']
        article_numbers = data[index]['article_numbers']
        len_article = len(tokenizer.encode(article))
        len_filing = len(tokenizer.decode(tokenizer.encode(filing)[:4095-len_article], skip_special_tokens=True))
        truncated_filing = filing[:len_filing]

        data[index]['filing_content'] = truncated_filing
        
        input_text = truncated_filing + tokenizer.eos_token + article
        candidate_num_span = find_number(truncated_filing, deduplication=True) + [('답없음', (None, None))]
        candinum = [num for num, _ in candidate_num_span]

        article_num_span = find_number(article, deduplication=False)
        artnum, artspan = zip(*article_num_span)

        article_num_span = []
        remove = []
        for j in range(len(article_numbers)):
            num_label = article_numbers[j]['label']
            try:
                article_numbers[j]['label_class'] = candinum.index(num_label)
            except:
                article_numbers[j]['label_class'] = candinum.index('답없음')
                article_numbers[j]['label'] = '답없음'
                article_numbers[j]['hallucination'] = "Yes"
            
            art_num = article_numbers[j]['number'].strip()
            art_span = article_numbers[j]['span']
            article_num_span.append((art_num, art_span))

        article_numbers = [article_numbers[i] for i in range(len(article_numbers)) if i not in remove]
        data[index]['article_numbers'] = article_numbers

        try:
            candinum_token_ids, target_token_ids, _, _ = get_span_idx(input_text, tokenizer, find_number, article_num_span)

            data[index]['candinum_token_ids'] = candinum_token_ids.tolist()
            data[index]['target_token_ids'] = target_token_ids.tolist()

            tgtnum_span_list = find_token_ids_range(target_token_ids)
            candidate_span_list = find_token_ids_range(candinum_token_ids)

            if len(candinum) != len(candidate_span_list):
                error.append(index)

            if len(article_numbers) != len(tgtnum_span_list):
                error.append(index)
        except:
            error.append(index)

    error = list(set(error))
    data = [data[i] for i in range(len(data)) if i not in error]
    print(f"error: {error}")
    
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datapath', type=str, default='./data/raw')
    parser.add_argument('--savepath', type=str, default='./data')
    parser.add_argument('--model_name', type=str, default='multi-longt5') # 'longt5'
    parser.add_argument('--task', type=str, default='filings') # 'ko-filings'
    args = parser.parse_args()

    random.seed(777)

    if args.model_name == 'longt5':
        tokenizer = AutoTokenizer.from_pretrained("google/long-t5-local-base")
    elif args.model_name == 'multi-longt5':
        tokenizer = AutoTokenizer.from_pretrained("agemagician/mlong-t5-tglobal-base")
    elif args.model_name == 'ko-longt5':
        tokenizer = AutoTokenizer.from_pretrained("KETI-AIR/long-ke-t5-base")

    max_length = 4096

    file_name = ['train', 'valid']
    for name in file_name:
        # print(len(data))

        if args.task == "ko-filings":
            data = read_json(f"{args.datapath}/DART/{name}.json")
            print(f"total data : {len(data)}")
            preprocessed_data = ko_preprocess(data)

            savepath = f"{args.savepath}/{args.task}/{args.model_name}"
            make_directory(savepath)
            save_json(f"{savepath}/{name}.json", preprocessed_data)
        else:
            data = read_json(f"{args.datapath}/SEC/{name}.json")
            preprocessed_data = en_preprocess(data)

            savepath = f"{args.savepath}/{args.task}/{args.model_name}"
            make_directory(savepath)
            save_json(f"{savepath}/{name}.json", preprocessed_data)