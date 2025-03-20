import random
import json
import torch
import torch.utils.data
from torch.utils.data import Dataset


def read_json(path: str):
    with open(path, encoding='utf-8') as file:
        data= json.load(file)
    
    return data


class NumClassDataset(Dataset):
    def __init__(self, dirpath, stage, tokenizer, args):
        random.seed(args.seed)

        self.tokenizer = tokenizer
        self.max_len = args.max_len
        self.stage = stage

        data_path = f'{dirpath}/{args.task}/{args.model_name}/{stage}.json'
        self.data = read_json(data_path)

        if args.mode == 'student' and stage == 'train':
            weak_data_path = f'{dirpath}/{args.task}/{args.model_name}/train_weak.json'
            weak_data = read_json(weak_data_path)
            len_strong = len(self.data)
            # select weak data based on the ratio to strong data (weak_ratio)
            weak_data = random.sample(weak_data, int(len_strong*args.weak_ratio))
            self.data = self.data + weak_data

        print(f"Length of data : {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        filing = self.data[index]['filing_content']
        article = self.data[index]['generated_article'] 
        candinum_token_ids = self.data[index]['candinum_token_ids']
        target_token_ids = self.data[index]['target_token_ids']
        
        input_text = filing + self.tokenizer.eos_token + article
        batch = self.tokenizer(input_text, max_length=self.max_len, truncation=True)

        article_numbers = self.data[index]['article_numbers']
        label_classes = [num['label_class'] for num in article_numbers]
        batch['num_labels'] = torch.tensor(label_classes, dtype=torch.long)

        batch['candinum_token_ids'] = candinum_token_ids
        batch['target_token_ids'] = target_token_ids

        if self.stage == 'test':
            hal_label_classes = [0 if num['hallucination'] == "No" else 1 for num in article_numbers]
            batch['hal_labels'] = torch.tensor(hal_label_classes, dtype=torch.long)

        return batch


def pad(data, pad_id, max_len):
    padded_data = list(map(lambda x : torch.cat([x, torch.tensor([pad_id] * (max_len - len(x)))]), data))
    return padded_data


def num_collate_fn(batch, stage='train'):
    features = {}

    def pad_and_stack(key, pad_id):
        items = [torch.LongTensor(item[key]) if isinstance(item[key], list) else item[key] for item in batch]
        max_len = max(len(x) for x in items)
        padded = pad(items, pad_id, max_len)
        return torch.stack(padded, dim=0)

    features['input_ids'] = pad_and_stack('input_ids', pad_id=0).type(torch.LongTensor)
    features['candinum_token_ids'] = pad_and_stack('candinum_token_ids', pad_id=0)
    features['target_token_ids'] = pad_and_stack('target_token_ids', pad_id=0)
    features['num_labels'] = pad_and_stack('num_labels', pad_id=-100).type(torch.LongTensor)

    if stage == 'test':
        features['hal_labels'] = pad_and_stack('hal_labels', pad_id=-100).type(torch.LongTensor)
    else:
        features['attention_mask'] = pad_and_stack('attention_mask', pad_id=0)

    return features
