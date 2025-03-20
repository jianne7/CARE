import re
import torch
import spacy
import torch.nn as nn

from konlpy.tag import Kkma

class FindNumber(nn.Module):
    def __init__(self):
        super().__init__()
        self.spacy = spacy.load("en_core_web_sm")

    def forward(self, sentences, deduplication=True):
        units = ['thousand', 'million', 'billion', 'trillion']
        tokens = [(t.text, t.tag_, t.idx) for t in self.spacy(sentences)]
        number_spans =[]
        tmp = []
        for i in range(len(tokens)):
            if re.fullmatch(r"(\d+[\d,.]*)|([,.]\d+)", tokens[i][0]) or "NONE" in tokens[i][0]:
                if "NONE" in tokens[i][0]:
                    number = tokens[i][0]
                else:
                    number = tokens[i][0]
                    # find expressions about number + million
                    if i+1 != len(tokens):
                        next_num = re.sub(r'\.|\,|\(|\)', '', tokens[i+1][0])
                        # if tokens[i+1][1] == 'CD' and next_num.isnumeric() == False: 
                        if tokens[i+1][1] == 'CD' and next_num.lower() in units: 
                            number = f'{tokens[i][0]} {tokens[i+1][0]}'

                start_idx = tokens[i][2]
                end_idx = start_idx + len(number)
                span = (start_idx, end_idx)
                if deduplication == True:
                    if number not in tmp:
                        tmp.append(number)
                        number_spans.append((number, span))
                else:
                    number_spans.append((number, span))

        return number_spans # (숫자, (위치 span))
    

class KoFindNumber(nn.Module):
    def __init__(self):
        super().__init__()
        self.kkma  = Kkma()
        self.date_pattern = re.compile(r'\d분기|\d{2,4}.\d분기|\d{2,4}년 \d분기|\d{2,4}.\dQ|\dQ|Q\d|\d{2,4}년\s?\d{1,2}월\s?\d{1,2}일|\d{1,2}월\s?\d{1,2}일|\d{2,4}년 \d{1,2}월|\d{1,2}일|\d{2,4}년|\d{1,2}월|\d{4}\.\d{1,2}\.\d{1,2}|\d+개월')
        self.money_pattern1 = re.compile(r'\d+조\s?\d*억\s?\d*천?\d*백?\d*만|\d+억\s?\d*천?\d*백?\d*만|\d+만\s?\d*천?\d*백?\d*십?|\d+\,?\d*백?\d*만|\d+원|\d+')
        self.money_pattern2 = re.compile(r'\d?조?\s?\d+?,?\d{1,4}억\s?\d+?,?\d{1,4}만\s?\d+?,?\d{1,4}원|\d?,?\d+조\s?\d+?,?\d+억\s?\d+?,?\d+천?만|\d+?,?\d+억\s?\d?,?\d+천?만|\d?,?\d+억\s?\d?,?\d+천?만\s?\d+|\d?,?\d+억\s?\d?,?\d+백?\s?\d+만|\d+조\s?\d+억|\d?,?\d+억|\d+?,?\d+원')
        self.money_pattern3 = re.compile(r'\d+?,?\d+억\s?\d+?,?\d+만\s?\d+?,?\d+원?|\d+?,?\d+억\s?\d+?,?\d+?백?\s?\d+?,?\d+만\s?\d+?,?\d+원|\d+?,?\d+만\s?\d+?,?\d+')
        self.etc_pattern = re.compile(r'\d+-\d+-\d+|\d+\.\d+')
        self.no_answer_pattern = re.compile(r'NONE')
        # self.etc_pattern = re.compile(r'\d+-\d+-\d+|\d{1,3}(,\d{3})+|\d+\.\d+')

    def forward(self, text, deduplication=True):
        num_list = []
        num_list.extend(self.extract_pattern(text, self.date_pattern))
        num_list.extend(self.extract_pattern(text, self.money_pattern1))
        num_list.extend(self.extract_pattern(text, self.money_pattern2))
        num_list.extend(self.extract_pattern(text, self.money_pattern3))
        num_list.extend(self.extract_pattern(text, self.etc_pattern))
        num_list.extend(self.pos_tagging(text))
        num_list.extend(self.money_number(text))
        cleaned_list = [num.rstrip('원').strip() for num in num_list if num != "" and num[0].isnumeric()]
        cleaned_list.extend(self.extract_pattern(text, self.no_answer_pattern))


        number_spans = self.find_positions(text, cleaned_list)
        number_spans = self.get_longest_number_by_position(number_spans)
        
        if deduplication == True:
            result = []
            temp = []
            for i, (num, _) in enumerate(number_spans):
                if num not in temp:
                    temp.append(num)
                    result.append(number_spans[i])

            number_spans = result
        
        number_spans = sorted(number_spans, key=lambda x: x[1][0])
        
        return number_spans
    
    def extract_pattern(self, text, pattern):
        num_list = pattern.findall(text)
        return num_list

    def money_number(self, text):
        # 금액 패턴 정의
        pattern = re.compile(r'(\d{1,3}(,\d{3})*|\d+)(조|억|만|천|백|십|원)')
        
        # 모든 매칭 찾기
        matches = pattern.findall(text)
        
        # 매칭된 결과를 리스트로 저장
        numbers = [match[0] + match[2] for match in matches]
        
        combined_numbers = []
        temp_number = ""
        
        # 인접한 금액을 합치는 과정
        i = 0
        while i < len(numbers):
            temp_number = numbers[i]
            while i + 1 < len(numbers) and text.find(numbers[i] + numbers[i+1]) != -1:
                temp_number += numbers[i + 1]
                i += 1
            combined_numbers.append(temp_number)
            i += 1

        money_num = [num.rstrip('원').strip() for num in combined_numbers]
        
        return money_num

    
    def pos_tagging(self, text):
        num_list = []
        for pos in self.kkma.pos(text):
            if pos[1] == 'NR':
                num_list.append(pos[0])
                
        num_list = [num.lstrip('-') for num in num_list]

        return num_list

    def find_positions(self, text, num_list):
        num_positions = []
        for num in num_list:
            pattern = re.compile(re.escape(num))
            matches = pattern.finditer(text)
            for match in matches:
                start_pos = match.start()
                end_pos = match.end()
                num_positions.append((num, (start_pos, end_pos)))
                
        return num_positions

    def get_longest_number_by_position(self, results: list):
        # 데이터를 길이순으로 정렬 (길이가 긴 것이 먼저 오도록)
        sorted_data = sorted(results, key=lambda x: len(str(x[0])), reverse=True)
        
        result = []
        occupied_positions = set()

        for item in sorted_data:
            number, (start, end) = item
            overlap = False
            for pos in range(start, end + 1):
                if pos in occupied_positions:
                    overlap = True
                    break
            
            if not overlap:
                result.append(item)
                for pos in range(start, end + 1):
                    occupied_positions.add(pos)

        # 결과를 start 기준으로 오름차순 정렬
        result = sorted(result, key=lambda x: x[1][0])

        return result


def get_span_idx(input_text, tokenizer, find_number, article_num_span=None):
    '''
    각 숫자 표현의 위치에 해당하는 span index 추출
    '''
    filing, article = input_text.split(tokenizer.eos_token)[:2]

    start_unk = input_text.find(tokenizer.eos_token)
    end_unk = start_unk + len(tokenizer.eos_token)
    unk_num_span = (tokenizer.eos_token, (start_unk, end_unk))

    tok_text = tokenizer(input_text, return_offsets_mapping=True)['offset_mapping']
    text_gap = len(filing+tokenizer.eos_token)    
    
    candidate_num_span = find_number(filing, deduplication=True) + [unk_num_span]
    if article_num_span is None:
        article_num_span = find_number(article, deduplication=False)

    candidate_spans = [find_index_range(s, tok_text) for _, s in candidate_num_span]
    target_span = [find_index_range(s, tok_text, text_gap) for _, s in article_num_span]

    candinum_token_ids = num_token_ids(torch.zeros(len(tok_text)), candidate_spans, mode='index').type(torch.LongTensor)
    target_token_ids = num_token_ids(torch.zeros(len(tok_text)), target_span, mode='one').type(torch.LongTensor)
    
    return candinum_token_ids, target_token_ids, candidate_num_span, article_num_span


def find_index_range(span, tok_text, text_gap=0):
    text_s_idx = span[0] + text_gap
    text_e_idx = span[-1] + text_gap
    start_index = end_index = None
    
    for i, (token_start, token_end) in enumerate(tok_text):
        if start_index is None and token_start <= text_s_idx < token_end:
            start_index = i
        if token_start < text_e_idx <= token_end:
            end_index = i
            break
        # 만약 end가 해당 토큰의 끝을 넘어서면, 그 다음 토큰을 end_index로 설정
        if token_start <= text_e_idx < token_end:
            end_index = i

    return (start_index, end_index+1)


def num_token_ids(tokens, spans, mode='index'):
    if mode == 'index':
        for i, (start, end) in enumerate(spans, 1):
            tokens[start:end] = i
    elif mode == 'one':
        for start, end in spans:
            tokens[start:end] = 1
    else:
        raise ValueError("mode should be either 'index' or 'one'")

    return tokens


def get_emb_span_idx(candinum_token_ids, target_token_ids):
    '''
    각 숫자 표현의 위치에 해당하는 span index 추출
    '''
    candidate_span_list = []
    tgtnum_span_list = []
    for candinum_token, tgtnum_token in zip(candinum_token_ids, target_token_ids):
        candinum_span = find_token_ids_range(candinum_token)
        tgtnum_span = find_token_ids_range(tgtnum_token)

        candidate_span_list.append(candinum_span)
        tgtnum_span_list.append(tgtnum_span)
    
    return candidate_span_list, tgtnum_span_list


def get_span_hidden_state(last_hidden_state, span_list: list):
    batch_hidden = []
    for hidden, span in zip(last_hidden_state, span_list):
        centroid = torch.stack([torch.mean(hidden[s[0]:s[1]], dim=0) for s in span])
        batch_hidden.append(centroid)

    result = torch.nn.utils.rnn.pad_sequence(batch_hidden, batch_first=True)

    return result


def find_token_ids_range(token_ids):
    spans = []
    start = None
    current_value = None
    
    for i, value in enumerate(token_ids):
        if value != 0 and start is None:
            start = i
            current_value = value
        elif value != 0 and value != current_value:
            spans.append((start, i))
            start = i
            current_value = value
        elif value == 0 and start is not None:
            spans.append((start, i))
            start = None
            current_value = None

    if start is not None:
        spans.append((start, len(token_ids)))

    return spans    