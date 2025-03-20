import torch
import torch.nn as nn
from utils import get_emb_span_idx, get_span_hidden_state, get_span_hidden_state
from transformers import LongT5EncoderModel

import os
os.environ['CUDA_LAUNCH_BLOCKING']="1"


class NumberClassifier(nn.Module):
    def __init__(self, args):
        super(NumberClassifier, self).__init__()
        self.model_name = args.model_name

        if args.model_name == 'longt5':
            self.model = LongT5EncoderModel.from_pretrained("google/long-t5-local-base")
        elif args.model_name == 'multi-longt5':
            self.model = LongT5EncoderModel.from_pretrained("agemagician/mlong-t5-tglobal-base")
        elif args.model_name == 'ko-longt5':
            self.model = LongT5EncoderModel.from_pretrained("KETI-AIR/long-ke-t5-base")
        
        self.softmax = nn.Softmax(dim=-1)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)

        try:
            self.thres = args.threshold
        except:
            self.thres = None

    def forward(self, input_ids, attention_mask, candinum_token_ids, target_token_ids):
        assert target_token_ids is not None, "target_token_ids is None!"
        
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state

        # 숫자 후보에 해당하는 hidden state 추출 (batch, max_class_num, hidden_size)
        candidate_span_list, tgtnum_span_list = get_emb_span_idx(candinum_token_ids, target_token_ids)
        candidate_hidden_state = get_span_hidden_state(last_hidden, candidate_span_list)
        number_hidden_state = get_span_hidden_state(last_hidden, tgtnum_span_list)
        
        num_out = torch.matmul(number_hidden_state, candidate_hidden_state.transpose(1, -1))

        return num_out
    
    def predict(self, input_ids, candinum_token_ids, target_token_ids):
        outputs = self.model(input_ids=input_ids)
        last_hidden = outputs.last_hidden_state

        # 숫자 후보에 해당하는 hidden state 추출 (batch, max_class_num, hidden_size)
        candidate_span_list, tgtnum_span_list = get_emb_span_idx(candinum_token_ids, target_token_ids)     
        candidate_hidden_state = get_span_hidden_state(last_hidden, candidate_span_list)
        number_hidden_state = get_span_hidden_state(last_hidden, tgtnum_span_list)
        
        num_out = torch.matmul(number_hidden_state, candidate_hidden_state.transpose(1, -1))

        # THRESHOLD
        if self.thres is not None:
            prob = self.softmax(num_out)
            max_prob, max_prob_idx = torch.max(prob, dim=-1)

            mask = max_prob.view(-1) < self.thres
        
            num_preds_idx = max_prob_idx.view(-1).clone()  # Copy to keep the original intact
            num_preds_idx[mask] = -1  # Apply the mask
        else:
            num_preds_idx = torch.argmax(num_out, dim=-1).view(-1)

        output = {"num_out" : num_out,
                  "num_preds_idx" : num_preds_idx}
        # return num_out
        return output