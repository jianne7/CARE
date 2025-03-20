import os
import json
import time
import random
import logging
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.utils.data
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score

from transformers import AdamW, AutoTokenizer
from dataset import NumClassDataset, num_collate_fn
from transformers import AutoTokenizer
from model import NumberClassifier

import warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['CUDA_LAUNCH_BLOCKING']="1"


def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed) # if use multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def get_logger(name: str, file_path: str, stream=False) -> logging.RootLogger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s | %(message)s')
    stream_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(file_path)

    stream_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    if stream:
        logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    return logger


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


def read_json(path: str):
    with open(path, encoding='utf-8') as file:
        data= json.load(file)
    
    return data


def save_best_checkpoint(model, optimizer, savepath):
    state = {'state_dict' : model.state_dict(),
             'optimizer' : optimizer.state_dict()}
    torch.save(state, savepath)


def save_last_checkpoint(epoch, model, optimizer, train_step, valid_step, savepath):
    state = {'epoch' : epoch,
             'state_dict' : model.state_dict(),
             'optimizer' : optimizer.state_dict(),
             'train_step' : train_step,
             'valid_step' : valid_step
            }
    torch.save(state, savepath)
    

def make_flattened(num_target, num_preds):
    padding_value = -100
    flattened_num_target = num_target.view(-1).cpu()
    flattened_num_preds = num_preds.view(-1).cpu()

    filtered_targets = [flattened_num_target[i].item() for i in range(flattened_num_target.size(0)) if flattened_num_target[i] != padding_value]
    filtered_preds = [flattened_num_preds[i].item() for i in range(flattened_num_preds.size(0)) if flattened_num_target[i] != padding_value]

    return filtered_targets, filtered_preds

def train(rank, model, device, logger, dataloader, optimizer, num_criterion, train_global_steps, writer, args, progress_bar):
    logger.info("Start Training!!!!")
    model.train()

    train_loss = []
    train_num_acc = []
    total_num = 0
    for batch in dataloader:
        start = time.time()
        optimizer.zero_grad()
        
        model_input = {k: v.to(device) for k, v in batch.items() if k != 'num_labels' and k != 'hal_labels'}
        # model_input = {k: v.to(device) for k, v in batch.items() if k != 'hal_labels'}

        # outputs = model(**model_input)
        # # num_out_reshaped = num_out.view(-1, num_out.size(-1))
        # num_preds = torch.argmax(outputs['logits'], dim=2)

        # num_target = batch['num_labels'].to(device)
        # # num_target_flattened = num_target.view(-1)
        # # loss = num_criterion(num_out_reshaped, num_target_flattened)
        # loss = outputs['loss']

        
        num_out = model(**model_input)
        num_out_reshaped = num_out.view(-1, num_out.size(-1))
        num_preds = torch.argmax(num_out, dim=2)

        num_target = batch['num_labels'].to(device)
        num_target_flattened = num_target.view(-1)
        loss = num_criterion(num_out_reshaped, num_target_flattened)

        filtered_targets, filtered_preds = make_flattened(num_target, num_preds)
        num_acc = accuracy_score(filtered_targets, filtered_preds)

        loss.backward()
        optimizer.step()
        progress_bar.update(1)

        train_loss.append(loss.item())
        train_num_acc.append(num_acc)
 
        total_num += 1

        if rank == 0:
            logger.info(f'Total loss : {loss.item():.4f} | Num accuracy : {num_acc:.4f} | second : {(time.time() - start):.2f}s')
            if (total_num+train_global_steps) % 100 == 99:
                writer.add_scalar('Train/total_loss', np.mean(train_loss), (total_num+train_global_steps+1))
                writer.add_scalar('Train/num_accuracy', np.mean(train_num_acc), (total_num+train_global_steps+1))

    avg_loss = np.mean(train_loss)
    avg_num_acc = np.mean(train_num_acc)

    return avg_loss, avg_num_acc, total_num


def valid(rank, model, device, logger, dataloader, num_criterion, valid_global_steps, writer, args):
    logger.info("Start Validation!!!!")  
    model.eval()

    valid_loss = []
    valid_num_acc = []     
    total_num = 0
    for batch in dataloader:
        start = time.time()

        model_input = {k: v.to(device) for k, v in batch.items() if k != 'num_labels' and k != 'hal_labels'}

        # with torch.no_grad():
        #     num_out = model(**model_input)

        # num_out_reshaped = num_out.view(-1, num_out.size(-1))
        # num_preds = torch.argmax(num_out, dim=2)

        # num_target = batch['num_labels'].to(device)
        # num_target_flattened = num_target.view(-1)
        # loss = num_criterion(num_out_reshaped, num_target_flattened)

        with torch.no_grad():
            outputs = model(**model_input)

        # num_out_reshaped = num_out.view(-1, num_out.size(-1))
        num_preds = torch.argmax(outputs['logits'], dim=2)

        num_target = batch['num_labels'].to(device)
        # num_target_flattened = num_target.view(-1)
        # loss = num_criterion(num_out_reshaped, num_target_flattened)
        loss = outputs['loss']

        filtered_targets, filtered_preds = make_flattened(num_target, num_preds)
        num_acc = accuracy_score(filtered_targets, filtered_preds)

        valid_loss.append(loss.item())
        valid_num_acc.append(num_acc)
   
        total_num += 1

        if rank == 0:
            logger.info(f'Total loss : {loss.item():.4f} | Num accuracy : {num_acc:.4f} | second : {(time.time() - start):.2f}s')
            if (total_num+valid_global_steps) % 10 == 9:
                writer.add_scalar('Valid/total_loss', np.mean(valid_loss), (total_num+valid_global_steps+1))
                writer.add_scalar('Valid/num_accuracy', np.mean(valid_num_acc), (total_num+valid_global_steps+1))           

    avg_loss = np.mean(valid_loss)
    avg_num_acc = np.mean(valid_num_acc)

    return avg_loss, avg_num_acc, total_num

def main(rank, args, ngpus_per_node):
    # #setup the distributed backend for managing the distributed training
    torch.distributed.init_process_group(
        backend = 'nccl',
        init_method='tcp://127.0.0.1:2266',
        world_size=ngpus_per_node,
        rank=rank
    )

    device = torch.device(args.device, rank)
    print(f'Current cuda device: {device}')

    num_worker = int(args.num_workers / ngpus_per_node) # num workers per gpu
    
    save_path = f'{args.task}/{args.mode}/{args.model_name}/train_v{args.version}/weak_ratio={args.weak_ratio}'
    
    log_path = f'log/{save_path}'
    make_directory(log_path)
    logger = get_logger(name='train', file_path=f'{log_path}/train_log.log', stream=True)
    logger.info(f'Arguments : {args}')

    run_path = f'runs/{save_path}'
    if args.tb_logs is None:
        writer = SummaryWriter(run_path)
    else:
        writer = SummaryWriter(args.tb_logs) # 이어서 학습할 때 SummaryWriter(괄호 안에 이전 파일 주소 넣으면 됨)


    if args.model_name == 'longt5':
        tokenizer = AutoTokenizer.from_pretrained("google/long-t5-local-base")
    elif args.model_name == 'multi-longt5':
        tokenizer = AutoTokenizer.from_pretrained("agemagician/mlong-t5-tglobal-base")
    elif args.model_name == 'ko-longt5':
        tokenizer = AutoTokenizer.from_pretrained("KETI-AIR/long-ke-t5-base")


    model = NumberClassifier(args)
    model.to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], output_device=rank)
    if args.mode == 'final':
        model.load_state_dict(torch.load(f"checkpoints/{args.task}/student/{args.model_name}/train_v{args.version}/weak_ratio={args.weak_ratio}/best_loss.ckpt")['state_dict'])

    train_dataset = NumClassDataset(dirpath=args.data_path, 
                                    stage='train',
                                    tokenizer=tokenizer,
                                    args=args)
    train_dist_sampler = DistributedSampler(train_dataset, shuffle=True)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=args.batch_size,
                                  pin_memory=True,
                                  num_workers=num_worker,
                                  sampler=train_dist_sampler,
                                  collate_fn=num_collate_fn,
                                  drop_last=True)
    
    valid_dataset = NumClassDataset(dirpath=args.data_path, 
                                    stage='valid',
                                    tokenizer=tokenizer,
                                    args=args)
    valid_dist_sampler = DistributedSampler(valid_dataset, shuffle=False)
    valid_dataloader = DataLoader(valid_dataset,
                                  batch_size=args.batch_size,
                                  pin_memory=True,
                                  num_workers=num_worker,
                                  sampler=valid_dist_sampler,
                                  collate_fn=num_collate_fn,
                                  drop_last=True)

    logger.info(f"Train Data Length : {len(train_dataset)}")

    optimizer = AdamW(model.parameters(), lr=args.lr)
    num_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    num_training_steps = args.epochs * len(train_dataloader)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=150)

    print(num_training_steps)
    progress_bar = tqdm(range(num_training_steps))

    # load checkpoints
    if args.ckpt_path is not None:
        checkpoint = torch.load(args.ckpt_path)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        restart_epoch = checkpoint['epoch']+1
        train_overleap = checkpoint['train_step']
        valid_overleap = checkpoint['valid_step']
        print('Continue to training...')
    else:
        restart_epoch, train_overleap, valid_overleap = 0, 0, 0    

    train_global_steps = 0 + train_overleap
    valid_global_steps = 0 + valid_overleap
    eval_loss = 1e2
    eval_num_acc = 0
    for epoch in range(restart_epoch, args.epochs):
        epoch_start = time.time()
        torch.cuda.empty_cache()
        try:
            train_avg_loss, train_avg_num_acc, train_step = train(rank, model, device, logger, train_dataloader, optimizer, num_criterion, train_global_steps, writer, args, progress_bar)
            if rank == 0:
                writer.add_scalar('Epoch_Train/loss', train_avg_loss, epoch)
                writer.add_scalar('Epoch_Train/number accuracy', train_avg_num_acc, epoch)

                logger.info('='*100)
                logger.info(f'Train | epoch: {epoch:02d} | loss: {train_avg_loss:.4f} | number accuracy : {train_avg_num_acc:.4f}')
                logger.info('='*100)
        except Exception as e:
            logger.error(f'***** TRAIN ERROR : {e} *****')
        
        try:
            valid_avg_loss, valid_avg_num_acc, valid_step= valid(rank, model, device, logger, valid_dataloader, num_criterion, valid_global_steps, writer, args)
            if rank == 0:
                writer.add_scalar('Epoch_Valid/loss', valid_avg_loss, epoch)
                writer.add_scalar('Epoch_Valid/number accuracy', valid_avg_num_acc, epoch)

                checkpoint_dir = f'checkpoints/{save_path}'
                make_directory(checkpoint_dir)

                if eval_loss >= valid_avg_loss:
                    loss_savepath = f'./{checkpoint_dir}/best_loss.ckpt' # save the last checkpoint
                    save_best_checkpoint(model, optimizer, loss_savepath)
                    eval_loss = valid_avg_loss # update by average loss
                    logger.info(f'=======================Saved BEST Loss Checkpoints!!!! (epoch={epoch})=======================')

                # if eval_num_acc <= valid_avg_num_acc:
                #     score_savepath = f'./{checkpoint_dir}/best_score.ckpt' # save the last checkpoint
                #     save_best_checkpoint(model, optimizer, score_savepath)
                #     eval_num_acc = valid_avg_num_acc # update by average accuracy
                #     logger.info(f'=======================Saved BEST F1 Score Checkpoints!!!! (epoch={epoch})=======================')
                
                logger.info('='*100)
                logger.info(f'Valid | epoch: {epoch:02d} | loss: {valid_avg_loss:.4f} | number accuracy : {valid_avg_num_acc:.4f} | one epoch second : {(time.time() - epoch_start):.2f}s')
                logger.info('='*100)

                last_savepath = f'./{checkpoint_dir}/last.ckpt'
                save_last_checkpoint(epoch, model, optimizer, train_step, valid_step, last_savepath)
                logger.info(f'=======================Saved Last Checkpoints!!!! (epoch={epoch})=======================')
                
                train_global_steps += train_step
                valid_global_steps += valid_step

        except Exception as e:
            logger.error(f'***** VALID ERROR : {e} *****')

        lr_scheduler.step()

    print('Finish!!!!')
   

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=777)
    parser.add_argument('--model_name', type=str, default='multi-longt5') # 'longt5'
    parser.add_argument('--task', type=str, default='filings') # 'translation', 'filings'
    parser.add_argument('--max_len', type=int, default=4096)
    parser.add_argument('--batch_size', type=int, default=1) # 16
    parser.add_argument('--lr', type=float, default=3e-5, help='the learning rate')
    parser.add_argument('--epochs', type=int, default=1) # 30
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=12)
    parser.add_argument('--data_path', type=str, default='./data')
    parser.add_argument('--ckpt_path', type=str, default=None, help='load ckpt to continue trainig')
    parser.add_argument('--tb_logs', type=str, default=None, help='tensorboard log file path to continue training')
    parser.add_argument('--version', type=str, default='1', help='train version')
    parser.add_argument('--mode', type=str, default='teacher', help='set the mode (teacher, student or final)')
    parser.add_argument('--weak_ratio', type=float, default=10.0, help='weakly labeled data ratio')  # 0.5, 1.0, 2.0, 5.0, 10.0
    parser.add_argument('--setting', type=str, default='', help='description of train setting')
    args = parser.parse_args()

    set_random_seed(random_seed=args.seed)

    # ngpus_per_node = torch.cuda.device_count()
    ngpus_per_node = 2
    world_size = ngpus_per_node
    torch.multiprocessing.spawn(main, nprocs=ngpus_per_node, args=(args, ngpus_per_node))

