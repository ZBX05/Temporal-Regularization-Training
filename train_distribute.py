import os
import torch
from torch.amp import GradScaler
from torch.optim import AdamW,Adam,SGD,RMSprop
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F
from typing import Any
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from tensorboardX import SummaryWriter
import time
import logging
import argparse
import random
import numpy as np
from function import TRT_Loss,TET_Loss,FI_Observation,IC_Observation
from model import SNN
from dataset import load_dataset_imagenet

parser=argparse.ArgumentParser(description='Distributed training for spiking neural networks.')
# Device
parser.add_argument('--num_gpu',type=int,default=8,help='Number of GPUs to use. Default: 8.')
parser.add_argument('--seed',type=int,default=42,help='Random seed. Default: 42.')
parser.add_argument('--local_rank', type=int, default=0)
parser.add_argument('--world-size', default=2, type=int,help='number of distributed processes')
parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')
# Dataset
parser.add_argument('--dataset',type=str,choices=['ImageNet'],default='ImageNet',help='Dataset: ImageNet.')
#Training
parser.add_argument('--save_checkpoint',type=int,default=0,help='Whether to save the checkpoints. Default: False.')
parser.add_argument('--checkpoint_epochs',type=str,default='150-200-250',help='Epochs for saving the checkpoints. Default: 150-200-250.')
parser.add_argument('--optimizer',choices=['SGD','AdamW','Adam','RMSprop'],default='Adam',help='Choice of the optimizer - stochastic gradient descent with 0.9 momentum (SGD), SGD with 0.9 momentum and AdamW (AdamW), Adam (Adam), and RMSprop (RMSprop). Default: AdamW.')
parser.add_argument('--l1',type=float,default=0,help='L1 regularization coefficient. Default: 0.')
parser.add_argument('--l2',type=float,default=0,help='L2 regularization coefficient. Default: 0.')
parser.add_argument('--weight_decay',type=float,default=0,help='Weight decay. Default: 0.')
parser.add_argument('--criterion',choices=['MSE','BCE','CE'], default='CE',help='Choice of criterion (loss function) - mean squared error (MSE), binary cross entropy (BCE), cross entropy (CE, which already contains a logsoftmax activation function). Default: MSE.')
parser.add_argument('--tetloss',type=int,default=0,help='Whether to use the Temporal Efficient Training method. Default: False.')
parser.add_argument('--loss_means',type=float,default=1.0,help='Hyperparameter for TET. Recommend equal to the value of v_threshold. Default: 1.0.')
parser.add_argument('--trtloss',type=int,default=1,help='Whether to use the Temporal Regularization Training method. Default: True.')
parser.add_argument('--loss_decay',type=float,default=0.5,help='Means afctor for Temporal Regularization Training loss function, make all the potential increment around the means. Default: 0.5.')
parser.add_argument('--loss_lambda',type=float,default=1e-5,help='Lambda factor for Temporal Regularization Training loss function. Default: 0.00001.')
parser.add_argument('--loss_epsilon',type=float,default=1e-5,help='Hyperparameter of TRT: safegaurd value. Default: 1e-5.')
parser.add_argument('--loss_eta',type=float,default=0.05,help='Hyperparameter of TRT: loss-ratio factor. Default: 0.05.')
parser.add_argument('--mean_reduce',type=int,default=1,help='Whether to reduce the mean of the loss function. Default: True.')
parser.add_argument('--dropout',type=float,default=0.0,help='Dropout probability (applied only to fully-connected layers). Default: 0.')
parser.add_argument('--epochs',type=int,default=300,help='Number of training epochs Default: 300.')
parser.add_argument('--batch_size',type=int,default=64,help='Input batch size for training. Default: 256.')
parser.add_argument('--lr',type=float,default=1e-3,help='Learning rate. Default: 1e-3.')
parser.add_argument('--scheduler',type=int,default=1,help='Whether to use a learning rate scheduler (CosineAnnealingLR). Default: False.')
parser.add_argument('--amp',type=int,default=1,help='Whether to use automatic mixed precision training (to save memory). Default: True.')
parser.add_argument('--resume',type=int,default=0,help='Whether to resume training from a checkpoint. Default: False.')
parser.add_argument('--resume_path',type=str,default='',help='Path to the checkpoint for resuming training.')
# Network 'CONV_32_5_1_2_FC_1000_FC_10'
parser.add_argument('--init',type=int,default=1,help='Whether to init the conv layers. Default: True.')
parser.add_argument('--topology',type=str,default='CONV-28-5-1-2_FC-1000_FC-10',help='Choice of network topology. Format for convolutional layers: CONV_{output channels}-{kernel size}-{stride}-{padding}. Format for fully-connected layers: FC-{output units}.')
parser.add_argument('--norm',type=str,choices=['tdBN','No'],default='tdBN',help='Choice of normalization method - batch normalization (BN), temporal decoupled batch normalization (tdBN). Default: BN.')
parser.add_argument('--T',type=int,default=10,help='The time window for spiking neurons. Default: 10.')
parser.add_argument('--v_threshold',type=float,default=1.0,help='Threshold potential for spiking neurons. Default: 0.5.')
parser.add_argument('--v_reset',type=float,default=0.0,help='Reset potential for spiking neurons. Default: 0.')
parser.add_argument('--tau',type=float,default=2.0,help='Time constant for spiking neurons, decay factor equals to 1/tau. Default: 5.0')
parser.add_argument('--surrogate_type',choices=['sigmoid','triangle'],default='triangle',help='Choice of surrogate function for spiking neurons - sigmoid (sigmoid), dynamic zeroth order method (dzo), zeroth order method (zo), and pseudo-bp (pseudo). Default: dzo.')
#parser.add_argument('--surrogate_m',type=float,default=5)
parser.add_argument('--surrogate_param',type=float,default=1.0,help='Hyperparameter of the surrogate function. Default: 1.0.')

args=parser.parse_args()

seed=args.seed
torch.manual_seed(seed)
random.seed(seed)
os.environ['PYTHONHASHSEED']=str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True

torch.distributed.init_process_group(backend='nccl')
torch.cuda.set_device(args.local_rank)

experiment_path=os.path.dirname(os.path.abspath(__file__))+f'/{args.dataset}'

if args.v_reset<0:
    args.v_reset=None

args.model='Custom'

train_data_loader,test_data_loader,train_sampler,input_shape=load_dataset_imagenet(experiment_path+'/data',args.batch_size,True,True,
                                                                                     args.num_gpu*5)
args.label_size=1000
args.expend_time=True
if args.topology=='ResNet-34':
    args.model='ResNet-34'
    args.topology=f'CONV-64-7-2-3-3-2-1_RES-64-3=3-1=1-1=1_RES-64-3=3-1=1-1=1_RES-64-3=3-1=1-1=1_RES-128-3=3-2=1-1=1_RES-128-3=3-1=1-1=1_RES-128-3=3-1=1-1=1_RES-128-3=3-1=1-1=1_RES-256-3=3-2=1-1=1_RES-256-3=3-1=1-1=1_RES-256-3=3-1=1-1=1_RES-256-3=3-1=1-1=1_RES-256-3=3-1=1-1=1_RES-256-3=3-1=1-1=1_RES-512-3=3-2=1-1=1_RES-512-3=3-1=1-1=1_RES-512-3=3-1=1-1=1-_L-{args.label_size}'
if args.topology=='SEW-ResNet-34':
    # args.expend_time=False
    args.model='SEW-ResNet-34'
    args.topology=f'CONV-64-7-2-3-3-2-1_SEWRES~ADD-64-3=3-1=1-1=1_SEWRES~ADD-64-3=3-1=1-1=1_SEWRES~ADD-64-3=3-1=1-1=1_SEWRES~ADD-128-3=3-2=1-1=1_SEWRES~ADD-128-3=3-1=1-1=1_SEWRES~ADD-128-3=3-1=1-1=1_SEWRES~ADD-128-3=3-1=1-1=1_SEWRES~ADD-256-3=3-2=1-1=1_SEWRES~ADD-256-3=3-1=1-1=1_SEWRES~ADD-256-3=3-1=1-1=1_SEWRES~ADD-256-3=3-1=1-1=1_SEWRES~ADD-256-3=3-1=1-1=1_SEWRES~ADD-256-3=3-1=1-1=1_SEWRES~ADD-512-3=3-2=1-1=1_SEWRES~ADD-512-3=3-1=1-1=1_SEWRES~ADD-512-3=3-1=1-1=1-_L-{args.label_size}'

surrogate_param=args.surrogate_param
    
# if args.surrogate_type!='asgl':
#     assert args.surrogate_m>0,'m must be an integer greater than 0.'
# else:
#     assert 0<=args.surrogate_m<=1.0,'m indicates the probability of the spike mask, must be in [0,1].' 
assert args.tau>=1,'tau must be greater than or equal to 1.0.'
assert not(args.trtloss and args.criterion=='MSE'),'MSE is not supported in TET.'

model=SNN(args.topology,args.T,input_shape,args.dropout,args.norm,args.v_threshold,args.v_reset,args.tau,args.surrogate_type,
        surrogate_param,args.expend_time,args.init)
model=torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
model=model.cuda(args.local_rank)
model=torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank,
                                                find_unused_parameters=False)

def evaluate(model:torch.nn.Module,test_data_loader:DataLoader,criterion:Any) -> tuple[float,float]:
    model.eval()
    test_loss=0
    test_acc=0
    test_samples=0
    with torch.no_grad():
        for img,labels in tqdm(test_data_loader):
            img=img.cuda()
            labels=labels.cuda()

            output=model(img)
            loss=criterion(output,labels)

            test_samples+=labels.size(0)
            test_loss+=loss.item()*labels.size(0)

            test_acc+=(output.argmax(1)==labels).float().sum().item()
    
    return test_loss/test_samples,test_acc/test_samples

if __name__=='__main__':
    if args.local_rank==0:
        norm_str=args.norm+'_' if args.norm!='No' and 'CONV' in args.topology else ''
        topology=args.model if args.model!='Custom' else args.topology
        first_str='T'+str(args.T)+'_'+args.surrogate_type+f'_{norm_str}'+topology
        if args.trtloss:
            first_str=f'TRT({args.criterion})_'+first_str
        else:
            first_str=args.criterion+'_'+first_str

    checkpoint = None
    if args.resume:
        map_location=f'cuda:{args.local_rank}'
        checkpoint=torch.load(args.resume_path,map_location=map_location)
        epoch_resume = checkpoint["epoch"]
        if args.local_rank == 0:
            first_str=f'Resume_{epoch_resume+1}_'+first_str
    
    if args.local_rank==0:
        time_str=time.strftime(r'%Y-%m-%d_%H-%M-%S')
        result_root_path=experiment_path+'/result/'+first_str+'_'+time_str
        result_logs_path=experiment_path+'/result/'+first_str+'_'+time_str+'/logs'
        result_weight_path=experiment_path+'/result/'+first_str+'_'+time_str+'/weights'
        if not os.path.exists(experiment_path+'/result/'+first_str+time_str):
            os.makedirs(result_root_path)
            os.makedirs(result_logs_path)
            os.makedirs(result_weight_path)
        logging.basicConfig(level=logging.INFO,filename=result_root_path+'/train.log',filemode='w')
        for arg in args._get_kwargs():
            logging.info(f'{arg[0]}={arg[1]}')
        logging.info(f'Model structure:\n{model}')

        # model.to(device)
        writer=SummaryWriter(result_logs_path)
        # with torch.no_grad():
        #     example_input,_=next(iter(train_data_loader))
        #     writer.add_graph(model,example_input.to(device))
    
    epochs=args.epochs

    if args.optimizer=='SGD':
            optimizer=SGD(model.parameters(),lr=args.lr,momentum=0.9,nesterov=False)
    elif args.optimizer=='AdamW':
            optimizer=AdamW(model.parameters(),lr=args.lr)
    elif args.optimizer=='Adam':
            optimizer=Adam(model.parameters(),lr=args.lr)
    elif args.optimizer=='RMSprop':
            optimizer=RMSprop(model.parameters(),lr=args.lr)
    else:
        raise NameError('Optimizer '+str(args.optimizer)+' not supported!')
    
    if args.criterion=='MSE':
        criterion=lambda output,labels:F.mse_loss(output,F.one_hot(labels,args.label_size).float())
    elif args.criterion=='BCE':
        criterion=F.binary_cross_entropy
    elif args.criterion=='CE':
        criterion=F.cross_entropy
    else:
        raise NameError('Loss '+str(args.criterion)+' not supported!')
    
    if args.scheduler:
        scheduler=CosineAnnealingLR(optimizer,eta_min=0,T_max=epochs)
    else:
        scheduler=None
    
    amp=False
    if args.amp:
         amp=True
         scaler=GradScaler(device='cuda')
    
    trt_loss=args.trtloss
    if trt_loss:
        loss_lambda=args.loss_lambda
        loss_decay=args.loss_decay
        loss_epsilon=args.loss_epsilon
        loss_eta=args.loss_eta
        # loss_means=args.loss_means
    
    tet_loss=args.tetloss
    if tet_loss:
        tet_lambda=args.loss_lambda
        tet_means=args.loss_means
    
    if args.mean_reduce:
        get_backward_loss=lambda loss:loss.mean()
    else:
        get_backward_loss=lambda loss:loss
    
    save_checkpoint=False
    if args.save_checkpoint:
        save_checkpoint=True
        checkpoint_epochs=[int(epoch) for epoch in args.checkpoint_epochs.split('-')]

    if args.resume:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        loss=checkpoint.get("loss", None)
        if amp and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
    else:
        epoch_resume=0

    best_test_acc=0
    best_test_loss=0
    best_epoch=0
    if args.local_rank==0:
        train_acc_list=[]
        test_acc_list=[]
        train_loss_list=[]
        test_loss_list=[]
    for epoch in range(epoch_resume,epochs):
        model.train()
        train_loss=0
        train_acc=0
        train_samples=0
        sampler=train_data_loader.sampler
        if isinstance(sampler,DistributedSampler):
            sampler.set_epoch(epoch)
        else:
            raise TypeError(f'Except Sampler but get type `{type(sampler)}`.')
        for img,labels in tqdm(train_data_loader):
            img=img.cuda()
            labels=labels.cuda()
            optimizer.zero_grad()
            if amp:
                with torch.amp.autocast(device_type='cuda'):
                    if trt_loss or tet_loss:
                        output=model(img,True)
                        if trt_loss:
                            loss=TRT_Loss(model,output,labels,criterion,loss_decay,loss_lambda,loss_epsilon,loss_eta)
                        elif tet_loss:
                            loss=TET_Loss(output,labels,criterion,tet_means,tet_lambda)
                        output=output.mean(1)
                    else:
                        output=model(img)
                        loss=criterion(output,labels)

                    loss=get_backward_loss(loss)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                if trt_loss or tet_loss:
                    output=model(img,True)
                    if trt_loss:
                        loss=TRT_Loss(model,output,labels,criterion,loss_decay,loss_lambda,loss_epsilon,loss_eta)
                    elif tet_loss:
                        loss=TET_Loss(output,labels,criterion,tet_means,tet_lambda)
                    output=output.mean(1)
                else:
                    output=model(img)
                    loss=criterion(output,labels)
                
                loss=get_backward_loss(loss)
                loss.backward()
                optimizer.step()
            train_samples+=labels.size(0)
            train_loss+=loss.item()*labels.size(0)

            train_acc+=(output.argmax(1)==labels).float().sum().item()
        # Reduce metrics in all ranks
        metrics = torch.tensor([train_loss, train_acc, train_samples], device=labels.device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        train_loss, train_acc, train_samples = metrics.tolist()
        train_loss /= train_samples
        train_acc /= train_samples
        
        if args.local_rank == 0:
            test_loss, test_acc = evaluate(model, test_data_loader, criterion)
            if test_acc > best_test_acc or (test_acc == best_test_acc and test_loss < best_test_loss):
                best_test_acc = test_acc
                best_test_loss = test_loss
                best_epoch = epoch + 1
                param = args.surrogate_param
                torch.save(
                    model.module.state_dict(),
                    result_weight_path + f'/{first_str}_{args.surrogate_type}{param}_{epoch+1}_{test_loss}_{test_acc}.pth'
                )
        
            train_acc_list.append(train_acc)
            train_loss_list.append(train_loss)
            test_acc_list.append(test_acc)
            test_loss_list.append(test_loss)
            tags = ['train_loss','train_acc','test_loss','test_acc']
            writer.add_scalar(tags[0], train_loss, epoch+1)
            writer.add_scalar(tags[1], train_acc, epoch+1)
            writer.add_scalar(tags[2], test_loss, epoch+1)
            writer.add_scalar(tags[3], test_acc, epoch+1)
            print('Epoch {:3d}: Train loss: {:4f} | Train acc: {:3f} | Test loss: {:4f} | Test acc: {:3f}'
                  .format(epoch+1, train_loss, train_acc, test_loss, test_acc))
            logging.info('Epoch {:3d}: Train loss: {:4f} | Train acc: {:3f} | Test loss: {:4f} | Test acc: {:3f}'
                  .format(epoch+1, train_loss, train_acc, test_loss, test_acc))
        if scheduler is not None:
            scheduler.step()
    if args.local_rank==0:
        print(f'Best test accuracy: {best_test_acc} at epoch {best_epoch}')
        logging.info(f'Best test accuracy: {best_test_acc} at epoch {best_epoch}')
        writer.close()
