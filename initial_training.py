from __future__ import print_function, division

import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
#from PIL import Image
import os
from model import ft_net
from random_erasing import RandomErasing
import yaml
from shutil import copyfile
version =  torch.__version__
#fp16
from train import train_model 

class DictToObject:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)

def start_training(name, data_dir, ckpt, gpu_ids, prev_nclasses = None, previous_model_path=None):
    nclasses = prev_nclasses if prev_nclasses else len(os.listdir(f"{data_dir}/train"))
    # gpu_ids = '0'
    str_ids = gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        gid = int(str_id)
        if gid >=0:
            gpu_ids.append(gid)
    gpu_ids = gpu_ids

    # name = 'initial_train_ft_ResNet50'
    # data_dir = '/home/munem/codes/person_re_id/Market/pytorch'
    batchsize = 32
    erasing_p = 0.5 # 0
    lr = 0.05
    weight_decay = 5e-4
    total_epoch = 60
    linear_num = 512
    stride = 2
    droprate = 0.5
    warm_epoch = 0
    ins_gamma = 32
    adv = 0.0
    aiter = 10
    train_all_flg = False
    ibn = False
    return_feature = False

    h, w = 256, 128

    transform_train_list = [
            #transforms.RandomResizedCrop(size=128, scale=(0.75,1.0), ratio=(0.75,1.3333), interpolation=3), #Image.BICUBIC)
            transforms.Resize((h, w), interpolation=3),
            transforms.Pad(10),
            transforms.RandomCrop((h, w)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]

    transform_val_list = [
            transforms.Resize(size=(h, w),interpolation=3), #Image.BICUBIC
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]

    if erasing_p>0:
        transform_train_list = transform_train_list +  [RandomErasing(probability = erasing_p, mean=[0.0, 0.0, 0.0])]

    print(transform_train_list)
    data_transforms = {
        'train': transforms.Compose( transform_train_list ),
        'val': transforms.Compose(transform_val_list),
    }

    train_all = ''
    if train_all_flg:
        train_all = '_all'

    image_datasets = {}
    image_datasets['train'] = datasets.ImageFolder(os.path.join(data_dir, 'train' + train_all),
                                            data_transforms['train'])
    image_datasets['val'] = datasets.ImageFolder(os.path.join(data_dir, 'val'),
                                            data_transforms['val'])

    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=batchsize,
                                                shuffle=True, num_workers=2, pin_memory=True,
                                                prefetch_factor=2, persistent_workers=True) # 8 workers may work faster
                for x in ['train', 'val']}

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    # class_names = image_datasets['train'].classes

    # nclasses = len(class_names)
    # print(nclasses)

    opt_data = {
        "DG": False,
        "FSGD": False,
        "PCB": False,
        "adv": adv,
        "aiter": aiter,
        "arcface": False,
        "batchsize": batchsize,
        "circle": False,
        "color_jitter": False,
        "contrast": False,
        "cosface": False,
        "cosine": False,
        "data_dir": data_dir,
        "droprate": droprate,
        "erasing_p": erasing_p,
        "fp16": False,
        "gpu_ids": gpu_ids,
        "ibn": ibn,
        "ins_gamma": ins_gamma,
        "instance": False,
        "lifted": False,
        "linear_num": linear_num,
        "lr": lr,
        "name": name,
        "nclasses": nclasses,
        "sphere": False,
        "stride": stride,
        "total_epoch": total_epoch,
        "train_all": train_all_flg,
        "triplet": False,
        "use_NAS": False,
        "use_convnext": False,
        "use_dense": False,
        "use_efficient": False,
        "use_hr": False,
        "use_swin": False,
        "use_swinv2": False,
        "warm_epoch": warm_epoch,
        "weight_decay": weight_decay
    }

    opt_data = DictToObject(opt_data)

    if previous_model_path:
        model_structure = ft_net(prev_nclasses, stride = stride, ibn = ibn, linear_num=linear_num)
        model = load_network(model_structure, previous_model_path, gpu_ids)
        # model = previous_checkpoint
        # model.classifier.classifier = nn.Sequential()
        model = model.cuda()
    else:
        model = ft_net(nclasses, droprate, stride, circle = return_feature, ibn=ibn, linear_num=linear_num)
        model = model.cuda()

        if torch.cuda.get_device_capability()[0]>6 and len(gpu_ids)==1 and int(version[0])>1: # should be >=7 and one gpu
            torch.set_float32_matmul_precision('high')
            print("Compiling model... The first epoch may be slow, which is expected!")
            # https://huggingface.co/docs/diffusers/main/en/optimization/torch2.0
            model = torch.compile(model, mode="reduce-overhead", dynamic = True) # pytorch 2.0
    # nclasses = len(class_names)
    # print(model)
    # model to gpu
    optim_name = optim.SGD #apex.optimizers.FusedSGD

    # print(model)

    ignored_params = list(map(id, model.classifier.parameters() ))
    base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
    classifier_params = model.classifier.parameters()
    optimizer_ft = optim_name([
            {'params': base_params, 'lr': 0.1*opt_data.lr},
            {'params': classifier_params, 'lr': opt_data.lr}
        ], weight_decay=opt_data.weight_decay, momentum=0.9, nesterov=True)

    base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
    classifier_params = filter(lambda p: id(p) in ignored_params, model.parameters())
    optimizer_ft = optim_name([
            {'params': base_params, 'lr': 0.1*lr},
            {'params': classifier_params, 'lr': lr}
        ], weight_decay=weight_decay, momentum=0.9, nesterov=True)


    # Decay LR by a factor of 0.1 every 40 epochs
    exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=total_epoch*2//3, gamma=0.1)

    ######################################################################
    # Train and evaluate
    # ^^^^^^^^^^^^^^^^^^
    #
    # It should take around 1-2 hours on GPU. 
    #
    dir_name = os.path.join('./model',name)
    if not os.path.isdir(dir_name):
        os.mkdir(dir_name)
    #record every run
    copyfile('./train.py', dir_name+'/train.py')
    copyfile('./model.py', dir_name+'/model.py')

    # save opts
    with open('%s/opts.yaml'%dir_name,'w') as fp:
        yaml.dump(vars(opt_data), fp, default_flow_style=False)

    criterion = nn.CrossEntropyLoss()
    
    print(model)
    
    model = train_model(model, criterion, opt_data, optimizer_ft, exp_lr_scheduler, dataset_sizes, dataloaders,  num_epochs=total_epoch)

    save_filename = f'checkpoint/net_{ckpt}.pth'
    model_path = os.path.join('./model',opt_data.name,"net_last.pth")

    os.makedirs(os.path.dirname(save_filename), exist_ok=True)

    # Copy and rename the file
    shutil.copy(model_path, save_filename)
    shutil.copy(model_path.replace("net_last.pth", "opts.yaml"), save_filename.replace(f'net_{ckpt}.pth', f"opts_{ckpt}.yaml"))

    print(f"Model copied from {model_path} to {save_filename}")


def load_network(network, save_path, gpu_ids):
    # save_path = os.path.join('./model',name,'net_0%s.pth'%opt.which_epoch)
    try:
        network.load_state_dict(torch.load(save_path))
    except: 
        if torch.cuda.get_device_capability()[0]>6 and len(gpu_ids)==1 and int(version[0])>1: # should be >=7
            print("Compiling model...")
            # https://huggingface.co/docs/diffusers/main/en/optimization/torch2.0
            torch.set_float32_matmul_precision('high')
            network = torch.compile(network, mode="default", dynamic=True) # pytorch 2.0
        network.load_state_dict(torch.load(save_path))

    return network


if __name__ == "__main__":
 
    name = 'initial_train_ft_ResNet50'
    data_dir = '/home/munem/codes/person_re_id/Market/pytorch'
    ckpt = '0'
    gpu_ids = '0'
    nclasses = len(os.listdir(f"{data_dir}/train"))
    start_training(name, data_dir, ckpt, gpu_ids)