# -*- coding: utf-8 -*-

from __future__ import print_function, division

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import time
import os
import scipy.io
import yaml
import math
from tqdm import tqdm
from model import ft_net
from utils import fuse_all_conv_bn
version =  torch.__version__

######################################################################
# Load model
#---------------------------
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


######################################################################
# Extract feature
# ----------------------
#
# Extract feature from  a trained model.
#
def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def extract_feature(opt_data, model,dataloaders):
    #features = torch.FloatTensor()
    # count = 0
    pbar = tqdm()

    for iter, data in enumerate(dataloaders):
        img, label = data
        n, c, h, w = img.size()
        # count += n
        # print(count)
        pbar.update(n)
        ff = torch.FloatTensor(n,opt_data.linear_num).zero_().cuda()

        for i in range(2):
            if(i==1):
                img = fliplr(img)
            input_img = Variable(img.cuda())
            for scale in opt_data.ms:
                if scale != 1:
                    # bicubic is only  available in pytorch>= 1.1
                    input_img = nn.functional.interpolate(input_img, scale_factor=scale, mode='bicubic', align_corners=False)
                outputs = model(input_img) 
                ff += outputs
        # norm feature
        
        fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
        ff = ff.div(fnorm.expand_as(ff))

        
        if iter == 0:
            features = torch.FloatTensor( len(dataloaders.dataset), ff.shape[1])
        #features = torch.cat((features,ff.data.cpu()), 0)
        start = iter*opt_data.batchsize
        end = min( (iter+1)*opt_data.batchsize, len(dataloaders.dataset))
        features[ start:end, :] = ff
    pbar.close()
    return features

def get_id(img_path):
    camera_id = []
    labels = []
    for path, v in img_path:
        #filename = path.split('/')[-1]
        filename = os.path.basename(path)
        label = filename[0:4]
        camera = filename.split('c')[1]
        if label[0:2]=='-1':
            labels.append(-1)
        else:
            labels.append(int(label))
        camera_id.append(int(camera[0]))
    return camera_id, labels


def test_model(opt_data, save_path):
    config_path = os.path.join('./model',opt_data.name,'opts.yaml')
    with open(config_path, 'r') as stream:
            config = yaml.load(stream, Loader=yaml.FullLoader) 

    stride = config['stride']

    if 'nclasses' in config: # tp compatible with old config files
        nclasses = config['nclasses']
    else: 
        nclasses = 751 

    if 'ibn' in config:
        ibn = config['ibn']
    if 'linear_num' in config:
        linear_num = config['linear_num']

    # print(nclasses, save_path)
    # exit()
    str_ids = opt_data.gpu_ids
    # print("str_ids", str_ids)
    #which_epoch = opt.which_epoch
    name = opt_data.name
    test_dir = opt_data.test_dir

    gpu_ids = []
    for str_id in str_ids:
        id = int(str_id)
        if id >=0:
            gpu_ids.append(id)

    print('We use the scale: %s'%opt_data.ms)
    str_ms = opt_data.ms.split(',')
    ms = []
    for s in str_ms:
        s_f = float(s)
        ms.append(math.sqrt(s_f))

    opt_data.ms = ms
    
    print("ms",ms)
    
    h, w = 256, 128

    data_transforms = transforms.Compose([
            transforms.Resize((h, w), interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ############### Ten Crop        
            #transforms.TenCrop(224),
            #transforms.Lambda(lambda crops: torch.stack(
            #   [transforms.ToTensor()(crop) 
            #      for crop in crops]
            # )),
            #transforms.Lambda(lambda crops: torch.stack(
            #   [transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(crop)
            #       for crop in crops]
            # ))
    ])


    data_dir = test_dir

    image_datasets = {x: datasets.ImageFolder( os.path.join(data_dir,x) ,data_transforms) for x in ['gallery','query']}
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=opt_data.batchsize,
                                             shuffle=False, num_workers=16) for x in ['gallery','query']}
    class_names = image_datasets['query'].classes
    use_gpu = torch.cuda.is_available()

    gallery_path = image_datasets['gallery'].imgs
    query_path = image_datasets['query'].imgs

    gallery_cam,gallery_label = get_id(gallery_path)
    query_cam,query_label = get_id(query_path)

    ######################################################################
    # Load Collected data Trained model
    print('-------test-----------')

    model_structure = ft_net(opt_data.nclasses, stride = opt_data.stride, ibn = opt_data.ibn, linear_num=opt_data.linear_num)

    model = load_network(model_structure, save_path, gpu_ids)
    model.classifier.classifier = nn.Sequential()

    print(model)
    # Change to test mode
    model = model.eval()
    if use_gpu:
        model = model.cuda()

    model = fuse_all_conv_bn(model)
    # print(model)
    # Extract feature
    since = time.time()
    with torch.no_grad():
        gallery_feature = extract_feature(opt_data, model,dataloaders['gallery'])
        query_feature = extract_feature(opt_data, model,dataloaders['query'])
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.2f}s'.format(
                time_elapsed // 60, time_elapsed % 60))
    # Save to Matlab for check
    result = {'gallery_f':gallery_feature.numpy(),'gallery_label':gallery_label,'gallery_cam':gallery_cam,'query_f':query_feature.numpy(),'query_label':query_label,'query_cam':query_cam}
    scipy.io.savemat('pytorch_result.mat',result)

    print(opt_data.name)
    result = './model/%s/result.txt'%opt_data.name

    if use_gpu:
        os.system('python evaluate_gpu.py | tee -a %s'%result)
    else:
        os.system('python evaluate.py | tee -a %s'%result)

    
