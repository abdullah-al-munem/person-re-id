import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import sys
import tqdm
import yaml
import torch
import shutil
import collections
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
from torchvision import transforms
from model import ft_net
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score
from utils import fuse_all_conv_bn
version =  torch.__version__

from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union

from PIL import Image

import tensorflow as tf
# from keras.backend.tensorflow_backend import set_session
from tensorflow.python.keras.backend import set_session
from collections import Counter

from organization_training_data import organization_images, organization_images_v2
from initial_training import start_training
from evaluate_model import evaluate_model_performance
# learning
START = 1
END = 25
LAMBDA = 0.85
NUM_EPOCH = 20
BATCH_SIZE = 32
gpu_ids = "0"
h, w = 256, 128

class DictToObject:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)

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

def pil_loader(path: str) -> Image.Image:
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


# TODO: specify the return type
def accimage_loader(path: str) -> Any:
    import accimage

    try:
        return accimage.Image(path)
    except OSError:
        # Potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)


def default_loader(path: str) -> Any:
    from torchvision import get_image_backend

    if get_image_backend() == "accimage":
        return accimage_loader(path)
    else:
        return pil_loader(path)
    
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

def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def extract_feature(opt_data, model, img):
    #features = torch.FloatTensor()
    # count = 0
    n, c, h, w = img.size()
    # count += n
    # print(count)
    ff = torch.FloatTensor(n,opt_data.linear_num).zero_().cuda()

    for i in range(2):
        if(i==1):
            img = fliplr(img)
        input_img = Variable(img.cuda())
        outputs = model(input_img) 
        ff += outputs

    fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
    ff = ff.div(fnorm.expand_as(ff))

    if isinstance(ff, torch.Tensor):  # Check if it's a tensor
        if ff.is_cuda:  # If tensor is on GPU, move it to CPU
            ff = ff.cpu()
        return ff.detach().numpy()  # Detach if needed and convert to NumPy

    return ff

unlabeled_images = []
unlabeled_image_paths = []
unlabeled_image_path = "/home/munem/codes/person_re_id/unlabeled_images"
all_images = os.listdir(unlabeled_image_path)
for image_file in tqdm.tqdm(all_images):
    image_path = f"{unlabeled_image_path}/{image_file}"
    image_sample = default_loader(image_path)
    image_sample = data_transforms(image_sample)
    unlabeled_images.append(image_sample)
    unlabeled_image_paths.append(image_file)

print("unlabeled_images len:", len(unlabeled_images))

# # use GPU to calculate the similarity matrix  
# center_t = tf.placeholder(tf.float32, (None, None))
# other_t = tf.placeholder(tf.float32, (None, None))
# center_t_norm = tf.nn.l2_normalize(center_t, dim=1)
# other_t_norm = tf.nn.l2_normalize(other_t, dim=1)
# similarity = tf.matmul(center_t_norm, other_t_norm, transpose_a=False, transpose_b=True)

# # session
# config = tf.ConfigProto()
# config.gpu_options.allow_growth = True
# sess = tf.Session(config=config)
# set_session(sess)

# Define the similarity calculation function
@tf.function
def calculate_similarity(center_features, other_features):
    # Normalize the features
    center_normalized = tf.nn.l2_normalize(center_features, axis=1)
    other_normalized = tf.nn.l2_normalize(other_features, axis=1)
    
    # Calculate similarity matrix
    similarity = tf.matmul(center_normalized, other_normalized, transpose_b=True)
    return similarity

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)


for ckpt in range(START, END+1):
    with open(f'checkpoint/opts_{ckpt-1}.yaml', "r") as file:
        opt_data = yaml.safe_load(file)
    opt_data = DictToObject(opt_data)
    str_ids = gpu_ids.split(',')

    gpu_ids_li = []
    for str_id in str_ids:
        id = int(str_id)
        if id >=0:
            gpu_ids_li.append(id)
    previous_model_path = f'checkpoint/net_{ckpt-1}.pth'
    model_structure = ft_net(opt_data.nclasses, stride = opt_data.stride, ibn = opt_data.ibn, linear_num=opt_data.linear_num)
    previous_model = load_network(model_structure, previous_model_path, gpu_ids_li)
    previous_model.classifier.classifier = nn.Sequential()
    previous_model = previous_model.eval()
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        previous_model = previous_model.cuda()

    previous_model = fuse_all_conv_bn(previous_model)
    # print(previous_model)

    # extract features
    features = []
    for img in tqdm.tqdm(unlabeled_images):
        feature = extract_feature(opt_data, previous_model, img.unsqueeze(0))
        # print(np.squeeze(feature).shape)
        features.append(np.squeeze(feature))
    features = np.array(features)
    print(features.shape)

    NUM_CLUSTER = opt_data.nclasses
    # NUM_CLUSTER = 702
    # clustering
    kmeans = KMeans(n_clusters=NUM_CLUSTER).fit(features)
    
    # select centers
    distances = kmeans.transform(features) # num images * NUM_CLUSTER
    center_idx = np.argmin(distances, axis=0)
    centers = [features[i] for i in center_idx]
    
    # calculate similarity matrix
    # similarities = sess.run(similarity, {center_t: centers, other_t: features}) # NUM_CLUSTER * num images

    # # select reliable images
    # reliable_image_idx = np.unique(np.argwhere(similarities > LAMBDA)[:,1])
    # print ('ckpt %d: # reliable images %d'%(ckpt, len(reliable_image_idx)))
    

    # Calculate similarity matrix using TF2
    centers_tensor = tf.convert_to_tensor(centers, dtype=tf.float32)
    features_tensor = tf.convert_to_tensor(features, dtype=tf.float32)
    similarities = calculate_similarity(centers_tensor, features_tensor)
    
    # Convert to numpy for further processing
    similarities = similarities.numpy()  # NUM_CLUSTER x num_images    

    # Select reliable images
    reliable_image_idx = np.unique(np.argwhere(similarities > LAMBDA)[:,1])
    print(f'Number of reliable images: {len(reliable_image_idx)}')
    print(reliable_image_idx.shape, reliable_image_idx[:5])

    sys.stdout.flush()
    image_paths = [unlabeled_image_paths[i] for i in reliable_image_idx]
    labels = [kmeans.labels_[i] for i in reliable_image_idx]
    label_counts = Counter(labels)
    # Filter labels with at least 10 occurrences
    # labels = [str(label).zfill(4) for label in labels if label_counts[label] >= 3]
    # Filter both labels and image_paths together
    filtered_data = [(image_paths[i], str(labels[i]).zfill(4)) for i in range(len(labels)) if label_counts[labels[i]] >= 3]

    # Unzip the filtered data
    image_paths, labels = zip(*filtered_data) if filtered_data else ([], [])


    # print(label_counts, len(labels), len(filtered_labels))
    # exit()
    #======
    # Define range for number of clusters
    # min_clusters = 100
    # max_clusters = opt_data.nclasses  

    # best_score = -1
    # best_k = None
    # best_model = None

    # # Find the optimal number of clusters using the Silhouette score
    # for k in tqdm.tqdm(range(min_clusters, max_clusters + 1)):
    #     kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(features)
    #     labels = kmeans.labels_
        
    #     score = silhouette_score(features, labels)
    #     print(f"K={k}, Silhouette Score={score:.4f}")

    #     if score > best_score:
    #         best_score = score
    #         best_k = k
    #         best_model = kmeans

    # # Use the best K-Means model
    # print(f"Optimal number of clusters: {best_k}")
    # kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(features)

    # # Compute distances to cluster centers
    # distances = kmeans.transform(features)  # Shape: (num_images, best_k)

    # # Select closest points to each cluster center (cluster medoids)
    # center_idx = np.argmin(distances, axis=0)
    # centers = [features[i] for i in center_idx]

    # # Convert to TensorFlow tensors
    # centers_tensor = tf.convert_to_tensor(centers, dtype=tf.float32)
    # features_tensor = tf.convert_to_tensor(features, dtype=tf.float32)

    # # Compute similarity matrix
    # similarities = calculate_similarity(centers_tensor, features_tensor).numpy()

    # # Select reliable images using LAMBDA
    # reliable_image_idx = np.unique(np.argwhere(similarities > LAMBDA)[:, 1])
    # print(f'Number of reliable images: {len(reliable_image_idx)}')
    # print(reliable_image_idx.shape, reliable_image_idx[:5])

    # # Extract image paths and labels
    # image_paths = [unlabeled_image_paths[i] for i in reliable_image_idx]
    # labels = [kmeans.labels_[i] for i in reliable_image_idx]

    #===============

    print(len(image_paths), image_paths[0])
    print(len(labels), labels[0])
    # exit()
    destination_folder_path = "incremental_training"
    if os.path.exists(destination_folder_path):
        shutil.rmtree(destination_folder_path)
    
    os.makedirs(destination_folder_path)

    label_stat = collections.defaultdict(lambda :0)
    for idx in tqdm.tqdm(range(len(image_paths))):
        image_file = image_paths[idx]
        label = labels[idx]
        label_stat[label] += 1
        os.makedirs(f"{destination_folder_path}/{label}", exist_ok=True)
        source_image_path = f"{unlabeled_image_path}/{image_file}"
        destination_image_path = f"{destination_folder_path}/{label}/{label}_{image_file}"
        shutil.copy(source_image_path, destination_image_path)
    
    print(label_stat)

    if os.path.exists("training_data"):
        shutil.rmtree("training_data")
        
    # organization_images()
    organization_images_v2()

    if ckpt == 1:
        evaluate_model_performance(name='initial_train_ft_ResNet50',  data_dir="/home/munem/codes/person_re_id/DukeMTMC-reID/pytorch", save_path='checkpoint/net_0.pth')
    else:
        evaluate_model_performance(name=f'unsupervised_training_iter_{ckpt-1}',  data_dir="/home/munem/codes/person_re_id/DukeMTMC-reID/pytorch", save_path=f'checkpoint/net_{ckpt-1}.pth')

    previous_model_path = f'checkpoint/net_{ckpt-1}.pth'
    model_structure = ft_net(opt_data.nclasses, stride = opt_data.stride, ibn = opt_data.ibn, linear_num=opt_data.linear_num)
    previous_model = load_network(model_structure, previous_model_path, gpu_ids_li)
    previous_model.classifier.classifier = nn.Sequential()
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        previous_model = previous_model.cuda()


    start_training(name=f"unsupervised_training_iter_{ckpt}", data_dir="/home/munem/codes/person_re_id/training_data/pytorch", ckpt=ckpt, gpu_ids = gpu_ids, nclasses=NUM_CLUSTER, previous_checkpoint=previous_model)

    evaluate_model_performance(name=f"unsupervised_training_iter_{ckpt}",  data_dir="/home/munem/codes/person_re_id/DukeMTMC-reID/pytorch", save_path=f"checkpoint/net_{ckpt}.pth")




    
    





    
    
