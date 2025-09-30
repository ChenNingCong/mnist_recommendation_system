import torch
from model import Autoencoder
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from dataclasses import dataclass
def load_model_encoder(path = "models/autoencoder_mnist_80.pth"):
    model = torch.compile(Autoencoder(5))
    model.load_state_dict(torch.load(path))
    model : Autoencoder = model._orig_mod
    return model.encoder

@dataclass
class Output:
    imgs : datasets.MNIST
    features : np.ndarray

def zscore_norm(x):
    # Calculate the mean and standard deviation for each feature (column)
    # `dim=0` calculates statistics down the rows, across the batch dimension.
    # `keepdim=True` ensures the output shape is (1, C), which allows for broadcasting.
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True)

    # Perform z-score normalization
    normalized_x = (x - mean) / std
    return normalized_x
import os
@torch.no_grad
def encode_dataset(path : str = "data/feature.npy"):
    if os.path.exists(path):
        features = np.load(path)
    else:
        transform = transforms.ToTensor()
        train_dataset = datasets.MNIST(root='./data', train=True, download=False, transform=transform)
        train_loader = DataLoader(dataset=train_dataset, batch_size=1024, shuffle=False, drop_last=False)
        encoder = load_model_encoder().cuda()
        all_imgs = []

        for data in train_loader:
            img, l = data
            img_t = img.view(img.size(0), -1).cuda()
            output = encoder(img_t)
            all_imgs.append(output)
        features = zscore_norm(torch.cat(all_imgs))
        np.save(path, features.cpu().numpy())
    return Output(datasets.MNIST(root='./data', train=True, download=False), features)

def load_dataset():
    return encode_dataset()