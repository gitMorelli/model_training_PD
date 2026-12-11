import lightning as L
import random
import torch

def set_randomicity(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    #with lightning 
    L.seed_everything(seed, workers=True) 