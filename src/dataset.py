import os
import glob
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Config is defined globally to ensure consistent image sizing
IMAGE_SIZE = (105, 105)

class SignatureDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.authentic_files = glob.glob(os.path.join(root_dir, "authentic", "*.png"))
        self.forged_files = glob.glob(os.path.join(root_dir, "forged", "*.png"))
        
        if not self.authentic_files or not self.forged_files:
            raise RuntimeError(f"Dataset empty at {root_dir}.")

    def __len__(self):
        return min(len(self.authentic_files), len(self.forged_files)) * 2

    def __getitem__(self, index):
        is_same = random.randint(0, 1) == 0
        img0_path = random.choice(self.authentic_files)
        
        if is_same:
            img1_path = random.choice(self.authentic_files)
            label = torch.tensor([0], dtype=torch.float32)
        else:
            img1_path = random.choice(self.forged_files)
            label = torch.tensor([1], dtype=torch.float32)
            
        img0 = self._load_process(img0_path)
        img1 = self._load_process(img1_path)
        
        return img0, img1, label

    def _load_process(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, IMAGE_SIZE)
        img = np.invert(img)
        img = torch.from_numpy(img).float() / 255.0
        return img.unsqueeze(0)