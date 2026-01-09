
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk
import cv2
from scipy import ndimage

def same_seeds(seed):
    # Python built-in random module
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

same_seeds(24)

def random_remove_frames(cine_imgs, ratio):
    C = cine_imgs.shape[0]
    num_to_remove = int(ratio*C)
    index = np.random.randint(1, num_to_remove + 1)
    indices_to_remove = random.sample(range(1, C), index)

    mask = torch.ones(C, dtype=torch.bool)
    mask[indices_to_remove] = False
    cine_imgs = cine_imgs[mask, :, :]
    return cine_imgs

def data_augment(image, shift=10.0, rotate=10.0, scale=0.1, intensity=0.1, flip=False):
    # Perform affine transformation on image and label, which are 4D tensors of dimension (N, C, X, Y).
    image2 = np.zeros(image.shape, dtype='float32')
    for i in range(image.shape[0]):
        # Random affine transformation using normal distributions
        shift_var = [np.clip(np.random.normal(), -3, 3) * shift, np.clip(np.random.normal(), -3, 3) * shift]
        rotate_var = np.clip(np.random.normal(), -3, 3) * rotate
        scale_var = 1 + np.clip(np.random.normal(), -3, 3) * scale
        intensity_var = 1 + np.clip(np.random.normal(), -0.5, 0) * intensity

        # Apply affine transformation (rotation + scale + shift) to training images
        row, col = image.shape[2:]
        M = cv2.getRotationMatrix2D((row / 2, col / 2), rotate_var, 1.0 / scale_var)
        M[:, 2] += shift_var
        for c in range(image.shape[1]):
            image2[i, c] = ndimage.interpolation.affine_transform(image[i, c], M[:, :2], M[:, 2], order=1)

        if np.random.uniform() >= 0.67:
            image2[i, :] *= intensity_var

        if flip:
            if np.random.uniform() >= 0.67:
                image2[i, :] = image2[i, :, ::-1, :]
            elif np.random.uniform() <= 0.33:
                image2[i, :] = image2[i, :, :, ::-1]
    return image2

def normalize_data(img_np):
    # preprocessing
    cm = np.median(img_np)
    img_np = img_np / (8*cm + 0.0001)
    img_np[img_np < 0] = 0.0
    img_np[img_np >1.0] = 1.0
    return img_np

def load_nii_to_tensor(file_path):
    img = sitk.ReadImage(file_path)
    data = sitk.GetArrayFromImage(img)
    normed_data = normalize_data(data)
    return normed_data

def read_info_cfg(file_path):
    info = {}
    with open(file_path, 'r') as f:
        for line in f:
            key, value = line.strip().split(': ')
            if key in ['ED', 'ES', 'NbFrame']:
                info[key] = int(value)
            elif key in ['Height', 'Weight']:
                info[key] = float(value)
            else:
                info[key] = value
    return info

def get_es_value(file_path):
    info = read_info_cfg(file_path)
    return info.get('ES')

def mask_tensor(file_path):
    config_path = os.path.dirname(os.path.dirname(file_path))
    config_path = os.path.join(config_path, 'Info.cfg')
    es_value = get_es_value(config_path)
    ed_mask_path = file_path.replace('.nii.gz', '_frame01.nii.gz')
    ed_mask = sitk.ReadImage(ed_mask_path)
    ed_mask = sitk.GetArrayFromImage(ed_mask)
    ed_mask = torch.tensor(ed_mask)
    ed_mask = ed_mask.unsqueeze(0)
    str_es_value = "{:02d}".format(es_value)
    es_mask_path = ed_mask_path.replace('_frame01.nii.gz', '_frame'+str_es_value+'.nii.gz')
    es_mask = sitk.ReadImage(es_mask_path)
    es_mask = sitk.GetArrayFromImage(es_mask)
    es_mask = torch.tensor(es_mask)
    es_mask = es_mask.unsqueeze(0)

    return ed_mask, es_mask, es_value

class ACDCDataset(Dataset):
    def __init__(self, data_path, data_type, random_remove=False):
        super().__init__()
        self.data_path, self.data_type = data_path, data_type
        fp = open('{}/{}/cine_files.txt'.format(self.data_path, self.data_type),'r')
        imgseqs=[]
        for line in fp:
            line = line.strip('\n')
            line = line.strip()
            if line:
                imgseqs.append(line)
        self.imgseqs = imgseqs
        self.num = len(self.imgseqs)
        self.indices = list(range(self.num))
        self.random_remove = random_remove
        self.frames_length = 25
        if self.data_type == 'train':
            random.shuffle(self.indices)
        
    def __len__(self):
        return self.num

    def __getitem__(self, indx):
        idx = self.indices[indx % self.num]
        seq_path = self.imgseqs[idx]
        cine_imgs = load_nii_to_tensor(seq_path)
        context = 0

        if self.data_type == 'train':
            cine_imgs = cine_imgs + np.random.normal(scale=0.01, size=cine_imgs.shape)

            cine_imgs = data_augment(cine_imgs[np.newaxis], shift=10.0, rotate=10.0, scale=0.1, \
                                                     intensity=0.1, flip=True)
            cine_imgs = np.squeeze(cine_imgs)
            if self.random_remove:
                cine_imgs = random_remove_frames(cine_imgs, ratio=0.5)
            
            cine_imgs = torch.tensor(cine_imgs).clone().detach()
            return seq_path, cine_imgs, context
        elif self.data_type == 'test':
            ed_mask, es_mask, es_value = mask_tensor(seq_path)
            return seq_path, torch.tensor(cine_imgs).clone().detach(), context, ed_mask, es_mask, es_value
        else:
            return seq_path, torch.tensor(cine_imgs), context     


