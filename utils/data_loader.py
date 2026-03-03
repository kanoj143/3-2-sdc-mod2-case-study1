import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import yaml
import glob
from tqdm import tqdm
import logging

class SelfDrivingDataset(Dataset):
    def __init__(self, images_dir, labels_dir, config_path='config/config.yaml', transform=None):
        """
        Dataset class for self-driving car object detection
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Get image files
        self.image_files = sorted(glob.glob(os.path.join(images_dir, '*.jpg')) + 
                                  glob.glob(os.path.join(images_dir, '*.png')) +
                                  glob.glob(os.path.join(images_dir, '*.jpeg')))
        
        # Load class names
        self.class_names = self.load_class_names()
        
        self.logger = logging.getLogger(__name__)
        
    def load_class_names(self):
        """Load class names from file"""
        class_file = self.config['classes']['file']
        with open(class_file, 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
        return class_names
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load corresponding label
        boxes = []
        labels = []
        
        if self.labels_dir:
            label_path = os.path.join(
                self.labels_dir,
                os.path.basename(img_path).replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt')
            )
            
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f.readlines():
                        data = line.strip().split()
                        if len(data) >= 5:
                            class_id = int(data[0])
                            x_center = float(data[1])
                            y_center = float(data[2])
                            width = float(data[3])
                            height = float(data[4])
                            
                            # Convert YOLO format to [x1, y1, x2, y2]
                            x1 = (x_center - width/2) * image.shape[1]
                            y1 = (y_center - height/2) * image.shape[0]
                            x2 = (x_center + width/2) * image.shape[1]
                            y2 = (y_center + height/2) * image.shape[0]
                            
                            boxes.append([x1, y1, x2, y2])
                            labels.append(class_id)
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Apply transformations
        if self.transform:
            augmented = self.transform(image=image, bboxes=boxes, class_labels=labels)
            image = augmented['image']
            boxes = np.array(augmented['bboxes'])
            labels = np.array(augmented['class_labels'])
        
        return {
            'image': image,
            'boxes': boxes,
            'labels': labels,
            'image_path': img_path
        }

def get_transforms(config_path='config/config.yaml', phase='train'):
    """
    Get data augmentation transforms
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    input_size = tuple(config['model']['input_size'])
    
    if phase == 'train':
        aug_config = config['augmentation']
        transform = A.Compose([
            A.Resize(height=input_size[0], width=input_size[1]),
            A.HorizontalFlip(p=aug_config['fliplr']),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=int(aug_config['hsv_h']*180),
                sat_shift_limit=int(aug_config['hsv_s']*255),
                val_shift_limit=int(aug_config['hsv_v']*255),
                p=0.5
            ),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1]),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
    else:
        transform = A.Compose([
            A.Resize(height=input_size[0], width=input_size[1]),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1]),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
    
    return transform

def create_data_loaders(config_path='config/config.yaml'):
    """
    Create data loaders for training and validation
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    # Create datasets
    train_dataset = SelfDrivingDataset(
        images_dir=config['data']['train_images'],
        labels_dir=config['data']['train_labels'],
        config_path=config_path,
        transform=get_transforms(config_path, 'train')
    )
    
    val_dataset = SelfDrivingDataset(
        images_dir=config['data']['val_images'],
        labels_dir=config['data']['val_labels'],
        config_path=config_path,
        transform=get_transforms(config_path, 'val')
    )
    
    # Create data loaders
    train_loader = None
    if len(train_dataset) > 0:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=config['training']['workers'],
            collate_fn=collate_fn
        )
    
    val_loader = None
    if len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['training']['workers'],
            collate_fn=collate_fn
        )
    
    return train_loader, val_loader

def collate_fn(batch):
    """
    Custom collate function for variable sized batches
    """
    images = []
    targets = []
    
    for item in batch:
        images.append(item['image'])
        
        # Create target dictionary for this image
        target = {
            'boxes': item['boxes'],
            'labels': item['labels'],
            'image_path': item['image_path']
        }
        targets.append(target)
    
    return images, targets