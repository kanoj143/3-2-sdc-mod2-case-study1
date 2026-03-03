import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import logging
from tqdm import tqdm
import yaml

class DataPreprocessor:
    def __init__(self, config_path='config/config.yaml'):
        """
        Data preprocessor for self-driving car dataset
        """
        self.load_config(config_path)
        self.setup_logging()
        
    def load_config(self, config_path):
        """Load configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def resize_with_padding(self, image, target_size):
        """
        Resize image with padding to maintain aspect ratio
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create padded image
        padded = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        
        # Calculate padding ratios for bounding box adjustment
        pad_ratio = (pad_w / target_w, pad_h / target_h)
        scale_ratio = (new_w / target_w, new_h / target_h)
        
        return padded, pad_ratio, scale_ratio
    
    def adjust_bbox_for_padding(self, bbox, pad_ratio, scale_ratio, original_shape, target_size):
        """
        Adjust bounding box coordinates after padding
        """
        x1, y1, x2, y2 = bbox
        
        # Normalize coordinates
        img_h, img_w = original_shape[:2]
        x1_norm = x1 / img_w
        y1_norm = y1 / img_h
        x2_norm = x2 / img_w
        y2_norm = y2 / img_h
        
        # Apply scaling
        x1_norm = x1_norm * scale_ratio[0]
        y1_norm = y1_norm * scale_ratio[1]
        x2_norm = x2_norm * scale_ratio[0]
        y2_norm = y2_norm * scale_ratio[1]
        
        # Apply padding
        x1_norm += pad_ratio[0]
        y1_norm += pad_ratio[1]
        x2_norm += pad_ratio[0]
        y2_norm += pad_ratio[1]
        
        # Convert back to pixel coordinates
        target_h, target_w = target_size
        x1_new = int(x1_norm * target_w)
        y1_new = int(y1_norm * target_h)
        x2_new = int(x2_norm * target_w)
        y2_new = int(y2_norm * target_h)
        
        return [x1_new, y1_new, x2_new, y2_new]
    
    def convert_to_yolo_format(self, bbox, image_shape):
        """
        Convert bounding box to YOLO format (x_center, y_center, width, height)
        """
        x1, y1, x2, y2 = bbox
        img_h, img_w = image_shape[:2]
        
        # Calculate center and dimensions
        x_center = (x1 + x2) / 2 / img_w
        y_center = (y1 + y2) / 2 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        
        return [x_center, y_center, width, height]
    
    def convert_from_yolo_format(self, yolo_bbox, image_shape):
        """
        Convert YOLO format to pixel coordinates
        """
        x_center, y_center, width, height = yolo_bbox
        img_h, img_w = image_shape[:2]
        
        x1 = int((x_center - width/2) * img_w)
        y1 = int((y_center - height/2) * img_h)
        x2 = int((x_center + width/2) * img_w)
        y2 = int((y_center + height/2) * img_h)
        
        return [x1, y1, x2, y2]
    
    def apply_augmentation(self, image, bboxes=None, labels=None):
        """
        Apply data augmentation
        """
        transform = A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.5),
            A.GaussNoise(p=0.3),
            A.Blur(blur_limit=3, p=0.2),
            A.RandomGamma(p=0.3),
            A.CLAHE(p=0.3),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']) if bboxes is not None else None)
        
        if bboxes is not None and labels is not None:
            augmented = transform(image=image, bboxes=bboxes, labels=labels)
            return augmented['image'], augmented['bboxes'], augmented['labels']
        else:
            augmented = transform(image=image)
            return augmented['image']
    
    def prepare_dataset(self, input_dir, output_dir, target_size=(640, 640)):
        """
        Prepare dataset for training
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        
        # Create output directories
        images_dir = output_dir / 'images'
        labels_dir = output_dir / 'labels'
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all images
        image_extensions = ['.jpg', '.jpeg', '.png']
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_dir.glob(f'*{ext}'))
        
        self.logger.info(f"Found {len(image_files)} images to process")
        
        # Process each image
        for img_path in tqdm(image_files, desc="Processing images"):
            try:
                # Read image
                image = cv2.imread(str(img_path))
                if image is None:
                    self.logger.warning(f"Could not read image: {img_path}")
                    continue
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Read corresponding label file if exists
                label_path = img_path.with_suffix('.txt')
                bboxes = []
                labels = []
                
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        for line in f:
                            data = line.strip().split()
                            if len(data) >= 5:
                                class_id = int(data[0])
                                yolo_bbox = [float(x) for x in data[1:5]]
                                bbox = self.convert_from_yolo_format(yolo_bbox, image.shape)
                                bboxes.append(bbox)
                                labels.append(class_id)
                
                # Apply preprocessing
                processed_image, pad_ratio, scale_ratio = self.resize_with_padding(image, target_size)
                
                # Adjust bounding boxes
                adjusted_bboxes = []
                for bbox in bboxes:
                    adjusted_bbox = self.adjust_bbox_for_padding(
                        bbox, pad_ratio, scale_ratio, image.shape, target_size
                    )
                    adjusted_bboxes.append(adjusted_bbox)
                
                # Convert to YOLO format for saving
                yolo_annotations = []
                for bbox, label in zip(adjusted_bboxes, labels):
                    yolo_bbox = self.convert_to_yolo_format(bbox, processed_image.shape)
                    yolo_line = f"{label} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
                    yolo_annotations.append(yolo_line)
                
                # Save processed image
                output_img_path = images_dir / img_path.name
                cv2.imwrite(str(output_img_path), cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR))
                
                # Save annotations
                if yolo_annotations:
                    output_label_path = labels_dir / f"{img_path.stem}.txt"
                    with open(output_label_path, 'w') as f:
                        f.write('\n'.join(yolo_annotations))
                
            except Exception as e:
                self.logger.error(f"Error processing {img_path}: {str(e)}")
        
        self.logger.info(f"Dataset preparation complete. Output saved to {output_dir}")
    
    def split_dataset(self, data_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
        """
        Split dataset into train/val/test
        """
        import random
        from shutil import copy2
        
        data_dir = Path(data_dir)
        images_dir = data_dir / 'images'
        labels_dir = data_dir / 'labels'
        
        # Get all images
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        
        # Shuffle
        random.shuffle(image_files)
        
        # Calculate splits
        n_images = len(image_files)
        n_train = int(n_images * train_ratio)
        n_val = int(n_images * val_ratio)
        
        train_files = image_files[:n_train]
        val_files = image_files[n_train:n_train + n_val]
        test_files = image_files[n_train + n_val:]
        
        # Create split directories
        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files
        }
        
        for split_name, files in splits.items():
            split_images_dir = data_dir / split_name / 'images'
            split_labels_dir = data_dir / split_name / 'labels'
            split_images_dir.mkdir(parents=True, exist_ok=True)
            split_labels_dir.mkdir(parents=True, exist_ok=True)
            
            for img_path in tqdm(files, desc=f"Copying {split_name} files"):
                # Copy image
                dest_img = split_images_dir / img_path.name
                copy2(img_path, dest_img)
                
                # Copy corresponding label if exists
                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    dest_label = split_labels_dir / f"{img_path.stem}.txt"
                    copy2(label_path, dest_label)
        
        self.logger.info(f"Dataset split complete:")
        self.logger.info(f"  Train: {len(train_files)} images")
        self.logger.info(f"  Validation: {len(val_files)} images")
        self.logger.info(f"  Test: {len(test_files)} images")