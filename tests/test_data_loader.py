import unittest
import sys
import os
import tempfile
import cv2
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import SelfDrivingDataset, get_transforms, create_data_loaders

class TestDataLoader(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        # Create temporary directory structure
        self.temp_dir = tempfile.mkdtemp()
        self.images_dir = Path(self.temp_dir) / 'images'
        self.labels_dir = Path(self.temp_dir) / 'labels'
        self.images_dir.mkdir()
        self.labels_dir.mkdir()
        
        # Create dummy images and labels
        self.create_dummy_data()
        
    def create_dummy_data(self):
        """Create dummy images and labels for testing"""
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img_path = self.images_dir / 'test_image.jpg'
        cv2.imwrite(str(img_path), dummy_image)
        
        # Create dummy label (YOLO format)
        label_path = self.labels_dir / 'test_image.txt'
        with open(label_path, 'w') as f:
            f.write("0 0.5 0.5 0.2 0.3\n")  # class_id x_center y_center width height
            f.write("1 0.3 0.4 0.1 0.2\n")
    
    def test_dataset_initialization(self):
        """Test dataset initialization"""
        dataset = SelfDrivingDataset(
            images_dir=str(self.images_dir),
            labels_dir=str(self.labels_dir),
            config_path='config/config.yaml'
        )
        
        self.assertEqual(len(dataset), 1)
        self.assertEqual(len(dataset.class_names), 8)
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval"""
        dataset = SelfDrivingDataset(
            images_dir=str(self.images_dir),
            labels_dir=str(self.labels_dir),
            config_path='config/config.yaml'
        )
        
        item = dataset[0]
        
        self.assertIn('image', item)
        self.assertIn('boxes', item)
        self.assertIn('labels', item)
        self.assertIn('image_path', item)
        
        self.assertEqual(len(item['boxes']), 2)
        self.assertEqual(len(item['labels']), 2)
    
    def test_transforms(self):
        """Test data transforms"""
        train_transform = get_transforms('config/config.yaml', 'train')
        val_transform = get_transforms('config/config.yaml', 'val')
        
        self.assertIsNotNone(train_transform)
        self.assertIsNotNone(val_transform)
    
    def test_collate_fn(self):
        """Test collate function"""
        from utils.data_loader import collate_fn
        
        # Create mock batch
        batch = [
            {
                'image': np.random.rand(3, 640, 640),
                'boxes': np.array([[10, 20, 100, 200]]),
                'labels': np.array([0]),
                'image_path': 'test1.jpg'
            },
            {
                'image': np.random.rand(3, 640, 640),
                'boxes': np.array([[30, 40, 150, 250], [50, 60, 180, 280]]),
                'labels': np.array([1, 2]),
                'image_path': 'test2.jpg'
            }
        ]
        
        images, targets = collate_fn(batch)
        
        self.assertEqual(len(images), 2)
        self.assertEqual(len(targets), 2)
        self.assertEqual(targets[0]['boxes'].shape[0], 1)
        self.assertEqual(targets[1]['boxes'].shape[0], 2)

if __name__ == '__main__':
    unittest.main()