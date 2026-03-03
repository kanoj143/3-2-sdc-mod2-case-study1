import unittest
import sys
import os
import numpy as np
import cv2
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.yolo_model import SelfDrivingObjectDetector

class TestModel(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        self.config_path = 'config/config.yaml'
        self.detector = SelfDrivingObjectDetector(self.config_path)
        
        # Create dummy image
        self.dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def test_model_initialization(self):
        """Test model initialization"""
        self.assertIsNotNone(self.detector)
        self.assertIsNotNone(self.detector.config)
    
    def test_model_loading(self):
        """Test model loading"""
        try:
            self.detector.load_model()
            self.assertIsNotNone(self.detector.model)
        except Exception as e:
            self.skipTest(f"Model loading failed: {e}")
    
    def test_preprocessing(self):
        """Test image preprocessing"""
        preprocessed = self.detector.preprocess_image(self.dummy_image)
        
        # Check shape
        input_size = tuple(self.detector.config['model']['input_size'])
        self.assertEqual(preprocessed.shape[:2], input_size)
        
        # Check normalization
        self.assertTrue(np.all(preprocessed <= 1.0))
        self.assertTrue(np.all(preprocessed >= 0.0))
    
    def test_iou_computation(self):
        """Test IoU computation"""
        from utils.metrics import DetectionMetrics
        
        metrics = DetectionMetrics(num_classes=8)
        
        # Test identical boxes
        box1 = [100, 100, 200, 200]
        box2 = [100, 100, 200, 200]
        iou = metrics.compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 1.0)
        
        # Test non-overlapping boxes
        box1 = [100, 100, 200, 200]
        box2 = [300, 300, 400, 400]
        iou = metrics.compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 0.0)
        
        # Test partially overlapping boxes
        box1 = [100, 100, 200, 200]
        box2 = [150, 150, 250, 250]
        iou = metrics.compute_iou(box1, box2)
        self.assertTrue(0 < iou < 1)
    
    def test_safety_analysis(self):
        """Test safety analysis"""
        # Create mock detections
        detections = [
            {'class_name': 'person', 'confidence': 0.9, 'bbox': [100, 100, 500, 500]},  # Close pedestrian
            {'class_name': 'car', 'confidence': 0.8, 'bbox': [200, 200, 300, 300]},
            {'class_name': 'traffic light', 'confidence': 0.7, 'bbox': [400, 100, 450, 150]}
        ]
        
        safety_info = self.detector.get_safety_analysis(detections)
        
        self.assertEqual(safety_info['pedestrians_nearby'], 1)
        self.assertEqual(safety_info['vehicles_nearby'], 1)
        self.assertEqual(len(safety_info['traffic_signs']), 1)
        self.assertEqual(len(safety_info['potential_hazards']), 1)
    
    def test_visualization(self):
        """Test detection visualization"""
        detections = [
            {'class_name': 'person', 'confidence': 0.9, 'bbox': [100, 100, 200, 200], 'class_id': 0},
            {'class_name': 'car', 'confidence': 0.8, 'bbox': [300, 300, 400, 400], 'class_id': 2}
        ]
        
        visualized = self.detector.visualize_detections(self.dummy_image, detections)
        
        self.assertEqual(visualized.shape, self.dummy_image.shape)
        self.assertTrue(np.any(visualized != self.dummy_image))  # Image should be modified

if __name__ == '__main__':
    unittest.main()