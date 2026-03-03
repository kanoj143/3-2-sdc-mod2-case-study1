import torch
import cv2
import numpy as np
from ultralytics import YOLO
import yaml
import logging

class SelfDrivingObjectDetector:
    def __init__(self, config_path='config/config.yaml'):
        """
        Initialize the object detector for self-driving cars
        """
        self.load_config(config_path)
        self.setup_logging()
        self.model = None
        self.device = self.select_device()
        
    def load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def select_device(self):
        """Select computing device (CPU/GPU)"""
        if torch.cuda.is_available() and self.config['training']['device'] == 'cuda':
            device = torch.device('cuda')
            self.logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            self.logger.info("Using CPU")
        return device
    
    def load_model(self, model_path=None):
        """
        Load YOLO model (pre-trained or custom)
        """
        try:
            if model_path:
                self.model = YOLO(model_path)
                self.logger.info(f"Loaded custom model from {model_path}")
            else:
                # Load pre-trained YOLOv8 model
                model_name = self.config['model']['name']
                self.model = YOLO(f'{model_name}.pt')
                self.logger.info(f"Loaded pre-trained {model_name} model")
            
            # Move model to device
            self.model.to(self.device)
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def preprocess_image(self, image):
        """
        Preprocess image for model input
        """
        # Resize image
        input_size = tuple(self.config['model']['input_size'])
        resized = cv2.resize(image, input_size)
        
        # Normalize
        normalized = resized / 255.0
        
        return normalized
    
    def detect_objects(self, image, return_visualization=True):
        """
        Detect objects in an image
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Run inference
        results = self.model(
            image,
            conf=self.config['model']['confidence_threshold'],
            iou=self.config['model']['iou_threshold']
        )[0]
        
        # Process detections
        detections = self.process_detections(results)
        
        if return_visualization:
            visualized = self.visualize_detections(image, detections)
            return detections, visualized
        
        return detections
    
    def process_detections(self, results):
        """
        Process YOLO detection results
        """
        detections = []
        
        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, score, class_id in zip(boxes, scores, class_ids):
                detection = {
                    'bbox': box.tolist(),
                    'confidence': float(score),
                    'class_id': int(class_id),
                    'class_name': results.names[class_id]
                }
                detections.append(detection)
        
        return detections
    
    def visualize_detections(self, image, detections):
        """
        Draw bounding boxes and labels on image
        """
        vis_image = image.copy()
        
        # Define colors for different classes
        colors = {
            'person': (0, 255, 0),      # Green
            'car': (255, 0, 0),          # Blue
            'truck': (255, 165, 0),       # Orange
            'bus': (128, 0, 128),         # Purple
            'motorcycle': (255, 255, 0),  # Cyan
            'bicycle': (0, 255, 255),     # Yellow
            'traffic light': (0, 0, 255), # Red
            'stop sign': (255, 0, 255)    # Magenta
        }
        
        for det in detections:
            bbox = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            
            # Get color for class
            color = colors.get(class_name, (255, 255, 255))
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Create label
            label = f"{class_name} {confidence:.2f}"
            
            # Calculate text size
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            # Draw label background
            cv2.rectangle(
                vis_image,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 10, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                vis_image,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
        
        return vis_image
    
    def get_safety_analysis(self, detections):
        """
        Analyze detections for safety-critical information
        """
        safety_info = {
            'pedestrians_nearby': 0,
            'vehicles_nearby': 0,
            'traffic_signs': [],
            'potential_hazards': []
        }
        
        for det in detections:
            class_name = det['class_name']
            confidence = det['confidence']
            bbox = det['bbox']
            
            # Count pedestrians
            if class_name == 'person':
                safety_info['pedestrians_nearby'] += 1
                
                # Check if pedestrian is too close (based on bounding box size)
                box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                if box_area > 0.3 * 640 * 640:  # If pedestrian occupies >30% of image
                    safety_info['potential_hazards'].append(
                        f"Pedestrian very close! Confidence: {confidence:.2f}"
                    )
            
            # Count vehicles
            elif class_name in ['car', 'truck', 'bus', 'motorcycle', 'bicycle']:
                safety_info['vehicles_nearby'] += 1
            
            # Track traffic signs
            elif class_name in ['traffic light', 'stop sign']:
                safety_info['traffic_signs'].append({
                    'type': class_name,
                    'confidence': confidence,
                    'bbox': bbox
                })
        
        return safety_info