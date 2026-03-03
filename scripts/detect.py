import os
import sys
import cv2
import argparse
import yaml
from pathlib import Path
import logging
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.yolo_model import SelfDrivingObjectDetector
from utils.visualization import DetectionVisualizer

class ObjectDetector:
    def __init__(self, config_path='config/config.yaml', model_path=None):
        """
        Object detector for inference
        """
        self.config_path = config_path
        self.load_config()
        self.setup_logging()
        self.setup_detector(model_path)
        self.setup_visualizer()
        
    def load_config(self):
        """Load configuration"""
        with open(self.config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def setup_detector(self, model_path):
        """Setup the detector"""
        self.detector = SelfDrivingObjectDetector(self.config_path)
        self.detector.load_model(model_path)
    
    def setup_visualizer(self):
        """Setup visualizer"""
        with open(self.config['classes']['file'], 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
        self.visualizer = DetectionVisualizer(class_names)
    
    def detect_image(self, image_path, save_output=True):
        """
        Detect objects in a single image
        """
        self.logger.info(f"Processing image: {image_path}")
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            self.logger.error(f"Could not read image: {image_path}")
            return None
        
        # Detect objects
        detections, visualized = self.detector.detect_objects(image)
        
        # Get safety analysis
        safety_info = self.detector.get_safety_analysis(detections)
        
        self.logger.info(f"Detected {len(detections)} objects")
        self.logger.info(f"Safety analysis: {safety_info}")
        
        if save_output:
            # Save visualized image
            output_dir = Path(self.config['output']['predictions_dir'])
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = output_dir / f'detection_{timestamp}.jpg'
            
            cv2.imwrite(str(output_path), visualized)
            self.logger.info(f"Saved output to {output_path}")
            
            # Save detection info
            info_path = output_dir / f'detection_{timestamp}.txt'
            with open(info_path, 'w') as f:
                f.write(f"Image: {image_path}\n")
                f.write(f"Number of detections: {len(detections)}\n")
                f.write(f"Safety analysis: {safety_info}\n")
                f.write("\nDetections:\n")
                for det in detections:
                    f.write(f"  {det['class_name']}: confidence={det['confidence']:.3f}, bbox={det['bbox']}\n")
        
        return detections, visualized, safety_info
    
    def detect_batch(self, image_dir, save_output=True):
        """
        Detect objects in all images in a directory
        """
        image_dir = Path(image_dir)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        results = []
        
        for ext in image_extensions:
            for image_path in image_dir.glob(f'*{ext}'):
                try:
                    detections, visualized, safety = self.detect_image(str(image_path), save_output)
                    results.append({
                        'image': str(image_path),
                        'detections': detections,
                        'safety': safety
                    })
                except Exception as e:
                    self.logger.error(f"Error processing {image_path}: {str(e)}")
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Run object detection')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights')
    parser.add_argument('--source', type=str, required=True,
                       help='Source image path or directory')
    parser.add_argument('--save', action='store_true', default=True,
                       help='Save output')
    
    args = parser.parse_args()
    
    # Create detector
    detector = ObjectDetector(args.config, args.model)
    
    # Run detection
    source = Path(args.source)
    if source.is_file():
        detector.detect_image(str(source), args.save)
    elif source.is_dir():
        detector.detect_batch(str(source), args.save)
    else:
        print(f"Invalid source: {args.source}")

if __name__ == '__main__':
    main()