import os
import sys
import yaml
import argparse
from pathlib import Path
import logging
import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.yolo_model import SelfDrivingObjectDetector
from utils.metrics import DetectionMetrics
from utils.data_loader import SelfDrivingDataset, get_transforms
from utils.visualization import DetectionVisualizer
from torch.utils.data import DataLoader

class ModelEvaluator:
    def __init__(self, config_path='config/config.yaml', model_path=None):
        """
        Evaluator for object detection model
        """
        self.config_path = config_path
        self.load_config()
        self.setup_logging()
        self.setup_detector(model_path)
        self.setup_metrics()
        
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
        self.model = self.detector.model
    
    def setup_metrics(self):
        """Setup metrics calculator"""
        with open(self.config['classes']['file'], 'r') as f:
            self.class_names = [line.strip() for line in f.readlines()]
        
        self.num_classes = len(self.class_names)
        self.metrics = DetectionMetrics(
            num_classes=self.num_classes,
            iou_threshold=self.config['model']['iou_threshold']
        )
        
        self.visualizer = DetectionVisualizer(self.class_names)
    
    def evaluate_on_dataset(self, data_loader, split_name='validation'):
        """
        Evaluate model on a dataset
        """
        if not data_loader:
            self.logger.error(f"No samples found for evaluation on {split_name} set.")
            return None
            
        self.logger.info(f"Evaluating on {split_name} set...")
        
        # Reset metrics
        self.metrics.reset()
        
        # Run evaluation
        results = self.model.val(
            data='config/dataset.yaml',
            split=split_name,
            batch=self.config['training']['batch_size'],
            imgsz=self.config['model']['input_size'][0],
            conf=self.config['model']['confidence_threshold'],
            iou=self.config['model']['iou_threshold'],
            device=self.config['training']['device'],
            plots=True,
            save_json=True,
            save_hybrid=True
        )
        
        # Save results
        self.save_evaluation_results(results, split_name)
        
        return results
    
    def evaluate_single_image(self, image_path):
        """
        Evaluate on a single image with detailed analysis
        """
        import cv2
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            self.logger.error(f"Could not read image: {image_path}")
            return None
        
        # Get detections
        detections, visualized = self.detector.detect_objects(image)
        
        # Get safety analysis
        safety_info = self.detector.get_safety_analysis(detections)
        
        # Create evaluation report
        report = {
            'image_path': image_path,
            'num_detections': len(detections),
            'safety_analysis': safety_info,
            'detections': detections
        }
        
        # Save visualization
        output_dir = Path(self.config['output']['eval_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot and save detection summary
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Original with detections
        self.visualizer.plot_detections(image, detections, ax=axes[0, 0])
        axes[0, 0].set_title('Detected Objects')
        
        # Confidence distribution
        if detections:
            confidences = [d['confidence'] for d in detections]
            axes[0, 1].hist(confidences, bins=20, color='skyblue', edgecolor='black')
            axes[0, 1].set_title('Confidence Distribution')
            axes[0, 1].set_xlabel('Confidence')
            axes[0, 1].set_ylabel('Frequency')
        
        # Class distribution
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        if class_counts:
            classes = list(class_counts.keys())
            counts = list(class_counts.values())
            colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
            axes[1, 0].bar(classes, counts, color=colors)
            axes[1, 0].set_title('Detections by Class')
            axes[1, 0].set_xlabel('Class')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Safety info
        safety_text = f"""Safety Analysis:
        Pedestrians: {safety_info['pedestrians_nearby']}
        Vehicles: {safety_info['vehicles_nearby']}
        Traffic Signs: {len(safety_info['traffic_signs'])}
        Hazards: {len(safety_info['potential_hazards'])}
        """
        axes[1, 1].text(0.1, 0.5, safety_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].set_title('Safety Analysis')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save figure
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = output_dir / f'evaluation_{timestamp}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save detection info
        info_path = output_dir / f'evaluation_{timestamp}.json'
        with open(info_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Evaluation results saved to {output_dir}")
        
        return report
    
    def save_evaluation_results(self, results, split_name):
        """
        Save evaluation results to file
        """
        output_dir = Path(self.config['output']['eval_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save metrics as JSON
        metrics_dict = {
            'mAP': float(results.box.map),
            'mAP50': float(results.box.map50),
            'mAP75': float(results.box.map75),
            'mAP95': float(results.box.map95),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'f1_score': 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr + 1e-16),
            'per_class_ap': {
                self.class_names[i]: float(ap) 
                for i, ap in enumerate(results.box.ap_class_index)
            } if hasattr(results.box, 'ap_class_index') else {}
        }
        
        # Save to file
        json_path = output_dir / f'metrics_{split_name}_{timestamp}.json'
        with open(json_path, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        
        self.logger.info(f"Evaluation metrics saved to {json_path}")
        
        # Print summary
        self.logger.info("=" * 50)
        self.logger.info(f"Evaluation Results - {split_name}")
        self.logger.info("=" * 50)
        self.logger.info(f"mAP: {metrics_dict['mAP']:.4f}")
        self.logger.info(f"mAP50: {metrics_dict['mAP50']:.4f}")
        self.logger.info(f"mAP75: {metrics_dict['mAP75']:.4f}")
        self.logger.info(f"Precision: {metrics_dict['precision']:.4f}")
        self.logger.info(f"Recall: {metrics_dict['recall']:.4f}")
        self.logger.info(f"F1 Score: {metrics_dict['f1_score']:.4f}")
        self.logger.info("=" * 50)

def main():
    parser = argparse.ArgumentParser(description='Evaluate object detection model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights')
    parser.add_argument('--split', type=str, default='val',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--image', type=str, default=None,
                       help='Single image to evaluate')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = ModelEvaluator(args.config, args.model)
    
    if args.image:
        # Evaluate single image
        evaluator.evaluate_single_image(args.image)
    else:
        # Evaluate on dataset split
        from utils.data_loader import create_data_loaders
        train_loader, val_loader = create_data_loaders(args.config)
        
        if args.split == 'train':
            evaluator.evaluate_on_dataset(train_loader, 'train')
        elif args.split == 'val':
            evaluator.evaluate_on_dataset(val_loader, 'validation')
        else:
            # For test, we need to create test loader
            test_dataset = SelfDrivingDataset(
                images_dir=evaluator.config['data']['test_images'],
                labels_dir=None,  # Test might not have labels
                config_path=args.config,
                transform=get_transforms(args.config, 'val')
            )
            
            if len(test_dataset) > 0:
                test_loader = DataLoader(
                    test_dataset,
                    batch_size=evaluator.config['training']['batch_size'],
                    shuffle=False,
                    num_workers=evaluator.config['training']['workers']
                )
                evaluator.evaluate_on_dataset(test_loader, 'test')
            else:
                evaluator.logger.error("No test images found in data/raw/images.")

if __name__ == '__main__':
    main()