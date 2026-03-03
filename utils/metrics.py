import numpy as np
from collections import defaultdict
import torch
import logging

class DetectionMetrics:
    def __init__(self, num_classes, iou_threshold=0.5):
        """
        Metrics calculator for object detection
        """
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.reset()
        self.logger = logging.getLogger(__name__)
    
    def reset(self):
        """Reset all metrics"""
        self.true_positives = defaultdict(list)
        self.false_positives = defaultdict(list)
        self.false_negatives = defaultdict(list)
        self.scores = defaultdict(list)
        self.total_ground_truths = defaultdict(int)
    
    def compute_iou(self, box1, box2):
        """
        Compute IoU between two bounding boxes
        """
        # Get coordinates
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def update(self, predictions, ground_truths):
        """
        Update metrics with batch predictions
        """
        for pred, gt in zip(predictions, ground_truths):
            self.update_single_image(pred, gt)
    
    def update_single_image(self, predictions, ground_truths):
        """
        Update metrics for a single image
        """
        # Organize ground truths by class
        gt_by_class = defaultdict(list)
        for gt in ground_truths:
            class_id = gt['class_id']
            gt_by_class[class_id].append(gt)
            self.total_ground_truths[class_id] += 1
        
        # Match predictions to ground truths
        matched_gts = set()  # Stores (class_id, gt_idx)
        
        # Sort predictions by confidence
        predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        for pred in predictions:
            pred_class = pred['class_id']
            pred_box = pred['bbox']
            pred_score = pred['confidence']
            
            best_iou = 0
            best_gt_idx = -1
            
            # Find best matching ground truth
            for idx, gt in enumerate(gt_by_class[pred_class]):
                if (pred_class, idx) in matched_gts:
                    continue
                
                iou = self.compute_iou(pred_box, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx
            
            # Check if match is valid
            if best_iou >= self.iou_threshold:
                self.true_positives[pred_class].append(1)
                self.false_positives[pred_class].append(0)
                matched_gts.add((pred_class, best_gt_idx))
            else:
                self.true_positives[pred_class].append(0)
                self.false_positives[pred_class].append(1)
            
            self.scores[pred_class].append(pred_score)
        
        # Add false negatives for unmatched ground truths
        for class_id, gt_list in gt_by_class.items():
            for idx in range(len(gt_list)):
                if (class_id, idx) not in matched_gts:
                    self.false_negatives[class_id].append(1)
    
    def compute_precision_recall(self):
        """
        Compute precision and recall for each class
        """
        metrics = {}
        
        for class_id in range(self.num_classes):
            tp = np.array(self.true_positives[class_id])
            fp = np.array(self.false_positives[class_id])
            scores = np.array(self.scores[class_id])
            total_gt = self.total_ground_truths[class_id]
            
            if len(tp) > 0:
                # Sort by score descending
                sorted_indices = np.argsort(-scores)
                tp = tp[sorted_indices]
                fp = fp[sorted_indices]
                
                # Compute cumulative precision and recall
                tp_cumsum = np.cumsum(tp)
                fp_cumsum = np.cumsum(fp)
                
                precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)
                recall = tp_cumsum / (total_gt + 1e-16)
                
                metrics[class_id] = {
                    'precision': precision,
                    'recall': recall,
                    'ap': self.compute_average_precision(precision, recall)
                }
            else:
                metrics[class_id] = {
                    'precision': np.array([0]),
                    'recall': np.array([0]),
                    'ap': 0.0
                }
        
        return metrics
    
    def compute_average_precision(self, precision, recall):
        """
        Compute Average Precision (AP) using 11-point interpolation
        """
        # 11-point interpolation
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11
        
        return ap
    
    def compute_map(self):
        """
        Compute mean Average Precision (mAP)
        """
        metrics = self.compute_precision_recall()
        
        aps = []
        for class_id in range(self.num_classes):
            ap = metrics[class_id]['ap']
            aps.append(ap)
            self.logger.info(f"Class {class_id} AP: {ap:.4f}")
        
        map_score = np.mean(aps)
        self.logger.info(f"mAP: {map_score:.4f}")
        
        return map_score, aps
    
    def get_summary(self):
        """
        Get summary of all metrics
        """
        metrics = self.compute_precision_recall()
        map_score, aps = self.compute_map()
        
        summary = {
            'mAP': map_score,
            'per_class_ap': aps,
            'total_detections': sum(len(v) for v in self.true_positives.values()),
            'total_ground_truths': sum(self.total_ground_truths.values())
        }
        
        return summary