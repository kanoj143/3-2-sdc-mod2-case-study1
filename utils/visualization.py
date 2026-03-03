import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import logging

class DetectionVisualizer:
    def __init__(self, class_names):
        """
        Visualizer for object detection results
        """
        self.class_names = class_names
        self.colors = plt.cm.hsv(np.linspace(0, 1, len(class_names)))
        self.logger = logging.getLogger(__name__)
    
    def plot_detections(self, image, detections, ax=None, title=None):
        """
        Plot detections on image
        """
        if ax is None:
            fig, ax = plt.subplots(1, figsize=(12, 8))
        
        # Display image
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Plot each detection
        for det in detections:
            bbox = det['bbox']
            class_id = det['class_id']
            confidence = det['confidence']
            class_name = det['class_name']
            
            # Get color for this class
            color = self.colors[class_id % len(self.colors)]
            
            # Draw bounding box
            rect = Rectangle(
                (bbox[0], bbox[1]),
                bbox[2] - bbox[0],
                bbox[3] - bbox[1],
                linewidth=2,
                edgecolor=color,
                facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label
            label = f"{class_name} {confidence:.2f}"
            ax.text(
                bbox[0],
                bbox[1] - 5,
                label,
                bbox=dict(facecolor=color, alpha=0.7),
                fontsize=8,
                color='white'
            )
        
        if title:
            ax.set_title(title)
        
        ax.axis('off')
        return ax
    
    def plot_comparison(self, original, detections, output_path=None):
        """
        Plot original vs detected image
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Original image
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Detected image
        self.plot_detections(original, detections, ax=axes[1], title='Detected Objects')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved comparison plot to {output_path}")
        
        plt.show()
    
    def plot_detection_summary(self, detections, output_path=None):
        """
        Plot summary statistics of detections
        """
        # Count detections per class
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Create bar plot
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        
        # Class distribution
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        colors = [self.colors[self.class_names.index(c) % len(self.colors)] for c in classes]
        
        bars = ax[0].bar(classes, counts, color=colors)
        ax[0].set_title('Detected Objects by Class')
        ax[0].set_xlabel('Class')
        ax[0].set_ylabel('Count')
        ax[0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                      str(count), ha='center', va='bottom')
        
        # Confidence distribution
        confidences = [det['confidence'] for det in detections]
        ax[1].hist(confidences, bins=20, color='skyblue', edgecolor='black')
        ax[1].set_title('Detection Confidence Distribution')
        ax[1].set_xlabel('Confidence')
        ax[1].set_ylabel('Frequency')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved summary plot to {output_path}")
        
        plt.show()
    
    def create_video_with_detections(self, video_path, detector, output_path=None):
        """
        Process video and add detections
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        if output_path is None:
            output_path = video_path.replace('.mp4', '_detected.mp4')
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            detections, visualized = detector.detect_objects(frame)
            
            # Write frame
            out.write(visualized)
            
            frame_count += 1
            if frame_count % 30 == 0:
                self.logger.info(f"Processed {frame_count} frames")
        
        cap.release()
        out.release()
        self.logger.info(f"Video saved to {output_path}")