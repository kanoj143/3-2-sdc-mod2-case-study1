import cv2
import sys
import argparse
import yaml
from pathlib import Path
import logging
from datetime import datetime
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.yolo_model import SelfDrivingObjectDetector

class RealTimeDetector:
    def __init__(self, config_path='config/config.yaml', model_path=None):
        """
        Real-time object detector for video streams
        """
        self.config_path = config_path
        self.load_config(config_path)
        self.setup_logging()
        self.setup_detector(model_path)
        self.setup_display()
        
    def load_config(self, config_path):
        """Load configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def setup_detector(self, model_path):
        """Setup the detector"""
        self.detector = SelfDrivingObjectDetector(self.config_path)
        self.detector.load_model(model_path)
    
    def setup_display(self):
        """Setup display parameters"""
        self.window_name = 'Self-Driving Car Object Detection'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
    
    def draw_safety_info(self, frame, safety_info):
        """
        Draw safety information on frame
        """
        # Create overlay for safety info
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw safety text
        y_offset = 40
        cv2.putText(frame, "SAFETY ANALYSIS", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Pedestrians: {safety_info['pedestrians_nearby']}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        y_offset += 25
        cv2.putText(frame, f"Vehicles: {safety_info['vehicles_nearby']}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        y_offset += 25
        traffic_signs = len(safety_info['traffic_signs'])
        cv2.putText(frame, f"Traffic Signs: {traffic_signs}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Draw hazards if any
        if safety_info['potential_hazards']:
            y_offset += 30
            cv2.putText(frame, "⚠ HAZARD DETECTED ⚠", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 3)
        
        return frame
    
    def process_frame(self, frame):
        """
        Process a single frame
        """
        # Detect objects
        detections, visualized = self.detector.detect_objects(frame)
        
        # Get safety analysis
        safety_info = self.detector.get_safety_analysis(detections)
        
        # Draw safety info
        visualized = self.draw_safety_info(visualized, safety_info)
        
        # Add FPS counter
        if hasattr(self, 'fps'):
            cv2.putText(visualized, f"FPS: {self.fps:.1f}", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return visualized, detections, safety_info
    
    def process_video_file(self, video_path):
        """
        Process video file
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            self.logger.error(f"Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        output_path = video_path.replace('.mp4', '_detected.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            visualized, detections, safety = self.process_frame(frame)
            
            # Write frame
            out.write(visualized)
            
            frame_count += 1
            if frame_count % 30 == 0:
                self.logger.info(f"Processed {frame_count} frames")
        
        cap.release()
        out.release()
        self.logger.info(f"Video saved to {output_path}")
    
    def process_webcam(self, camera_id=0):
        """
        Process webcam feed
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            self.logger.error(f"Could not open camera {camera_id}")
            return
        
        self.logger.info("Starting real-time detection. Press 'q' to quit, 's' to save frame")
        
        # For FPS calculation
        import time
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate FPS
            curr_time = time.time()
            self.fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Process frame
            visualized, detections, safety = self.process_frame(frame)
            
            # Display frame
            cv2.imshow(self.window_name, visualized)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_path = f'outputs/predictions/frame_{timestamp}.jpg'
                cv2.imwrite(save_path, visualized)
                self.logger.info(f"Saved frame to {save_path}")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Real-time object detection')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights')
    parser.add_argument('--source', type=str, default='webcam',
                       help='Source: webcam, video file path, or image directory')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera ID for webcam')
    
    args = parser.parse_args()
    
    # Create detector
    detector = RealTimeDetector(args.config, args.model)
    
    # Run detection based on source
    if args.source == 'webcam':
        detector.process_webcam(args.camera)
    else:
        source_path = Path(args.source)
        if source_path.is_file():
            detector.process_video_file(str(source_path))
        elif source_path.is_dir():
            # Process all videos in directory
            for video_file in source_path.glob('*.mp4'):
                detector.process_video_file(str(video_file))

if __name__ == '__main__':
    main()