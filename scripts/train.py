import os
import sys
import yaml
import torch
import torch.optim as optim
import argparse
from pathlib import Path
import logging
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.custom_detector import build_model
from utils.data_loader import create_data_loaders
from utils.metrics import DetectionMetrics
from utils.losses import DetectionLoss
from utils.preprocessing import DataPreprocessor

class Trainer:
    def __init__(self, config_path='config/config.yaml'):
        """
        Trainer class for custom object detection model
        """
        self.config_path = config_path
        self.load_config()
        self.setup_logging()
        self.device = torch.device('cuda' if torch.cuda.is_available() and self.config['training']['device'] == 'cuda' else 'cpu')
        
        # Prepare data first
        self.prepare_data()
        
        self.setup_model()
        self.setup_data_loaders()
        
    def load_config(self):
        """Load configuration"""
        with open(self.config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def setup_logging(self):
        """Setup logging"""
        log_dir = Path(self.config['output']['logs_dir'])
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'training_{timestamp}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def prepare_data(self):
        """Prepare and preprocess dataset if needed"""
        processed_dir = Path("data/processed")
        if not processed_dir.exists():
            self.logger.info("Processed data not found. Starting preprocessing...")
            preprocessor = DataPreprocessor(self.config_path)
            preprocessor.prepare_dataset("data/raw/images", "data/processed")
            preprocessor.split_dataset("data/processed")
        else:
            self.logger.info("Processed data found.")

    def setup_model(self):
        """Setup the model, loss, and optimizer"""
        self.model = build_model(self.config).to(self.device)
        self.criterion = DetectionLoss()
        
        # Select optimizer
        if self.config['training']['optimizer'] == 'Adam':
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay']
            )
        else:
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config['training']['learning_rate'],
                momentum=self.config['training']['momentum'],
                weight_decay=self.config['training']['weight_decay']
            )
            
        self.logger.info(f"Model initialized on {self.device}")
    
    def setup_data_loaders(self):
        """Setup data loaders"""
        self.train_loader, self.val_loader = create_data_loaders(self.config_path)
        
        if self.train_loader:
            self.logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        else:
            self.logger.warning("No training samples found.")
            
        if self.val_loader:
            self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
    
    def preprocess_batch_targets(self, targets):
        """
        Convert targets to grid format for loss computation
        Note: This is a simplified version for demonstration
        """
        grid_size = self.config['model']['input_size'][0] // 32
        num_classes = len(self.config['classes']['names'])
        batch_size = len(targets)
        
        processed_targets = torch.zeros((batch_size, grid_size, grid_size, num_classes + 5)).to(self.device)
        
        for b in range(batch_size):
            boxes = targets[b]['boxes']
            labels = targets[b]['labels']
            
            for i in range(len(boxes)):
                box = boxes[i]
                label = labels[i]
                
                # Normalize and find grid cell
                x_center = (box[0] + box[2]) / 2 / self.config['model']['input_size'][1]
                y_center = (box[1] + box[3]) / 2 / self.config['model']['input_size'][0]
                
                gx = int(x_center * grid_size)
                gy = int(y_center * grid_size)
                
                if 0 <= gx < grid_size and 0 <= gy < grid_size:
                    processed_targets[b, gy, gx, 0:4] = torch.tensor(box) / self.config['model']['input_size'][0]
                    processed_targets[b, gy, gx, 4] = 1.0 # confidence
                    processed_targets[b, gy, gx, 5 + label] = 1.0 # class
                    
        return processed_targets

    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for images, targets in pbar:
            # Move images to device
            images = torch.stack(images).to(self.device)
            processed_targets = self.preprocess_batch_targets(targets)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Compute loss
            loss = self.criterion(outputs, processed_targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        return running_loss / len(self.train_loader)

    def train(self):
        """Main training loop"""
        epochs = self.config['training']['epochs']
        best_val_loss = float('inf')
        
        self.logger.info(f"Starting training for {epochs} epochs...")
        
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.logger.info(f"Epoch {epoch} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model("best_model.pt")
                
            if epoch % 10 == 0:
                self.save_model(f"model_epoch_{epoch}.pt")
        
        self.logger.info("Training completed!")
        self.save_model("final_model.pt")

    def validate(self):
        """Evaluate the model and compute mAP"""
        if not self.val_loader:
            return 0.0
            
        self.model.eval()
        total_loss = 0.0
        
        # Initialize metrics
        num_classes = len(self.config['classes']['names'])
        metrics = DetectionMetrics(num_classes=num_classes)
        
        self.logger.info("Running validation metrics...")
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                img_tensors = torch.stack(images).to(self.device)
                processed_targets = self.preprocess_batch_targets(targets)
                
                outputs = self.model(img_tensors)
                loss = self.criterion(outputs, processed_targets)
                total_loss += loss.item()
                
                # Convert outputs to predictions for metrics
                preds = self.postprocess_outputs(outputs)
                
                # Format ground truths for metrics
                formatted_gts = []
                for target in targets:
                    img_gts = []
                    for box, label in zip(target['boxes'], target['labels']):
                        img_gts.append({
                            'bbox': box.tolist() if torch.is_tensor(box) else box,
                            'class_id': int(label)
                        })
                    formatted_gts.append(img_gts)
                
                metrics.update(preds, formatted_gts)
                
        # Compute mAP
        map_score, _ = metrics.compute_map()
        self.logger.info(f"Validation mAP: {map_score:.4f}")
        
        return total_loss / len(self.val_loader)

    def postprocess_outputs(self, outputs, conf_threshold=0.5):
        """
        Convert raw model outputs to detection list
        outputs: [batch, grid, grid, C + 5]
        """
        batch_size = outputs.size(0)
        grid_size = outputs.size(1)
        input_h, input_w = self.config['model']['input_size']
        
        batch_detections = []
        
        for b in range(batch_size):
            detections = []
            for y in range(grid_size):
                for x in range(grid_size):
                    conf = outputs[b, y, x, 4].item()
                    if conf > conf_threshold:
                        # Extract box
                        box = outputs[b, y, x, 0:4].tolist()
                        # Denormalize
                        box[0] *= input_w
                        box[1] *= input_h
                        box[2] *= input_w
                        box[3] *= input_h
                        
                        # Extract class
                        class_id = torch.argmax(outputs[b, y, x, 5:]).item()
                        
                        detections.append({
                            'bbox': box,
                            'confidence': conf,
                            'class_id': class_id
                        })
            batch_detections.append(detections)
            
        return batch_detections

    def save_model(self, filename):
        """Save model checkpoint"""
        save_dir = Path(self.config['output']['model_dir'])
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / filename
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, save_path)
        
        self.logger.info(f"Model saved to {save_path}")

def main():
    parser = argparse.ArgumentParser(description='Train Object Detection Model')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to config file')
    parser.add_argument('--model', type=str, default=None, help='Path to pre-trained model weights')
    args = parser.parse_args()
    
    trainer = Trainer(args.config)
    
    if args.model:
        checkpoint = torch.load(args.model, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.logger.info(f"Loaded weights from {args.model}")
        
    trainer.train()

if __name__ == '__main__':
    main()
