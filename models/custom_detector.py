import torch
import torch.nn as nn
import torchvision.models as models

class CustomObjectDetector(nn.Module):
    def __init__(self, num_classes=8, input_size=(640, 640)):
        """
        Custom CNN-based object detection model
        """
        super(CustomObjectDetector, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        
        # 1. Feature Extractor (Backbone)
        # Using a lightweight backbone like ResNet18
        resnet = models.resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2]) # Remove fully connected and pooling
        
        # 2. Neck (Simple SPP or Convolutional layers to process features)
        self.neck = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # 3. Detection Head
        # Grid size will be input_size / 32 (standard for ResNet backbone)
        grid_h, grid_w = input_size[0] // 32, input_size[1] // 32
        
        # Output channels: (num_classes + 5) * num_anchors
        # For simplicity, let's use 1 anchor per grid cell
        # 5 = [x_center, y_center, width, height, confidence]
        self.head = nn.Conv2d(128, (num_classes + 5), kernel_size=1)
        
    def forward(self, x):
        """
        Forward pass for the model
        Returns: [batch, grid_h, grid_w, num_classes + 5]
        """
        # Backbone
        features = self.backbone(x) # [batch, 512, 20, 20] for 640x640 input
        
        # Neck
        processed_features = self.neck(features) # [batch, 128, 20, 20]
        
        # Head
        output = self.head(processed_features) # [batch, num_classes + 5, 20, 20]
        
        # Permute to [batch, 20, 20, num_classes + 5]
        output = output.permute(0, 2, 3, 1)
        
        return output

def build_model(config):
    """
    Build the model from configuration
    """
    num_classes = len(config['classes']['names'])
    input_size = tuple(config['model']['input_size'])
    
    model = CustomObjectDetector(num_classes=num_classes, input_size=input_size)
    return model
