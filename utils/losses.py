import torch
import torch.nn as nn
import torch.nn.functional as F

class DetectionLoss(nn.Module):
    def __init__(self, lambda_coord=5.0, lambda_noobj=0.5):
        """
        Custom Detection Loss (similar to YOLO v1/v2 style loss)
        """
        super(DetectionLoss, self).__init__()
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        
    def forward(self, predictions, targets):
        """
        predictions: [batch, grid, grid, C + 5]
        targets: [batch, grid, grid, C + 5]
        """
        # Mask for cells that contain an object
        obj_mask = targets[..., 4] == 1
        noobj_mask = targets[..., 4] == 0
        
        # 1. Coordinate Loss (Localization)
        coord_loss = F.mse_loss(
            predictions[obj_mask][..., :4],
            targets[obj_mask][..., :4],
            reduction='sum'
        )
        
        # 2. Objectness Loss (Confidence)
        obj_loss = F.mse_loss(
            predictions[obj_mask][..., 4],
            targets[obj_mask][..., 4],
            reduction='sum'
        )
        
        # 3. No-Objectness Loss (Penalty for identifying background as object)
        noobj_loss = F.mse_loss(
            predictions[noobj_mask][..., 4],
            targets[noobj_mask][..., 4],
            reduction='sum'
        )
        
        # 4. Classification Loss
        class_loss = F.cross_entropy(
            predictions[obj_mask][..., 5:],
            targets[obj_mask][..., 5:].argmax(dim=-1),
            reduction='sum'
        )
        
        total_loss = (self.lambda_coord * coord_loss + 
                      obj_loss + 
                      self.lambda_noobj * noobj_loss + 
                      class_loss)
        
        return total_loss / predictions.size(0)
