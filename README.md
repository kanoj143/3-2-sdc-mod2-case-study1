# Self-Driving Car Object Detection - Training Model

This module provides a custom training pipeline for the Self-Driving Car Object Detection System.

## Features developed:
- **Custom Model Architecture**: A CNN-based object detection model with a ResNet-18 backbone and a custom detection head.
- **Manual Training Loop**: Full PyTorch implementation of the training and validation lifecycle.
- **Custom Loss Function**: Combines localization (MSE), objectness (Confidence MSE), and classification (Cross-Entropy) losses.
- **Automated Preprocessing**: Handles image resizing, padding, and dataset splitting (Train/Val/Test).
- **Integrated Metrics**: Tracks mAP (mean Average Precision) during validation using a custom metrics utility.

## Project Structure for Training:
- `models/custom_detector.py`: Defines the model architecture.
- `utils/losses.py`: Defines the detection loss function.
- `scripts/train.py`: The main training script with the custom loop.
- `utils/data_loader.py`: Handles loading and augmenting the dataset.
- `utils/metrics.py`: Computes mAP, precision, and recall.

## How to use:

1. **Prepare Data**:
   Place your raw images and YOLO-format label files (.txt) in `data/raw/images`.

2. **Run Training**:
   ```bash
   python main.py --mode train --config config/config.yaml
   ```
   Or run the script directly:
   ```bash
   python scripts/train.py --config config/config.yaml
   ```

3. **Resume Training**:
   ```bash
   python scripts/train.py --config config/config.yaml --model outputs/trained_models/best_model.pt
   ```

## Configuration:
Update `config/config.yaml` to adjust hyperparameters such as:
- `learning_rate`
- `batch_size`
- `epochs`
- `input_size`
- `optimizer` (Adam/SGD)
