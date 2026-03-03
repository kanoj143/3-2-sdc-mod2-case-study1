#!/usr/bin/env python3
"""
Self-Driving Car Object Detection System
Main entry point for the application
"""

import argparse
import sys
import os

# Add the project root to sys.path[0] to avoid conflicts with system 'utils' package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description='Self-Driving Car Object Detection System')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'detect', 'realtime', 'evaluate'],
                       help='Operation mode')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights')
    parser.add_argument('--source', type=str, default=None,
                       help='Source for detection (image/video path or directory)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        from scripts.train import main as train_main
        sys.argv = [sys.argv[0], '--config', args.config]
        if args.model:
            sys.argv.extend(['--model', args.model])
        train_main()
    
    elif args.mode == 'detect':
        if not args.source:
            print("Error: --source is required for detection mode")
            sys.exit(1)
        from scripts.detect import main as detect_main
        sys.argv = [sys.argv[0], '--config', args.config, '--source', args.source]
        if args.model:
            sys.argv.extend(['--model', args.model])
        detect_main()
    
    elif args.mode == 'realtime':
        from scripts.real_time_detection import main as realtime_main
        sys.argv = [sys.argv[0], '--config', args.config]
        if args.model:
            sys.argv.extend(['--model', args.model])
        if args.source:
            sys.argv.extend(['--source', args.source])
        realtime_main()
    
    elif args.mode == 'evaluate':
        from scripts.evaluate import main as evaluate_main
        sys.argv = [sys.argv[0], '--config', args.config]
        if args.model:
            sys.argv.extend(['--model', args.model])
        evaluate_main()

if __name__ == '__main__':
    main()