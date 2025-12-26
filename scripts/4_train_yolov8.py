"""
Train YOLOv8 segmentation model for flood detection.
This uses YOLOv8-seg (segmentation) not YOLOv8 (detection).
"""

import torch
from ultralytics import YOLO
import argparse
from pathlib import Path
import yaml


def train_yolov8_seg(
    data_yaml, model_size="n", epochs=100, imgsz=640, batch=16, device="0"
):
    """
    Train YOLOv8 segmentation model.

    Args:
        data_yaml: Path to data.yaml configuration
        model_size: Model size (n/s/m/l/x)
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: Device to use (cuda device id or 'cpu')
    """
    print("=" * 60)
    print("YOLOv8 Segmentation Training")
    print("=" * 60)

    # Check if CUDA is available
    if device != "cpu" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"

    # Initialize model
    model_name = f"yolov8{model_size}-seg.pt"
    print(f"\nLoading model: {model_name}")
    model = YOLO(model_name)

    # Load data config to verify
    with open(data_yaml, "r") as f:
        data_config = yaml.safe_load(f)

    print(f"\nDataset configuration:")
    print(f"  Path: {data_config['path']}")
    print(f"  Classes: {data_config['nc']}")
    print(f"  Names: {data_config['names']}")

    # Training arguments
    train_args = {
        "data": data_yaml,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "project": "runs/segment",
        "name": "flood_detection",
        "exist_ok": True,
        "patience": 50,
        "save": True,
        "save_period": 10,
        "cache": False,
        "workers": 8,
        "optimizer": "SGD",
        "lr0": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "plots": True,
        "verbose": True,
    }

    print("\nTraining parameters:")
    for key, value in train_args.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    # Train the model
    results = model.train(**train_args)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nBest model saved to: runs/segment/flood_detection/weights/best.pt")
    print(f"Last model saved to: runs/segment/flood_detection/weights/last.pt")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Segmentation Model")
    parser.add_argument(
        "--data",
        type=str,
        default="data.yaml",
        help="Path to data.yaml configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="Model size (n=nano, s=small, m=medium, l=large, x=xlarge)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Image size for training"
    )
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device", type=str, default="0", help="Device to use (cuda device id or cpu)"
    )

    args = parser.parse_args()

    # Verify data.yaml exists
    if not Path(args.data).exists():
        print(f"Error: {args.data} not found!")
        print("Please run 3_create_data_yaml.py first")
        return

    # Train model
    train_yolov8_seg(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()
