"""
Inference and validation script for trained flood detection model.
Supports both YOLOv8 segmentation and custom models.
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import argparse
from tqdm import tqdm


def visualize_segmentation(image, mask, class_names, alpha=0.5, save_path=None):
    """
    Visualize segmentation results.

    Args:
        image: Original image (numpy array)
        mask: Segmentation mask (numpy array)
        class_names: Dictionary mapping class IDs to names
        alpha: Transparency for overlay
        save_path: Path to save visualization
    """
    # Create color map for classes
    np.random.seed(42)
    num_classes = max(class_names.keys()) + 1
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Background is black

    # Create colored mask
    colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id in np.unique(mask):
        if class_id == 0:
            continue
        colored_mask[mask == class_id] = colors[class_id]

    # Overlay on original image
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Segmentation mask
    axes[1].imshow(colored_mask)
    axes[1].set_title("Segmentation Mask")
    axes[1].axis("off")

    # Overlay
    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    # Add legend
    legend_elements = []
    for class_id, class_name in class_names.items():
        if class_id == 0:
            continue
        color = colors[class_id] / 255.0
        legend_elements.append(plt.Rectangle((0, 0), 1, 1, fc=color, label=class_name))

    if legend_elements:
        axes[2].legend(handles=legend_elements, loc="upper right", fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()

    plt.close()

    return overlay


def predict_yolov8(model_path, image_path, conf=0.25, save_dir="predictions"):
    """
    Run inference using YOLOv8 segmentation model.

    Args:
        model_path: Path to trained model weights
        image_path: Path to input image
        conf: Confidence threshold
        save_dir: Directory to save results
    """
    # Load model
    model = YOLO(model_path)

    # Run inference
    results = model.predict(
        source=image_path,
        conf=conf,
        save=True,
        save_txt=False,
        save_conf=True,
        project=save_dir,
        name="yolov8_results",
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=2,
    )

    return results


def predict_single_image(model_path, image_path, output_dir="predictions", conf=0.25):
    """
    Predict on a single image and visualize results.

    Args:
        model_path: Path to model weights
        image_path: Path to input image
        output_dir: Output directory
        conf: Confidence threshold
    """
    print(f"\nProcessing: {image_path}")

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return

    # Run inference
    model = YOLO(model_path)
    results = model.predict(source=image_path, conf=conf, verbose=False)

    # Get results
    result = results[0]

    # Visualize
    if hasattr(result, "masks") and result.masks is not None:
        # Get mask
        masks = result.masks.data.cpu().numpy()

        # Combine all masks
        combined_mask = np.zeros(masks[0].shape, dtype=np.uint8)
        for i, mask in enumerate(masks):
            combined_mask[mask > 0.5] = i + 1

        # Get class names
        class_names = result.names

        # Visualize
        output_path = output_dir / f"{Path(image_path).stem}_result.png"
        visualize_segmentation(image, combined_mask, class_names, save_path=output_path)

        # Also save the annotated image from YOLO
        result_image = result.plot()
        cv2.imwrite(str(output_dir / f"{Path(image_path).stem}_yolo.png"), result_image)

    else:
        print("No masks detected in image")
        # Still save the YOLO visualization
        result_image = result.plot()
        cv2.imwrite(str(output_dir / f"{Path(image_path).stem}_yolo.png"), result_image)


def predict_directory(model_path, image_dir, output_dir="predictions", conf=0.25):
    """
    Run inference on all images in a directory.

    Args:
        model_path: Path to model weights
        image_dir: Directory containing images
        output_dir: Output directory
        conf: Confidence threshold
    """
    image_dir = Path(image_dir)
    image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))

    print(f"\nFound {len(image_files)} images in {image_dir}")

    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            predict_single_image(model_path, image_path, output_dir, conf)
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")


def validate_model(model_path, data_yaml):
    """
    Validate model on validation/test set.

    Args:
        model_path: Path to model weights
        data_yaml: Path to data.yaml configuration
    """
    print("\n" + "=" * 60)
    print("Model Validation")
    print("=" * 60)

    model = YOLO(model_path)

    # Run validation
    metrics = model.val(data=data_yaml, split="val")

    print("\nValidation Results:")
    print(f"  mAP50: {metrics.seg.map50:.4f}")
    print(f"  mAP50-95: {metrics.seg.map:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Flood Detection Inference")
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model weights"
    )
    parser.add_argument(
        "--source", type=str, required=True, help="Path to image or directory"
    )
    parser.add_argument(
        "--output", type=str, default="predictions", help="Output directory"
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument(
        "--validate", action="store_true", help="Run validation on test set"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data.yaml",
        help="Path to data.yaml (for validation)",
    )

    args = parser.parse_args()

    # Check if model exists
    if not Path(args.model).exists():
        print(f"Error: Model {args.model} not found!")
        return

    # Run validation if requested
    if args.validate:
        validate_model(args.model, args.data)
        return

    # Check if source is file or directory
    source_path = Path(args.source)

    if source_path.is_file():
        predict_single_image(args.model, args.source, args.output, args.conf)
    elif source_path.is_dir():
        predict_directory(args.model, args.source, args.output, args.conf)
    else:
        print(f"Error: {args.source} is not a valid file or directory")


if __name__ == "__main__":
    main()
