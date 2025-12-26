"""
Script to convert JSON annotations with bitmap data to segmentation masks.
This handles the Supervisely format with compressed bitmap data.
"""

import json
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import base64
import zlib
from tqdm import tqdm
import argparse


def decode_bitmap(bitmap_data, origin, image_shape):
    """
    Decode bitmap data from Supervisely format.

    Args:
        bitmap_data: Base64 encoded PNG data
        origin: [x, y] position of the bitmap in the image
        image_shape: (height, width) of the full image

    Returns:
        Binary mask as numpy array
    """
    # Decode base64 to bytes
    png_data = base64.b64decode(bitmap_data)

    # Decode PNG image
    nparr = np.frombuffer(png_data, np.uint8)
    bitmap = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    # Create full-size mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Get bitmap dimensions
    h, w = bitmap.shape
    x, y = origin

    # Paste bitmap at origin position
    y_end = min(y + h, image_shape[0])
    x_end = min(x + w, image_shape[1])

    bitmap_h = y_end - y
    bitmap_w = x_end - x

    mask[y:y_end, x:x_end] = bitmap[:bitmap_h, :bitmap_w]

    return mask > 0


def parse_json_annotation(json_path, output_mask_path, class_mapping):
    """
    Parse a single JSON file and create segmentation mask.

    Args:
        json_path: Path to JSON annotation file
        output_mask_path: Path to save the mask
        class_mapping: Dict mapping class names to integer IDs

    Returns:
        True if successful, False otherwise
    """
    try:
        with open(json_path, "r") as f:
            data = json.load(f)

        # Get image dimensions
        height = data["size"]["height"]
        width = data["size"]["width"]

        # Initialize mask (0 = background)
        mask = np.zeros((height, width), dtype=np.uint8)

        # Process each object
        for obj in data.get("objects", []):
            class_title = obj["classTitle"]

            # Map class to ID (skip if class not in mapping)
            if class_title not in class_mapping:
                continue

            class_id = class_mapping[class_title]

            # Decode bitmap if present
            if obj["geometryType"] == "bitmap" and "bitmap" in obj:
                bitmap_info = obj["bitmap"]
                origin = bitmap_info["origin"]
                bitmap_data = bitmap_info["data"]

                # Decode the bitmap mask
                obj_mask = decode_bitmap(bitmap_data, origin, (height, width))

                # Add to mask (higher class IDs override lower ones)
                mask[obj_mask] = class_id

        # Save mask
        cv2.imwrite(str(output_mask_path), mask)
        return True

    except Exception as e:
        print(f"Error processing {json_path}: {str(e)}")
        return False


def create_class_mapping():
    """
    Define class mapping for flood detection.
    Adjust this based on your specific needs.
    """
    # Class ID 0 is reserved for background
    class_mapping = {
        "water": 1,  # Flooded water (most important)
        "building non-flooded": 2,
        "building flooded": 3,
        "road non-flooded": 4,
        "road flooded": 5,
        "tree": 6,
        "grass": 7,
        "vehicle": 8,
        "pool": 9,
    }

    return class_mapping


def convert_dataset(data_root, output_root, split="train"):
    """
    Convert all JSON annotations in a split to segmentation masks.

    Args:
        data_root: Root directory of the dataset
        output_root: Output directory for masks
        split: 'train', 'validation', or 'test'
    """
    data_root = Path(data_root)
    output_root = Path(output_root)

    # Create output directory
    mask_dir = output_root / split / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Get class mapping
    class_mapping = create_class_mapping()

    # Get all JSON files
    ann_dir = data_root / split / "ann"
    json_files = list(ann_dir.glob("*.json"))

    print(f"\nProcessing {split} split: {len(json_files)} annotations")

    # Process each JSON file
    success_count = 0
    for json_path in tqdm(json_files, desc=f"Converting {split}"):
        # Get corresponding image name
        img_name = json_path.stem  # e.g., '7109.jpg' from '7109.jpg.json'
        mask_name = img_name.replace(".jpg", ".png")

        output_path = mask_dir / mask_name

        if parse_json_annotation(json_path, output_path, class_mapping):
            success_count += 1

    print(f"Successfully converted {success_count}/{len(json_files)} annotations")

    # Save class mapping
    mapping_file = output_root / "class_mapping.json"
    with open(mapping_file, "w") as f:
        json.dump(class_mapping, f, indent=2)

    print(f"Class mapping saved to {mapping_file}")

    return class_mapping


def main():
    parser = argparse.ArgumentParser(
        description="Convert JSON annotations to segmentation masks"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="data",
        help="Root directory containing train/val/test folders",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="processed_data",
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        help="Splits to process",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("JSON to Segmentation Mask Converter")
    print("=" * 60)

    # Process each split
    for split in args.splits:
        split_dir = Path(args.data_root) / split
        if split_dir.exists():
            convert_dataset(args.data_root, args.output_root, split)
        else:
            print(f"Warning: {split} directory not found, skipping...")

    print("\nConversion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
