"""
Generate data.yaml configuration for YOLOv8 segmentation training.
"""

import yaml
from pathlib import Path
import json


def create_data_yaml(organized_data_root, output_path="data.yaml"):
    """
    Create data.yaml file for YOLOv8 training.

    Args:
        organized_data_root: Path to organized dataset
        output_path: Output path for data.yaml
    """
    organized_data_root = Path(organized_data_root).resolve()

    # Load class mapping
    class_mapping_file = Path("processed_data") / "class_mapping.json"
    if class_mapping_file.exists():
        with open(class_mapping_file, "r") as f:
            class_mapping = json.load(f)
    else:
        # Default class mapping
        class_mapping = {
            "water": 1,
            "building non-flooded": 2,
            "building flooded": 3,
            "road non-flooded": 4,
            "road flooded": 5,
            "tree": 6,
            "grass": 7,
            "vehicle": 8,
            "pool": 9,
        }

    # Create class names list (sorted by class ID)
    class_items = sorted(class_mapping.items(), key=lambda x: x[1])
    names = {item[1]: item[0] for item in class_items}

    # For binary flood detection, you might want to simplify:
    # names = {0: 'background', 1: 'flood'}

    # Create data.yaml structure
    data_config = {
        "path": str(organized_data_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_mapping),  # Number of classes
        "names": names,  # Class names dictionary
    }

    # Save to YAML file
    output_path = Path(output_path)
    with open(output_path, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)

    print("=" * 60)
    print("data.yaml Configuration Generated")
    print("=" * 60)
    print(f"\nConfiguration saved to: {output_path}")
    print(f"\nDataset path: {organized_data_root}")
    print(f"Number of classes: {len(class_mapping)}")
    print("\nClass mapping:")
    for class_name, class_id in sorted(class_mapping.items(), key=lambda x: x[1]):
        print(f"  {class_id}: {class_name}")
    print("=" * 60)

    return data_config


def create_simple_flood_yaml(organized_data_root, output_path="data_simple.yaml"):
    """
    Create simplified binary flood detection configuration.
    Combines all flooded areas into class 1.
    """
    organized_data_root = Path(organized_data_root).resolve()

    # Binary classification: background vs flood
    data_config = {
        "path": str(organized_data_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,  # Binary: background + flood
        "names": {0: "background", 1: "flood"},
    }

    output_path = Path(output_path)
    with open(output_path, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)

    print("\nSimplified binary flood detection config saved to:", output_path)

    return data_config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate data.yaml for YOLOv8")
    parser.add_argument(
        "--data_root",
        type=str,
        default="organized_data",
        help="Path to organized dataset",
    )
    parser.add_argument(
        "--output", type=str, default="data.yaml", help="Output path for data.yaml"
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Create simplified binary flood detection config",
    )

    args = parser.parse_args()

    # Create full multi-class config
    create_data_yaml(args.data_root, args.output)

    # Create simplified binary config
    if args.simple:
        simple_path = args.output.replace(".yaml", "_simple.yaml")
        create_simple_flood_yaml(args.data_root, simple_path)
