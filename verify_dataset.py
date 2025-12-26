"""
Dataset verification script.
Run this BEFORE training to check if your data is properly formatted.
"""

import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter


def check_json_structure(data_root="data"):
    """Check if JSON files have the expected structure."""
    print("=" * 60)
    print("Checking JSON Structure")
    print("=" * 60)

    data_root = Path(data_root)
    sample_json = None

    # Find a sample JSON file
    for split in ["train", "validation", "test"]:
        ann_dir = data_root / split / "ann"
        if ann_dir.exists():
            json_files = list(ann_dir.glob("*.json"))
            if json_files:
                sample_json = json_files[0]
                break

    if sample_json is None:
        print("❌ No JSON files found!")
        return False

    print(f"\n✓ Found JSON files")
    print(f"  Sample: {sample_json.name}")

    # Load and check structure
    with open(sample_json, "r") as f:
        data = json.load(f)

    # Check required fields
    required_fields = ["size", "objects"]
    for field in required_fields:
        if field in data:
            print(f"  ✓ Has '{field}' field")
        else:
            print(f"  ❌ Missing '{field}' field")
            return False

    # Check image size
    print(f"\n✓ Image dimensions: {data['size']['width']}x{data['size']['height']}")

    # Check objects
    num_objects = len(data.get("objects", []))
    print(f"✓ Number of objects: {num_objects}")

    if num_objects > 0:
        obj = data["objects"][0]
        print(f"✓ Object structure:")
        print(f"  - classTitle: {obj.get('classTitle')}")
        print(f"  - geometryType: {obj.get('geometryType')}")
        if obj.get("geometryType") == "bitmap" and "bitmap" in obj:
            print(f"  - bitmap data: Present (compressed)")

    return True


def check_images_exist(data_root="data"):
    """Check if image files exist for all JSON annotations."""
    print("\n" + "=" * 60)
    print("Checking Images")
    print("=" * 60)

    data_root = Path(data_root)
    total_json = 0
    total_images = 0
    missing_images = []

    for split in ["train", "validation", "test"]:
        ann_dir = data_root / split / "ann"
        img_dir = data_root / split / "img"

        if not ann_dir.exists():
            continue

        json_files = list(ann_dir.glob("*.json"))
        total_json += len(json_files)

        for json_file in json_files:
            img_name = json_file.stem  # e.g., '7109.jpg' from '7109.jpg.json'
            img_path = img_dir / img_name

            if img_path.exists():
                total_images += 1
            else:
                missing_images.append(str(img_path))

    print(f"\n✓ Total JSON files: {total_json}")
    print(f"✓ Images found: {total_images}")

    if missing_images:
        print(f"\n❌ Missing images: {len(missing_images)}")
        for img in missing_images[:5]:
            print(f"  - {img}")
        if len(missing_images) > 5:
            print(f"  ... and {len(missing_images) - 5} more")
        return False
    else:
        print("\n✓ All images present!")

    return True


def analyze_classes(data_root="data"):
    """Analyze class distribution in the dataset."""
    print("\n" + "=" * 60)
    print("Analyzing Classes")
    print("=" * 60)

    data_root = Path(data_root)
    class_counts = Counter()

    for split in ["train", "validation", "test"]:
        ann_dir = data_root / split / "ann"
        if not ann_dir.exists():
            continue

        json_files = list(ann_dir.glob("*.json"))

        for json_file in json_files:
            with open(json_file, "r") as f:
                data = json.load(f)

            for obj in data.get("objects", []):
                class_title = obj.get("classTitle", "unknown")
                class_counts[class_title] += 1

    print(f"\n✓ Found {len(class_counts)} unique classes:")
    for class_name, count in class_counts.most_common():
        print(f"  - {class_name}: {count} instances")

    return dict(class_counts)


def visualize_sample(data_root="data", processed_root="processed_data"):
    """Visualize a sample image with its mask."""
    print("\n" + "=" * 60)
    print("Creating Sample Visualization")
    print("=" * 60)

    data_root = Path(data_root)
    processed_root = Path(processed_root)

    # Find a sample image
    for split in ["train", "validation", "test"]:
        img_dir = data_root / split / "img"
        mask_dir = processed_root / split / "masks"

        if img_dir.exists():
            img_files = list(img_dir.glob("*.jpg"))
            if img_files:
                img_path = img_files[0]
                mask_path = mask_dir / img_path.name.replace(".jpg", ".png")

                if not mask_path.exists():
                    print(f"  ⚠️  Mask not found. Run step 1 first:")
                    print(f"     python scripts/1_convert_json_to_masks.py")
                    continue

                # Load image and mask
                image = cv2.imread(str(img_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

                # Create visualization
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                axes[0].imshow(image)
                axes[0].set_title(f"Original Image\n{image.shape[1]}x{image.shape[0]}")
                axes[0].axis("off")

                axes[1].imshow(mask, cmap="jet")
                axes[1].set_title(f"Segmentation Mask\nClasses: {np.unique(mask)}")
                axes[1].axis("off")

                # Overlay
                mask_colored = np.zeros_like(image)
                colors = plt.cm.jet(np.linspace(0, 1, 256))[:, :3] * 255
                for i in np.unique(mask):
                    if i == 0:
                        continue
                    mask_colored[mask == i] = colors[i * 25 % 256]

                overlay = cv2.addWeighted(
                    image, 0.6, mask_colored.astype(np.uint8), 0.4, 0
                )
                axes[2].imshow(overlay)
                axes[2].set_title("Overlay")
                axes[2].axis("off")

                plt.tight_layout()
                plt.savefig("dataset_sample.png", dpi=150, bbox_inches="tight")
                plt.close()

                print(f"\n✓ Sample visualization saved to: dataset_sample.png")
                print(f"  - Image: {img_path.name}")
                print(f"  - Shape: {image.shape}")
                print(f"  - Mask classes: {np.unique(mask)}")

                return True

    print("  ❌ No samples found to visualize")
    return False


def check_dataset_stats(data_root="data"):
    """Get overall dataset statistics."""
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)

    data_root = Path(data_root)
    stats = {}

    for split in ["train", "validation", "test"]:
        img_dir = data_root / split / "img"
        ann_dir = data_root / split / "ann"

        if img_dir.exists():
            num_images = len(list(img_dir.glob("*.jpg")))
            num_annotations = (
                len(list(ann_dir.glob("*.json"))) if ann_dir.exists() else 0
            )
            stats[split] = {"images": num_images, "annotations": num_annotations}

    total_images = sum(s["images"] for s in stats.values())

    print(f"\n✓ Total images: {total_images}")
    for split, counts in stats.items():
        if counts["images"] > 0:
            percentage = (
                (counts["images"] / total_images * 100) if total_images > 0 else 0
            )
            print(
                f"  - {split:12s}: {counts['images']:3d} images, {counts['annotations']:3d} annotations ({percentage:.1f}%)"
            )

    return stats


def verify_organized_dataset(organized_root="organized_data"):
    """Verify the organized dataset structure."""
    print("\n" + "=" * 60)
    print("Checking Organized Dataset")
    print("=" * 60)

    organized_root = Path(organized_root)

    if not organized_root.exists():
        print("\n⚠️  Organized dataset not found!")
        print("   Run: python scripts/2_organize_dataset.py")
        return False

    required_dirs = [
        "images/train",
        "images/val",
        "images/test",
        "masks/train",
        "masks/val",
        "masks/test",
    ]

    all_exist = True
    for dir_path in required_dirs:
        full_path = organized_root / dir_path
        if full_path.exists():
            num_files = len(list(full_path.glob("*.*")))
            print(f"  ✓ {dir_path:20s}: {num_files:3d} files")
        else:
            print(f"  ❌ {dir_path:20s}: Not found")
            all_exist = False

    # Check split info
    split_info_path = organized_root / "split_info.json"
    if split_info_path.exists():
        print(f"\n✓ Split info available")
        with open(split_info_path, "r") as f:
            split_info = json.load(f)
        print(f"  - Train: {len(split_info['train'])} files")
        print(f"  - Val: {len(split_info['val'])} files")
        print(f"  - Test: {len(split_info['test'])} files")

    return all_exist


def check_data_yaml():
    """Check if data.yaml exists and is valid."""
    print("\n" + "=" * 60)
    print("Checking data.yaml")
    print("=" * 60)

    yaml_path = Path("data.yaml")

    if not yaml_path.exists():
        print("\n⚠️  data.yaml not found!")
        print("   Run: python scripts/3_create_data_yaml.py")
        return False

    import yaml

    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    print("\n✓ data.yaml exists")
    print(f"  - Path: {config.get('path')}")
    print(f"  - Classes: {config.get('nc')}")
    print(f"  - Names: {list(config.get('names', {}).values())[:5]}...")

    return True


def main():
    """Run all verification checks."""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "     FLOOD DETECTION DATASET VERIFICATION".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")

    results = {
        "json_structure": check_json_structure(),
        "images_exist": check_images_exist(),
        "dataset_stats": check_dataset_stats() is not None,
        "class_analysis": analyze_classes() is not None,
    }

    print("\n" + "=" * 60)
    print("Pipeline Status")
    print("=" * 60)

    # Check processed data
    if Path("processed_data").exists():
        print("\n✓ Step 1: Data Conversion [DONE]")
        visualize_sample()
    else:
        print("\n⏳ Step 1: Data Conversion [TODO]")
        print("   Run: python scripts/1_convert_json_to_masks.py")

    # Check organized data
    if verify_organized_dataset():
        print("\n✓ Step 2: Dataset Organization [DONE]")
    else:
        print("\n⏳ Step 2: Dataset Organization [TODO]")
        print("   Run: python scripts/2_organize_dataset.py")

    # Check config
    if check_data_yaml():
        print("\n✓ Step 3: Configuration [DONE]")
    else:
        print("\n⏳ Step 3: Configuration [TODO]")
        print("   Run: python scripts/3_create_data_yaml.py")

    # Check training
    if Path("runs/segment/flood_detection/weights/best.pt").exists():
        print("\n✓ Step 4: Model Training [DONE]")
        print("   Model: runs/segment/flood_detection/weights/best.pt")
    else:
        print("\n⏳ Step 4: Model Training [TODO]")
        print("   Run: python scripts/4_train_yolov8.py")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if all(results.values()):
        print("\n✓ All checks passed! Dataset is ready.")
        print("\nNext step:")
        print("  ./run_pipeline.sh yolov8")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
