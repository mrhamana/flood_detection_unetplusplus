"""
Script to organize the dataset into train/val/test splits (70/20/10)
with proper directory structure for training.
"""

import shutil
from pathlib import Path
import random
import json
import argparse
from tqdm import tqdm


def copy_files(file_list, src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir):
    """Copy image and mask files to destination directories."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_mask_dir.mkdir(parents=True, exist_ok=True)

    for img_name in tqdm(file_list, desc="Copying files"):
        # Copy image
        img_src = src_img_dir / img_name
        img_dst = dst_img_dir / img_name
        if img_src.exists():
            shutil.copy2(img_src, img_dst)

        # Copy mask
        mask_name = img_name.replace(".jpg", ".png")
        mask_src = src_mask_dir / mask_name
        mask_dst = dst_mask_dir / mask_name
        if mask_src.exists():
            shutil.copy2(mask_src, mask_dst)


def organize_dataset(
    data_root,
    processed_root,
    output_root,
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42,
):
    """
    Organize dataset into train/val/test splits.

    Args:
        data_root: Original data directory
        processed_root: Directory with converted masks
        output_root: Output directory for organized dataset
        train_ratio: Proportion of training data
        val_ratio: Proportion of validation data
        test_ratio: Proportion of test data
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    data_root = Path(data_root)
    processed_root = Path(processed_root)
    output_root = Path(output_root)

    print("=" * 60)
    print("Dataset Organization")
    print("=" * 60)

    # Collect all image files from all splits
    all_images = []
    for split in ["train", "validation", "test"]:
        img_dir = data_root / split / "img"
        if img_dir.exists():
            images = list(img_dir.glob("*.jpg"))
            all_images.extend(images)

    # Get just the filenames
    all_image_names = [img.name for img in all_images]

    # Remove duplicates
    all_image_names = list(set(all_image_names))

    print(f"\nTotal images found: {len(all_image_names)}")

    # Shuffle
    random.shuffle(all_image_names)

    # Calculate split sizes
    total = len(all_image_names)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    # Split the data
    train_files = all_image_names[:train_size]
    val_files = all_image_names[train_size : train_size + val_size]
    test_files = all_image_names[train_size + val_size :]

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_files)} ({len(train_files)/total*100:.1f}%)")
    print(f"  Val:   {len(val_files)} ({len(val_files)/total*100:.1f}%)")
    print(f"  Test:  {len(test_files)} ({len(test_files)/total*100:.1f}%)")

    # Create directory structure
    splits = {"train": train_files, "val": val_files, "test": test_files}

    # Copy files to new structure
    for split_name, file_list in splits.items():
        print(f"\nOrganizing {split_name} split...")

        # Create directories
        img_dir = output_root / "images" / split_name
        mask_dir = output_root / "masks" / split_name

        # Find and copy files from any original split
        for img_name in tqdm(file_list, desc=f"Processing {split_name}"):
            # Search for image in all original splits
            img_found = False
            for original_split in ["train", "validation", "test"]:
                src_img = data_root / original_split / "img" / img_name
                if src_img.exists():
                    # Copy image
                    img_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_img, img_dir / img_name)

                    # Copy mask
                    mask_name = img_name.replace(".jpg", ".png")
                    src_mask = processed_root / original_split / "masks" / mask_name
                    if src_mask.exists():
                        mask_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_mask, mask_dir / mask_name)

                    img_found = True
                    break

            if not img_found:
                print(f"Warning: Could not find {img_name}")

    # Save split information
    split_info = {
        "train": train_files,
        "val": val_files,
        "test": test_files,
        "total": total,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
    }

    with open(output_root / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

    print("\n" + "=" * 60)
    print("Dataset organization complete!")
    print(f"Output directory: {output_root}")
    print("=" * 60)

    return split_info


def main():
    parser = argparse.ArgumentParser(
        description="Organize dataset into train/val/test splits"
    )
    parser.add_argument(
        "--data_root", type=str, default="data", help="Original data directory"
    )
    parser.add_argument(
        "--processed_root",
        type=str,
        default="processed_data",
        help="Directory with converted masks",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="organized_data",
        help="Output directory for organized dataset",
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.7, help="Training data ratio"
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.2, help="Validation data ratio"
    )
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test data ratio")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    organize_dataset(
        args.data_root,
        args.processed_root,
        args.output_root,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )


if __name__ == "__main__":
    main()
