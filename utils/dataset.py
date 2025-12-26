"""
Dataset class for flood detection segmentation.
"""

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class FloodSegmentationDataset(Dataset):
    """
    Dataset class for flood segmentation.
    """

    def __init__(self, image_dir, mask_dir, transform=None, image_size=256):
        """
        Args:
            image_dir: Directory containing images
            mask_dir: Directory containing masks
            transform: Albumentations transform
            image_size: Size to resize images to
        """
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.image_size = image_size

        # Get all image files
        self.image_files = sorted(list(self.image_dir.glob("*.jpg")))

        # Verify corresponding masks exist
        self.valid_files = []
        for img_file in self.image_files:
            mask_file = self.mask_dir / img_file.name.replace(".jpg", ".png")
            if mask_file.exists():
                self.valid_files.append((img_file, mask_file))

        print(f"Found {len(self.valid_files)} valid image-mask pairs")

    def __len__(self):
        return len(self.valid_files)

    def __getitem__(self, idx):
        img_path, mask_path = self.valid_files[idx]

        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Resize if needed
        if image.shape[:2] != (self.image_size, self.image_size):
            image = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR,
            )
            mask = cv2.resize(
                mask,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_NEAREST,
            )

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        return image, mask.long()


def get_training_augmentation(image_size=256):
    """
    Training augmentation pipeline.
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5
            ),
            A.OneOf(
                [
                    A.ElasticTransform(p=1),
                    A.GridDistortion(p=1),
                    A.OpticalDistortion(p=1),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GaussNoise(p=1),
                    A.GaussianBlur(p=1),
                    A.MotionBlur(p=1),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(p=1),
                    A.HueSaturationValue(p=1),
                    A.RGBShift(p=1),
                ],
                p=0.3,
            ),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_validation_augmentation(image_size=256):
    """
    Validation augmentation pipeline (no random transforms).
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_dataloaders(data_root, batch_size=8, num_workers=4, image_size=256):
    """
    Get train and validation dataloaders.

    Args:
        data_root: Root directory of organized dataset
        batch_size: Batch size
        num_workers: Number of workers for data loading
        image_size: Image size

    Returns:
        train_loader, val_loader
    """
    data_root = Path(data_root)

    # Create datasets
    train_dataset = FloodSegmentationDataset(
        image_dir=data_root / "images" / "train",
        mask_dir=data_root / "masks" / "train",
        transform=get_training_augmentation(image_size),
        image_size=image_size,
    )

    val_dataset = FloodSegmentationDataset(
        image_dir=data_root / "images" / "val",
        mask_dir=data_root / "masks" / "val",
        transform=get_validation_augmentation(image_size),
        image_size=image_size,
    )

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    data_root = "organized_data"
    train_loader, val_loader = get_dataloaders(data_root, batch_size=2, num_workers=0)

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Test one batch
    for images, masks in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Mask batch shape: {masks.shape}")
        print(f"Unique mask values: {torch.unique(masks)}")
        break
