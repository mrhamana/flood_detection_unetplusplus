"""
Training script for UNet++ flood detection model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import argparse
from tqdm import tqdm
import numpy as np
from datetime import datetime

import sys

sys.path.append(str(Path(__file__).parent.parent))

from models.unet_models import get_model
from utils.dataset import get_dataloaders


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""

    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)

        # One-hot encode target
        target_one_hot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1])
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        # Calculate dice
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()

        return dice_loss


class CombinedLoss(nn.Module):
    """Combined Cross Entropy and Dice Loss."""

    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()

    def forward(self, pred, target):
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.ce_weight * ce + self.dice_weight * dice


def calculate_metrics(pred, target, num_classes):
    """Calculate IoU and Dice metrics."""
    pred = torch.argmax(pred, dim=1)

    ious = []
    dices = []

    for cls in range(num_classes):
        pred_cls = pred == cls
        target_cls = target == cls

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        if union > 0:
            iou = intersection / union
            dice = 2 * intersection / (pred_cls.sum() + target_cls.sum()).float()
        else:
            iou = torch.tensor(1.0)
            dice = torch.tensor(1.0)

        ious.append(iou.item())
        dices.append(dice.item())

    return np.mean(ious), np.mean(dices)


def train_epoch(model, train_loader, criterion, optimizer, device, num_classes):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    total_iou = 0
    total_dice = 0

    pbar = tqdm(train_loader, desc="Training")
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        # Forward
        optimizer.zero_grad()
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, masks)

        # Backward
        loss.backward()
        optimizer.step()

        # Calculate metrics
        with torch.no_grad():
            iou, dice = calculate_metrics(outputs, masks, num_classes)

        total_loss += loss.item()
        total_iou += iou
        total_dice += dice

        pbar.set_postfix(
            {"loss": f"{loss.item():.4f}", "iou": f"{iou:.4f}", "dice": f"{dice:.4f}"}
        )

    avg_loss = total_loss / len(train_loader)
    avg_iou = total_iou / len(train_loader)
    avg_dice = total_dice / len(train_loader)

    return avg_loss, avg_iou, avg_dice


def validate(model, val_loader, criterion, device, num_classes):
    """Validate model."""
    model.eval()

    total_loss = 0
    total_iou = 0
    total_dice = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            # Forward
            outputs = model(images)

            # Calculate loss and metrics
            loss = criterion(outputs, masks)
            iou, dice = calculate_metrics(outputs, masks, num_classes)

            total_loss += loss.item()
            total_iou += iou
            total_dice += dice

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "iou": f"{iou:.4f}",
                    "dice": f"{dice:.4f}",
                }
            )

    avg_loss = total_loss / len(val_loader)
    avg_iou = total_iou / len(val_loader)
    avg_dice = total_dice / len(val_loader)

    return avg_loss, avg_iou, avg_dice


def train_model(
    model_type,
    data_root,
    num_classes,
    epochs,
    batch_size,
    lr,
    image_size,
    device,
    save_dir,
):
    """
    Main training function.
    """
    print("=" * 60)
    print(f"Training {model_type.upper()} Model")
    print("=" * 60)

    # Create save directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Setup tensorboard
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"runs/{model_type}_{timestamp}")

    # Create model
    print(f"\nCreating {model_type} model...")
    model = get_model(model_type, in_channels=3, num_classes=num_classes)
    model = model.to(device)

    # Count parameters
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {params:,}")

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader = get_dataloaders(
        data_root, batch_size=batch_size, num_workers=4, image_size=image_size
    )

    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, factor=0.5
    )

    # Training loop
    best_dice = 0

    print("\nStarting training...")
    print("=" * 60)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        # Train
        train_loss, train_iou, train_dice = train_epoch(
            model, train_loader, criterion, optimizer, device, num_classes
        )

        # Validate
        val_loss, val_iou, val_dice = validate(
            model, val_loader, criterion, device, num_classes
        )

        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Log to tensorboard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("IoU/train", train_iou, epoch)
        writer.add_scalar("IoU/val", val_iou, epoch)
        writer.add_scalar("Dice/train", train_dice, epoch)
        writer.add_scalar("Dice/val", val_dice, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # Print summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(
            f"  Train - Loss: {train_loss:.4f}, IoU: {train_iou:.4f}, Dice: {train_dice:.4f}"
        )
        print(
            f"  Val   - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}, Dice: {val_dice:.4f}"
        )
        print(f"  Learning Rate: {current_lr:.6f}")

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                },
                save_dir / "best_model.pth",
            )
            print(f"  *** New best model saved! (Dice: {val_dice:.4f}) ***")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                save_dir / f"checkpoint_epoch_{epoch+1}.pth",
            )

    # Save final model
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        save_dir / "final_model.pth",
    )

    writer.close()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Models saved to: {save_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Train UNet++ Model")
    parser.add_argument(
        "--model",
        type=str,
        default="unetplusplus",
        choices=["unetplusplus", "unet"],
        help="Model architecture",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="organized_data",
        help="Root directory of organized dataset",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=2,
        help="Number of classes (including background)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--image_size", type=int, default=256, help="Input image size")
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device (cuda or cpu)"
    )
    parser.add_argument(
        "--save_dir", type=str, default="checkpoints", help="Directory to save models"
    )

    args = parser.parse_args()

    # Set device
    device = torch.device(
        args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    )
    print(f"Using device: {device}")

    # Train model
    train_model(
        model_type=args.model,
        data_root=args.data_root,
        num_classes=args.num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        device=device,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
