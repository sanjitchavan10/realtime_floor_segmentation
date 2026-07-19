"""
Fine-tunes the MobileNetV2-UNet on the ADE20K-derived floor dataset.

Loss: BCE + Dice (Dice compensates for the class imbalance between floor and
non-floor pixels, which plain BCE handles poorly on wide shots with little
floor visible).
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import FloorSegDataset
from model import build_model


def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(1)
    union = probs.sum(1) + targets.sum(1)
    return 1 - ((2 * intersection + eps) / (union + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    inter, union, correct, total = 0.0, 0.0, 0.0, 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        preds = (torch.sigmoid(model(images)) > 0.5).float()
        inter += (preds * masks).sum().item()
        union += ((preds + masks) > 0).float().sum().item()
        correct += (preds == masks).float().sum().item()
        total += masks.numel()
    iou = inter / union if union > 0 else 0.0
    pixel_acc = correct / total if total > 0 else 0.0
    return iou, pixel_acc
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--out", default="models/256px/checkpoint.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_ds = FloorSegDataset(args.data_root, "train", size=args.size)
    val_ds = FloorSegDataset(args.data_root, "val", size=args.size)
    print(f"train images: {len(train_ds)}, val images: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce = torch.nn.BCEWithLogitsLoss()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        iou, pixel_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - epoch_start
        print(
            f"epoch {epoch:03d}/{args.epochs} | loss {train_loss:.4f} | "
            f"val IoU {iou:.4f} | val pixel-acc {pixel_acc:.4f} | {elapsed:.1f}s"
        )

        if iou > best_iou:
            best_iou = iou
            torch.save(model.state_dict(), args.out)
            print(f"  -> new best (IoU {best_iou:.4f}), saved to {args.out}")

    print(f"Training done. Best val IoU: {best_iou:.4f}. Checkpoint: {args.out}")


if __name__ == "__main__":
    main()
