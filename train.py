# train.py
import os
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from dataset import (
    build_datasets,
    NUM_CLASSES,
    IGNORE_INDEX,
    CLASS_NAMES,
)

from model import UNet

from losses import (
    build_loss,
    pixel_accuracy,
    confusion_matrix,
    mean_iou_from_confusion_matrix,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train U-Net on Stanford Background Dataset"
    )

    parser.add_argument(
        "--root",
        type=str,
        default="./iccv09Data",
        help="Path to Stanford Background Dataset root directory",
    )

    parser.add_argument(
        "--loss",
        type=str,
        default="ce",
        choices=["ce", "dice", "ce_dice"],
        help="Loss type: ce, dice, or ce_dice",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Input image size. Images and masks will be resized to image_size x image_size",
    )

    parser.add_argument(
        "--base-channels",
        type=int,
        default=32,
        help="Base channels of U-Net. Use 32 if GPU memory is limited, 64 for larger model.",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of DataLoader workers",
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation set ratio",
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test set ratio",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )

    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Use wandb for logging",
    )

    parser.add_argument(
        "--project",
        type=str,
        default="unet-stanford-background",
        help="wandb project name",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="wandb run name",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: cuda or cpu",
    )

    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.benchmark = True


def create_loaders(args):
    train_dataset, val_dataset, test_dataset = build_datasets(
        root=args.root,
        image_size=(args.image_size, args.image_size),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    model.train()

    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    hist_total = torch.zeros(
        num_classes,
        num_classes,
        device=device,
        dtype=torch.long,
    )

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch} [Train]",
        leave=False,
    )

    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        batch_loss = loss.item()
        batch_acc = pixel_accuracy(
            logits,
            masks,
            ignore_index=ignore_index,
        )

        hist = confusion_matrix(
            logits,
            masks,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

        hist_total += hist.to(device)

        total_loss += batch_loss
        total_acc += batch_acc
        num_batches += 1

        progress_bar.set_postfix(
            loss=f"{batch_loss:.4f}",
            acc=f"{batch_acc:.4f}",
        )

    avg_loss = total_loss / max(num_batches, 1)
    avg_acc = total_acc / max(num_batches, 1)

    miou, class_ious = mean_iou_from_confusion_matrix(hist_total)

    return {
        "loss": avg_loss,
        "pixel_acc": avg_acc,
        "miou": miou,
        "class_ious": class_ious.detach().cpu(),
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
    split_name="Val",
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    hist_total = torch.zeros(
        num_classes,
        num_classes,
        device=device,
        dtype=torch.long,
    )

    progress_bar = tqdm(
        loader,
        desc=f"[{split_name}]",
        leave=False,
    )

    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        batch_loss = loss.item()
        batch_acc = pixel_accuracy(
            logits,
            masks,
            ignore_index=ignore_index,
        )

        hist = confusion_matrix(
            logits,
            masks,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

        hist_total += hist.to(device)

        total_loss += batch_loss
        total_acc += batch_acc
        num_batches += 1

        progress_bar.set_postfix(
            loss=f"{batch_loss:.4f}",
            acc=f"{batch_acc:.4f}",
        )

    avg_loss = total_loss / max(num_batches, 1)
    avg_acc = total_acc / max(num_batches, 1)

    miou, class_ious = mean_iou_from_confusion_matrix(hist_total)

    return {
        "loss": avg_loss,
        "pixel_acc": avg_acc,
        "miou": miou,
        "class_ious": class_ious.detach().cpu(),
    }


def save_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_miou,
    args,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_miou": best_miou,
        "args": vars(args),
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(checkpoint, save_path)


def print_metrics(epoch, train_metrics, val_metrics, lr):
    print(
        f"Epoch [{epoch}] "
        f"lr={lr:.6f} | "
        f"train_loss={train_metrics['loss']:.4f}, "
        f"train_acc={train_metrics['pixel_acc']:.4f}, "
        f"train_mIoU={train_metrics['miou']:.4f} | "
        f"val_loss={val_metrics['loss']:.4f}, "
        f"val_acc={val_metrics['pixel_acc']:.4f}, "
        f"val_mIoU={val_metrics['miou']:.4f}"
    )


def log_to_wandb(epoch, train_metrics, val_metrics, lr):
    if wandb is None:
        return

    log_dict = {
        "epoch": epoch,
        "lr": lr,
        "train/loss": train_metrics["loss"],
        "train/pixel_acc": train_metrics["pixel_acc"],
        "train/mIoU": train_metrics["miou"],
        "val/loss": val_metrics["loss"],
        "val/pixel_acc": val_metrics["pixel_acc"],
        "val/mIoU": val_metrics["miou"],
    }

    for i, class_name in enumerate(CLASS_NAMES):
        log_dict[f"val_iou/{class_name}"] = val_metrics["class_ious"][i].item()

    wandb.log(log_dict)


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("========== Config ==========")
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("============================")

    train_loader, val_loader, test_loader = create_loaders(args)

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    model = UNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        bilinear=True,
    ).to(device)

    criterion = build_loss(
        loss_type=args.loss,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )

    if args.use_wandb:
        if wandb is None:
            raise ImportError(
                "wandb is not installed. Please run: pip install wandb"
            )

        run_name = args.run_name
        if run_name is None:
            run_name = f"unet_{args.loss}_bs{args.batch_size}_lr{args.lr}"

        wandb.init(
            project=args.project,
            name=run_name,
            config=vars(args),
        )

    best_miou = -1.0
    best_path = save_dir / f"best_unet_{args.loss}.pth"
    last_path = save_dir / f"last_unet_{args.loss}.pth"

    print("\nStart training...")

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            split_name="Val",
        )

        scheduler.step()

        print_metrics(
            epoch=epoch,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            lr=current_lr,
        )

        if args.use_wandb:
            log_to_wandb(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                lr=current_lr,
            )

        save_checkpoint(
            save_path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_miou=best_miou,
            args=args,
        )

        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]

            save_checkpoint(
                save_path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_miou=best_miou,
                args=args,
            )

            print(
                f"New best model saved to {best_path} "
                f"with val mIoU={best_miou:.4f}"
            )

    print("\nTraining finished.")
    print(f"Best val mIoU: {best_miou:.4f}")
    print(f"Best checkpoint: {best_path}")

    print("\nLoading best checkpoint for test evaluation...")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        split_name="Test",
    )

    print("\n========== Test Results ==========")
    print(f"Test Loss:      {test_metrics['loss']:.4f}")
    print(f"Test Pixel Acc: {test_metrics['pixel_acc']:.4f}")
    print(f"Test mIoU:      {test_metrics['miou']:.4f}")

    print("\nPer-class IoU:")
    for i, class_name in enumerate(CLASS_NAMES):
        class_iou = test_metrics["class_ious"][i].item()
        print(f"{i:02d} {class_name:12s}: {class_iou:.4f}")

    print("==================================")

    if args.use_wandb:
        wandb.log(
            {
                "test/loss": test_metrics["loss"],
                "test/pixel_acc": test_metrics["pixel_acc"],
                "test/mIoU": test_metrics["miou"],
            }
        )

        for i, class_name in enumerate(CLASS_NAMES):
            wandb.log(
                {
                    f"test_iou/{class_name}": test_metrics["class_ious"][i].item()
                }
            )

        wandb.finish()


if __name__ == "__main__":
    main()