# losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_CLASSES = 8
IGNORE_INDEX = 255


class DiceLoss(nn.Module):
    """
    Multi-class Dice Loss for semantic segmentation.

    Args:
        num_classes: number of semantic classes.
        ignore_index: pixels with this label will be ignored.
        smooth: smoothing term to avoid division by zero.

    Inputs:
        logits:  [B, C, H, W]
        targets: [B, H, W]

    Output:
        scalar Dice Loss
    """

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        smooth=1e-6,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, targets):
        if logits.dim() != 4:
            raise ValueError(
                f"logits should have shape [B, C, H, W], got {logits.shape}"
            )

        if targets.dim() != 3:
            raise ValueError(
                f"targets should have shape [B, H, W], got {targets.shape}"
            )

        if logits.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch between logits and targets.")

        if logits.shape[-2:] != targets.shape[-2:]:
            raise ValueError("Spatial size mismatch between logits and targets.")

        probs = torch.softmax(logits, dim=1)

        valid_mask = targets != self.ignore_index

        # Replace ignored labels by 0 temporarily,
        # otherwise one_hot will fail for label 255.
        targets_clamped = targets.clone()
        targets_clamped[~valid_mask] = 0

        targets_one_hot = F.one_hot(
            targets_clamped,
            num_classes=self.num_classes,
        )

        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1).float()

        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        dims = (0, 2, 3)

        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)

        dice_score = (2.0 * intersection + self.smooth) / (
            cardinality + self.smooth
        )

        dice_loss = 1.0 - dice_score.mean()

        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Cross-Entropy Loss + Dice Loss.

    loss = ce_weight * CE + dice_weight * Dice
    """

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        ce_weight=1.0,
        dice_weight=1.0,
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)

        loss = self.ce_weight * ce + self.dice_weight * dice

        return loss


def build_loss(
    loss_type,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """
    Build loss function by name.

    Args:
        loss_type:
            "ce"       -> CrossEntropyLoss
            "dice"     -> DiceLoss
            "ce_dice"  -> CrossEntropyLoss + DiceLoss
    """

    loss_type = loss_type.lower()

    if loss_type == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)

    if loss_type == "dice":
        return DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    if loss_type in ["ce_dice", "combined", "ce+dice"]:
        return CombinedLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            ce_weight=1.0,
            dice_weight=1.0,
        )

    raise ValueError(
        f"Unknown loss_type: {loss_type}. "
        f"Expected one of: ce, dice, ce_dice."
    )


@torch.no_grad()
def pixel_accuracy(
    logits,
    targets,
    ignore_index=IGNORE_INDEX,
):
    """
    Compute pixel accuracy.

    Args:
        logits:  [B, C, H, W]
        targets: [B, H, W]
    """

    preds = torch.argmax(logits, dim=1)

    valid_mask = targets != ignore_index

    correct = (preds == targets) & valid_mask
    total = valid_mask.sum()

    if total == 0:
        return 0.0

    acc = correct.sum().float() / total.float()

    return acc.item()


@torch.no_grad()
def mean_iou(
    logits,
    targets,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """
    Compute mean IoU for semantic segmentation.

    Args:
        logits:  [B, C, H, W]
        targets: [B, H, W]

    Returns:
        miou: float
        class_ious: list, length = num_classes
    """

    preds = torch.argmax(logits, dim=1)

    valid_mask = targets != ignore_index

    class_ious = []

    for cls in range(num_classes):
        pred_cls = (preds == cls) & valid_mask
        target_cls = (targets == cls) & valid_mask

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        if union == 0:
            class_ious.append(float("nan"))
        else:
            iou = intersection / union
            class_ious.append(iou.item())

    valid_ious = [
        iou for iou in class_ious
        if not torch.isnan(torch.tensor(iou))
    ]

    if len(valid_ious) == 0:
        miou = 0.0
    else:
        miou = sum(valid_ious) / len(valid_ious)

    return miou, class_ious


@torch.no_grad()
def confusion_matrix(
    logits,
    targets,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """
    Compute confusion matrix for semantic segmentation.

    Returns:
        hist: Tensor, shape [num_classes, num_classes]

    hist[i, j] means:
        ground truth class i predicted as class j.
    """

    preds = torch.argmax(logits, dim=1)

    preds = preds.view(-1)
    targets = targets.view(-1)

    valid_mask = targets != ignore_index

    preds = preds[valid_mask]
    targets = targets[valid_mask]

    hist = torch.bincount(
        num_classes * targets + preds,
        minlength=num_classes ** 2,
    )

    hist = hist.reshape(num_classes, num_classes)

    return hist


@torch.no_grad()
def mean_iou_from_confusion_matrix(hist):
    """
    Compute mIoU from confusion matrix.

    Args:
        hist: [num_classes, num_classes]

    Returns:
        miou: float
        class_ious: Tensor
    """

    hist = hist.float()

    intersection = torch.diag(hist)
    ground_truth = hist.sum(dim=1)
    prediction = hist.sum(dim=0)

    union = ground_truth + prediction - intersection

    iou = intersection / torch.clamp(union, min=1.0)

    valid = union > 0

    if valid.sum() == 0:
        return 0.0, iou

    miou = iou[valid].mean().item()

    return miou, iou


if __name__ == "__main__":
    logits = torch.randn(2, 8, 256, 256)
    targets = torch.randint(0, 8, (2, 256, 256))

    # Simulate some ignored pixels
    targets[:, :10, :10] = 255

    for loss_type in ["ce", "dice", "ce_dice"]:
        criterion = build_loss(loss_type)
        loss = criterion(logits, targets)
        print(f"{loss_type} loss:", loss.item())

    acc = pixel_accuracy(logits, targets)
    miou, class_ious = mean_iou(logits, targets)

    print("Pixel Acc:", acc)
    print("mIoU:", miou)
    print("Class IoUs:", class_ious)

    hist = confusion_matrix(logits, targets)
    miou2, class_ious2 = mean_iou_from_confusion_matrix(hist)

    print("mIoU from confusion matrix:", miou2)
    print("Class IoUs from confusion matrix:", class_ious2)