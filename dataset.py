# dataset.py
import os
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


CLASS_NAMES = [
    "sky",
    "tree",
    "road",
    "grass",
    "water",
    "building",
    "mountain",
    "foreground",
]

NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255


class StanfordBackgroundDataset(Dataset):
    """
    Stanford Background Dataset for semantic segmentation.

    Expected structure:

        root/
            images/
                0000047.jpg
                0000048.jpg
                ...
            labels/
                0000047.regions.txt
                0000047.surfaces.txt
                0000047.layers.txt
                0000048.regions.txt
                ...

    For Task 3, we use only *.regions.txt as semantic segmentation labels.

    Output:
        image: FloatTensor, shape [3, H, W]
        mask:  LongTensor,  shape [H, W]

    The mask values are:
        0: sky
        1: tree
        2: road
        3: grass
        4: water
        5: building
        6: mountain
        7: foreground object
        255: ignored / unknown
    """

    def __init__(
        self,
        root: str,
        ids: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (256, 256),
        image_dir_name: str = "images",
        label_dir_name: str = "labels",
        label_suffix: str = ".regions.txt",
        augment: bool = False,
        return_meta: bool = False,
    ):
        self.root = Path(root)
        self.image_dir = self.root / image_dir_name
        self.label_dir = self.root / label_dir_name
        self.image_size = image_size
        self.label_suffix = label_suffix
        self.augment = augment
        self.return_meta = return_meta

        if ids is None:
            self.ids = self._collect_ids()
        else:
            self.ids = ids

        if len(self.ids) == 0:
            raise RuntimeError(
                f"No valid image-label pairs found under:\n"
                f"image_dir={self.image_dir}\n"
                f"label_dir={self.label_dir}"
            )

    def _collect_ids(self) -> List[str]:
        image_exts = [".jpg", ".jpeg", ".png"]
        ids = []

        for image_path in sorted(self.image_dir.iterdir()):
            if image_path.suffix.lower() not in image_exts:
                continue

            image_id = image_path.stem
            label_path = self.label_dir / f"{image_id}{self.label_suffix}"

            if label_path.exists():
                ids.append(image_id)

        return ids

    def _find_image_path(self, image_id: str) -> Path:
        for ext in [".jpg", ".jpeg", ".png"]:
            path = self.image_dir / f"{image_id}{ext}"
            if path.exists():
                return path

        raise FileNotFoundError(f"Image file not found for id: {image_id}")

    def _load_mask(self, mask_path: Path) -> np.ndarray:
        mask = np.loadtxt(mask_path, dtype=np.int64)

        # 官网说明：negative number means unknown.
        # PyTorch CrossEntropyLoss 可以通过 ignore_index 忽略这些像素。
        mask[mask < 0] = IGNORE_INDEX

        # 防止异常标签影响训练
        invalid = (mask >= NUM_CLASSES) & (mask != IGNORE_INDEX)
        mask[invalid] = IGNORE_INDEX

        return mask

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = self.ids[index]

        image_path = self._find_image_path(image_id)
        mask_path = self.label_dir / f"{image_id}{self.label_suffix}"

        image = Image.open(image_path).convert("RGB")
        mask = self._load_mask(mask_path)

        mask = Image.fromarray(mask.astype(np.uint8), mode="L")

        # Resize image and mask.
        # 注意：mask 必须使用最近邻插值，不能用 bilinear。
        image = TF.resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
        )
        mask = TF.resize(
            mask,
            self.image_size,
            interpolation=InterpolationMode.NEAREST,
        )

        # Simple augmentation for train set.
        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

        image = TF.to_tensor(image)

        # ImageNet mean/std 只是常用归一化参数，不代表使用预训练权重。
        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        mask = torch.from_numpy(np.array(mask, dtype=np.int64)).long()

        if self.return_meta:
            meta: Dict[str, str] = {
                "id": image_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
            }
            return image, mask, meta

        return image, mask


def split_dataset_ids(
    root: str,
    image_dir_name: str = "images",
    label_dir_name: str = "labels",
    label_suffix: str = ".regions.txt",
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Collect valid sample ids and split into train / val / test sets.

    Default split:
        train : val : test = 8 : 1 : 1
    """

    root = Path(root)
    image_dir = root / image_dir_name
    label_dir = root / label_dir_name

    image_exts = [".jpg", ".jpeg", ".png"]
    ids = []

    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in image_exts:
            continue

        image_id = image_path.stem
        label_path = label_dir / f"{image_id}{label_suffix}"

        if label_path.exists():
            ids.append(image_id)

    if len(ids) == 0:
        raise RuntimeError("No valid image-label pairs found.")

    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be smaller than 1.0")

    random.seed(seed)
    random.shuffle(ids)

    total_size = len(ids)
    test_size = int(total_size * test_ratio)
    val_size = int(total_size * val_ratio)

    test_ids = ids[:test_size]
    val_ids = ids[test_size:test_size + val_size]
    train_ids = ids[test_size + val_size:]

    return train_ids, val_ids, test_ids


def build_datasets(
    root: str,
    image_size: Tuple[int, int] = (256, 256),
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    """
    Convenience function.

    Usage:
        train_dataset, val_dataset, test_dataset = build_datasets(
            root="data/iccv09Data",
            image_size=(256, 256),
            val_ratio=0.1,
            test_ratio=0.1,
        )
    """

    train_ids, val_ids, test_ids = split_dataset_ids(
        root=root,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    train_dataset = StanfordBackgroundDataset(
        root=root,
        ids=train_ids,
        image_size=image_size,
        augment=True,
    )

    val_dataset = StanfordBackgroundDataset(
        root=root,
        ids=val_ids,
        image_size=image_size,
        augment=False,
    )

    test_dataset = StanfordBackgroundDataset(
        root=root,
        ids=test_ids,
        image_size=image_size,
        augment=False,
    )

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":
    root = r"./iccv09Data"

    train_dataset, val_dataset, test_dataset = build_datasets(
        root=root,
        image_size=(256, 256),
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))
    print("Test samples:", len(test_dataset))

    image, mask = train_dataset[0]

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)
    print("Unique labels:", torch.unique(mask))