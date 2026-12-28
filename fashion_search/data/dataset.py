from collections.abc import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(is_train: bool = False, image_size: int = 224) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FashionDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        csv_path: str,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        df = pd.read_csv(csv_path)
        self.image_paths: list[str] = df["image_path"].tolist()
        self.labels: list[int] = df["label"].astype(int).tolist()
        self.transform = (
            transform if transform is not None else get_transforms(is_train=False)
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.image_paths[idx]) as img:
            rgb_img = img.convert("RGB")
            image_tensor = self.transform(rgb_img)
        return image_tensor, self.labels[idx]
