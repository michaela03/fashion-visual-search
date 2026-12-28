import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models


class FashionEncoder(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if embedding_dim is not None:
            self.projection: nn.Module = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, embedding_dim),
            )
            self.output_dim = embedding_dim
        else:
            self.projection = nn.Identity()
            self.output_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embeddings = self.projection(features)
        return F.normalize(embeddings, p=2, dim=1)


def extract_embeddings(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_embeddings: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            embeddings = model(images).cpu()
            all_embeddings.append(embeddings)
            all_labels.append(torch.as_tensor(labels, dtype=torch.long))

    return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)
