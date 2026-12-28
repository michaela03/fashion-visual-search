import torch
from torch.utils.data import DataLoader

from fashion_search.data import FashionDataset, get_transforms
from fashion_search.models import FashionEncoder, extract_embeddings

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

csv_path = "DATA/processed/val.csv"
output_path = "DATA/processed/baseline_embeddings.pt"

dataset = FashionDataset(csv_path, transform=get_transforms(is_train=False))
loader = DataLoader(dataset, batch_size=64, shuffle=False)

model = FashionEncoder(pretrained=True).to(device)
embeddings, labels = extract_embeddings(model, loader, device)

torch.save(
    {
        "embeddings": embeddings,
        "labels": labels,
        "csv_path": csv_path,
    },
    output_path,
)

print("Saved index:", output_path, "| shape:", tuple(embeddings.shape))
