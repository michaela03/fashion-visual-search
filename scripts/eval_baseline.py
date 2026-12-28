import torch
from torch.utils.data import DataLoader

from fashion_search.data import FashionDataset, get_transforms
from fashion_search.models import FashionEncoder, extract_embeddings
from fashion_search.utils import compute_recall_at_k

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

val_dataset = FashionDataset(
    "DATA/processed/val.csv",
    transform=get_transforms(is_train=False),
)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

model = FashionEncoder(pretrained=True).to(device)
embeddings, labels = extract_embeddings(model, val_loader, device)
metrics = compute_recall_at_k(embeddings, labels, k_values=(1, 5, 10))

print("\nBaseline (Pretrained ResNet18) on val.csv:")
for name, value in metrics.items():
    print(f"  {name}: {value:.4f}")
