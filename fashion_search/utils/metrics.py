import torch
import torch.nn.functional as F


def compute_recall_at_k(
    embeddings: torch.Tensor,
    labels: list[int] | torch.Tensor,
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    num_samples = len(embeddings)
    max_k = max(k_values)
    if num_samples <= max_k:
        raise ValueError("Number of embeddings must be greater than max(k_values).")

    embeddings = F.normalize(embeddings.float(), p=2, dim=1)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long)

    similarity = embeddings @ embeddings.T
    similarity.fill_diagonal_(float("-inf"))
    _, top_indices = torch.topk(similarity, k=max_k, dim=1)
    top_labels = labels_tensor[top_indices]

    unique_classes = torch.unique(labels_tensor)
    results: dict[str, float] = {}

    for k in k_values:
        matches = top_labels[:, :k] == labels_tensor.unsqueeze(1)
        hits = matches.any(dim=1).float()

        micro_recall = hits.mean().item()
        class_recalls = []
        for cls in unique_classes:
            cls_hits = hits[labels_tensor == cls]
            class_recalls.append(cls_hits.mean().item())
        macro_recall = sum(class_recalls) / len(class_recalls)

        results[f"micro_recall@{k}"] = micro_recall
        results[f"macro_recall@{k}"] = macro_recall

    return results
