import torch
import torch.nn.functional as F


def search_similar(
    query_embedding: torch.Tensor,
    catalog_embeddings: torch.Tensor,
    top_k: int = 6,
    mask: torch.Tensor | None = None,
) -> tuple[list[float], list[int]]:
    if query_embedding.ndim == 2:
        query = query_embedding.squeeze(0)
    else:
        query = query_embedding

    query = F.normalize(query.float(), p=2, dim=0)
    catalog = F.normalize(catalog_embeddings.float(), p=2, dim=1)
    scores = catalog @ query

    if mask is not None:
        valid_count = int(mask.sum().item())
        if valid_count == 0:
            return [], []
        scores = scores.masked_fill(~mask, float("-inf"))
        k = min(top_k, valid_count)
    else:
        k = min(top_k, len(catalog))

    top_scores, top_indices = torch.topk(scores, k=k)
    return top_scores.tolist(), top_indices.tolist()
