from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import Sampler


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class SquareRootClassAwareSampler(Sampler[list[int]]):
    def __init__(
        self,
        labels: list[int],
        num_classes_per_batch: int,
        samples_per_class: int,
        num_batches: int,
        seed: int | None = None,
    ) -> None:
        class_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            class_to_indices[int(label)].append(idx)

        if num_classes_per_batch > len(class_to_indices):
            raise ValueError(
                "num_classes_per_batch cannot exceed the number of unique classes."
            )

        self.class_to_indices = dict(class_to_indices)
        self.classes = sorted(self.class_to_indices.keys())
        self.num_classes_per_batch = num_classes_per_batch
        self.samples_per_class = samples_per_class
        self.num_batches = num_batches
        self.rng = np.random.default_rng(seed)

        counts = np.array(
            [len(self.class_to_indices[cls]) for cls in self.classes],
            dtype=np.float64,
        )
        probs = np.sqrt(counts)
        self.class_probs = probs / probs.sum()

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            chosen_classes = self.rng.choice(
                self.classes,
                size=self.num_classes_per_batch,
                replace=False,
                p=self.class_probs,
            )
            batch: list[int] = []
            for cls in chosen_classes:
                indices = self.class_to_indices[int(cls)]
                replace = len(indices) < self.samples_per_class
                chosen_indices = self.rng.choice(
                    indices,
                    size=self.samples_per_class,
                    replace=replace,
                )
                batch.extend(int(i) for i in chosen_indices)
            yield batch

    def __len__(self) -> int:
        return self.num_batches
