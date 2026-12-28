import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from fashion_search.models.encoder import FashionEncoder, extract_embeddings


class TestFashionEncoder(unittest.TestCase):
    def test_when_no_embedding_dim_is_set_then_output_is_512_normalized(self) -> None:
        # Arrange
        model = FashionEncoder(pretrained=False)
        model.eval()
        images = torch.randn(2, 3, 224, 224)

        # Act
        with torch.no_grad():
            embeddings = model(images)

        # Assert
        self.assertEqual(model.output_dim, 512)
        self.assertEqual(tuple(embeddings.shape), (2, 512))
        norms = torch.norm(embeddings, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones(2), atol=1e-5))

    def test_when_embedding_dim_is_set_then_projection_head_matches_dim(self) -> None:
        # Arrange
        model = FashionEncoder(pretrained=False, embedding_dim=128)
        model.eval()
        images = torch.randn(2, 3, 224, 224)

        # Act
        with torch.no_grad():
            embeddings = model(images)

        # Assert
        self.assertEqual(model.output_dim, 128)
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        norms = torch.norm(embeddings, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones(2), atol=1e-5))

    def test_when_extract_embeddings_runs_then_it_collects_all_batches(self) -> None:
        # Arrange
        model = FashionEncoder(pretrained=False, embedding_dim=64)
        dataset = TensorDataset(
            torch.randn(5, 3, 64, 64),
            torch.tensor([0, 1, 2, 1, 0]),
        )
        loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
            dataset,  # type: ignore[arg-type]
            batch_size=2,
            shuffle=False,
        )

        # Act
        embeddings, labels = extract_embeddings(model, loader, torch.device("cpu"))

        # Assert
        self.assertEqual(tuple(embeddings.shape), (5, 64))
        self.assertEqual(labels.tolist(), [0, 1, 2, 1, 0])


if __name__ == "__main__":
    unittest.main()
