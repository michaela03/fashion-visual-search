import unittest

import torch

from fashion_search.utils.metrics import compute_recall_at_k


class TestComputeRecallAtK(unittest.TestCase):
    def test_when_same_class_embeddings_are_clustered_then_recall_is_one(self) -> None:
        # Arrange
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.01],
                [0.0, 1.0],
                [0.01, 0.99],
            ]
        )
        labels = [0, 0, 1, 1]

        # Act
        metrics = compute_recall_at_k(embeddings, labels, k_values=(1, 2))

        # Assert
        self.assertAlmostEqual(metrics["micro_recall@1"], 1.0, places=5)
        self.assertAlmostEqual(metrics["macro_recall@1"], 1.0, places=5)
        self.assertAlmostEqual(metrics["micro_recall@2"], 1.0, places=5)
        self.assertAlmostEqual(metrics["macro_recall@2"], 1.0, places=5)

    def test_when_rare_class_fails_then_macro_recall_is_lower_than_micro(self) -> None:
        # Arrange
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.01],
                [-1.0, 0.0],
                [-0.99, 0.01],
                [0.95, 0.1],
                [-0.95, 0.1],
            ]
        )
        labels = torch.tensor([0, 0, 0, 0, 1, 1])

        # Act
        metrics = compute_recall_at_k(embeddings, labels, k_values=(1,))

        # Assert
        self.assertAlmostEqual(metrics["micro_recall@1"], 4 / 6, places=5)
        self.assertAlmostEqual(metrics["macro_recall@1"], 0.5, places=5)

    def test_when_match_is_second_neighbor_then_recall_at_2_beats_recall_at_1(
        self,
    ) -> None:
        # Arrange
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.14],
                [0.90, 0.43],
                [-1.0, 0.0],
            ]
        )
        labels = [0, 1, 0, 1]

        # Act
        metrics = compute_recall_at_k(embeddings, labels, k_values=(1, 2))

        # Assert
        self.assertAlmostEqual(metrics["micro_recall@1"], 0.0, places=5)
        self.assertGreater(metrics["micro_recall@2"], metrics["micro_recall@1"])

    def test_when_k_reaches_dataset_size_then_value_error_is_raised(self) -> None:
        # Arrange
        embeddings = torch.randn(3, 4)
        labels = [0, 0, 1]

        # Act / Assert
        with self.assertRaises(ValueError):
            compute_recall_at_k(embeddings, labels, k_values=(1, 3))


if __name__ == "__main__":
    unittest.main()
