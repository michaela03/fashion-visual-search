import unittest
from collections import Counter

import torch

from fashion_search.data.sampling import (
    SquareRootClassAwareSampler,
    compute_class_weights,
)


class TestComputeClassWeights(unittest.TestCase):
    def test_when_class_weights_are_computed_then_rare_classes_get_higher_weight(
        self,
    ) -> None:
        # Arrange
        labels = [0] * 100 + [1] * 4

        # Act
        weights = compute_class_weights(labels, num_classes=2)

        # Assert
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(tuple(weights.shape), (2,))
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=5)
        self.assertAlmostEqual((weights[1] / weights[0]).item(), 5.0, places=5)


class TestSquareRootClassAwareSampler(unittest.TestCase):
    def test_when_sampler_iterates_then_each_batch_has_p_classes_and_k_samples(
        self,
    ) -> None:
        # Arrange
        labels = [0] * 10 + [1] * 10 + [2] * 10 + [3] * 10
        sampler = SquareRootClassAwareSampler(
            labels=labels,
            num_classes_per_batch=3,
            samples_per_class=2,
            num_batches=5,
            seed=42,
        )

        # Act
        batches = list(sampler)

        # Assert
        self.assertEqual(len(sampler), 5)
        self.assertEqual(len(batches), 5)
        for batch in batches:
            self.assertEqual(len(batch), 6)
            class_counts = Counter(labels[idx] for idx in batch)
            self.assertEqual(len(class_counts), 3)
            self.assertTrue(all(count == 2 for count in class_counts.values()))

    def test_when_classes_are_imbalanced_then_probabilities_follow_square_root(
        self,
    ) -> None:
        # Arrange
        labels = [0] * 100 + [1] * 4 + [2] * 25

        # Act
        sampler = SquareRootClassAwareSampler(
            labels=labels,
            num_classes_per_batch=2,
            samples_per_class=2,
            num_batches=1,
            seed=42,
        )

        # Assert
        self.assertAlmostEqual(sampler.class_probs[0] / sampler.class_probs[1], 5.0)
        self.assertAlmostEqual(sampler.class_probs[2] / sampler.class_probs[1], 2.5)
        self.assertAlmostEqual(float(sampler.class_probs.sum()), 1.0, places=6)

    def test_when_class_has_fewer_samples_than_k_then_it_samples_with_replacement(
        self,
    ) -> None:
        # Arrange
        labels = [0, 0, 1, 1]
        sampler = SquareRootClassAwareSampler(
            labels=labels,
            num_classes_per_batch=2,
            samples_per_class=4,
            num_batches=2,
            seed=42,
        )

        # Act
        batches = list(sampler)

        # Assert
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(len(batch), 8)

    def test_when_p_exceeds_unique_classes_then_value_error_is_raised(self) -> None:
        # Arrange
        labels = [0, 0, 1, 1]

        # Act / Assert
        with self.assertRaises(ValueError):
            SquareRootClassAwareSampler(
                labels=labels,
                num_classes_per_batch=3,
                samples_per_class=2,
                num_batches=1,
            )


if __name__ == "__main__":
    unittest.main()
