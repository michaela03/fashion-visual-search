import unittest

import torch

from fashion_search.utils.search import search_similar


class TestSearchSimilar(unittest.TestCase):
    def test_when_query_matches_catalog_then_most_similar_items_are_ranked_first(
        self,
    ) -> None:
        # Arrange
        catalog = torch.tensor(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [0.9, 0.4],
                [-1.0, 0.0],
            ]
        )
        query = torch.tensor([1.0, 0.0])

        # Act
        scores, indices = search_similar(query, catalog, top_k=2)

        # Assert
        self.assertEqual(indices, [1, 2])
        self.assertAlmostEqual(scores[0], 1.0, places=5)
        self.assertGreater(scores[0], scores[1])

    def test_when_query_is_2d_and_mask_is_applied_then_only_masked_items_return(
        self,
    ) -> None:
        # Arrange
        catalog = torch.tensor(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
            ]
        )
        query = torch.tensor([[1.0, 0.0]])
        mask = torch.tensor([False, True, True])

        # Act
        scores, indices = search_similar(query, catalog, top_k=5, mask=mask)

        # Assert
        self.assertEqual(indices, [1, 2])
        self.assertEqual(len(scores), 2)

    def test_when_mask_excludes_all_items_then_empty_lists_are_returned(self) -> None:
        # Arrange
        catalog = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        query = torch.tensor([1.0, 0.0])
        mask = torch.tensor([False, False])

        # Act
        scores, indices = search_similar(query, catalog, top_k=3, mask=mask)

        # Assert
        self.assertEqual(scores, [])
        self.assertEqual(indices, [])


if __name__ == "__main__":
    unittest.main()
