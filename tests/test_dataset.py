import os
import tempfile
import unittest

import pandas as pd
import torch
from PIL import Image

from fashion_search.data.dataset import FashionDataset, get_transforms


class TestFashionDataset(unittest.TestCase):
    def test_when_grayscale_image_is_loaded_then_it_returns_rgb_tensor(self) -> None:
        # Arrange
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, "gray.jpg")
            csv_path = os.path.join(tmp_dir, "samples.csv")
            Image.new("L", (60, 80), color=128).save(img_path)
            pd.DataFrame({"image_path": [img_path], "label": [5]}).to_csv(
                csv_path, index=False
            )
            dataset = FashionDataset(csv_path)

            # Act
            tensor, label = dataset[0]

            # Assert
            self.assertIsInstance(tensor, torch.Tensor)
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertEqual(label, 5)

    def test_when_train_transforms_are_applied_then_output_matches_image_size(
        self,
    ) -> None:
        # Arrange
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, "rgb.jpg")
            csv_path = os.path.join(tmp_dir, "samples.csv")
            Image.new("RGB", (60, 80), color=(100, 150, 200)).save(img_path)
            pd.DataFrame({"image_path": [img_path], "label": [2]}).to_csv(
                csv_path, index=False
            )
            transform = get_transforms(is_train=True, image_size=128)
            dataset = FashionDataset(csv_path, transform=transform)

            # Act
            tensor, label = dataset[0]

            # Assert
            self.assertEqual(tuple(tensor.shape), (3, 128, 128))
            self.assertEqual(label, 2)

    def test_when_dataset_len_is_called_then_it_matches_number_of_rows(self) -> None:
        # Arrange
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, "item.jpg")
            csv_path = os.path.join(tmp_dir, "samples.csv")
            Image.new("RGB", (60, 80)).save(img_path)
            pd.DataFrame(
                {"image_path": [img_path, img_path, img_path], "label": [0, 1, 2]}
            ).to_csv(csv_path, index=False)
            dataset = FashionDataset(csv_path)

            # Act
            length = len(dataset)

            # Assert
            self.assertEqual(length, 3)


if __name__ == "__main__":
    unittest.main()
