import importlib
import unittest


class TestRunModule(unittest.TestCase):
    """Tests for importing the run.py entrypoint module."""

    def test_when_run_module_is_imported_then_it_loads_without_error(self) -> None:
        # Arrange
        module_name = "run"

        # Act
        module = importlib.import_module(module_name)

        # Assert
        self.assertIsNotNone(module)

    def test_when_run_module_is_imported_then_main_is_callable(self) -> None:
        # Arrange
        module_name = "run"

        # Act
        module = importlib.import_module(module_name)

        # Assert
        self.assertTrue(callable(getattr(module, "main", None)))


if __name__ == "__main__":
    unittest.main()
