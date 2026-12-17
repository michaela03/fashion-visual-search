import io
import unittest
from contextlib import redirect_stdout

from fashion_search.main import main


class TestMain(unittest.TestCase):
    """Tests for fashion_search.main.main."""

    def test_when_main_is_called_then_it_prints_initialization_message(self) -> None:
        # Arrange
        buffer = io.StringIO()
        expected_output = "Fashion Visual Search initialized."

        # Act
        with redirect_stdout(buffer):
            main()

        # Assert
        self.assertEqual(buffer.getvalue().strip(), expected_output)


if __name__ == "__main__":
    unittest.main()
