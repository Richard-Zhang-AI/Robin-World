from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.verify_gates_1_to_3 import validate_reference


class ReferenceValidationTest(unittest.TestCase):
    def test_unrequested(self):
        self.assertFalse(validate_reference(None, None))

    def test_incomplete(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.pt"
            path.touch()
            missing = Path(tmp) / "hidden.pt"
            for args in ((path, None), (None, path)):
                with self.assertRaises(ValueError):
                    validate_reference(*args)
            with self.assertRaises(FileNotFoundError):
                validate_reference(missing, path)
            missing.touch()
            self.assertTrue(validate_reference(missing, path))
