"""Tests the model download with local files instead of the network."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import get_model
from get_model import get

GOOD = b"weights" * 1000


class GetModel(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source, self.folder = Path(temporary.name) / "source", Path(temporary.name) / "models"
        self.source.mkdir()

    def get(self, served, verify=False):
        if served is not None:
            (self.source / "file").write_bytes(served)
        expected = hashlib.sha256(GOOD).hexdigest()
        return get("file", self.source.as_uri() + "/", self.folder, expected, verify)

    def files(self):
        return [path.name for path in self.folder.iterdir()]

    def test_good_download(self):
        self.assertIsNone(self.get(GOOD))
        self.assertEqual((self.folder / "file").read_bytes(), GOOD)
        self.assertEqual(self.files(), ["file"])

    def test_damaged_download_leaves_nothing(self):
        flipped = bytes([GOOD[0] ^ 1]) + GOOD[1:]
        for damaged in (flipped, GOOD[:-1], GOOD + b"x", b""):
            self.assertIn("damaged", self.get(damaged))
            self.assertEqual(self.files(), [])

    def test_missing_download_leaves_nothing(self):
        self.assertIn("cannot download", self.get(None))
        self.assertEqual(self.files(), [])

    def test_two_downloads_at_once(self):
        real, calls = get_model.checksum, []

        def slow_checksum(path):
            result = real(path)
            calls.append(path)
            if len(calls) == 1:  # A second download runs before the first can rename its file.
                self.assertIsNone(self.get(GOOD))
            return result

        with mock.patch.object(get_model, "checksum", slow_checksum):
            self.assertIsNone(self.get(GOOD))
        self.assertNotEqual(calls[0], calls[1])
        self.assertEqual((self.folder / "file").read_bytes(), GOOD)
        self.assertEqual(self.files(), ["file"])

    def test_later_damage_is_found_only_by_verify(self):
        self.get(GOOD)
        (self.folder / "file").write_bytes(b"later damage")
        self.assertIsNone(self.get(GOOD))
        self.assertIn("damaged", self.get(GOOD, verify=True))


if __name__ == "__main__":
    unittest.main()
