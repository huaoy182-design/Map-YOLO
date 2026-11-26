"""使用内存中的字节验证下载和校验流程，测试过程中不访问网络。"""

import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_weights


class WeightTests(unittest.TestCase):
    def test_fallback_then_local_reuse(self):
        data = b"unit-test"
        with tempfile.TemporaryDirectory() as folder, patch.object(
            fetch_weights, "DIGEST", hashlib.sha256(data).hexdigest()
        ), patch("urllib.request.urlopen", side_effect=[OSError("offline"), io.BytesIO(data)]) as request:
            path = Path(folder) / "weights.pt"
            fetch_weights.fetch(path)
            fetch_weights.fetch(path)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(path.read_bytes(), data)

    def test_existing_mismatch_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            path.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                fetch_weights.fetch(path)
            self.assertEqual(path.read_bytes(), b"old")
