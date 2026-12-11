"""DirectML 可选开关的离线单测（不依赖真实显卡/DLL）。"""

import os
import unittest
from unittest.mock import patch

from maapetit.agent import ort_ctypes


class TestDmlGating(unittest.TestCase):
    def test_dml_disabled_by_default(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": ""}):
            os.environ.pop("MAAPETIT_ORT_DML", None)
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_dml_enabled_by_env(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": "1"}):
            self.assertTrue(ort_ctypes._dml_enabled())

    def test_dml_explicit_disable(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": "0"}):
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_device_candidates_default_zero_first(self):
        with patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": ""}):
            os.environ.pop("MAAPETIT_DML_DEVICE", None)
            cands = ort_ctypes._dml_device_candidates()
        self.assertEqual(cands[0], 0)
        self.assertEqual(len(cands), len(set(cands)))

    def test_device_candidates_respects_env(self):
        with patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": "2"}):
            cands = ort_ctypes._dml_device_candidates()
        self.assertEqual(cands[0], 2)

    def test_device_candidates_excludes_software_fallback_when_dxgi_succeeds(self):
        with (
            patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": ""}),
            patch.object(ort_ctypes, "_dxgi_hardware_adapters", return_value=[0]),
        ):
            os.environ.pop("MAAPETIT_DML_DEVICE", None)
            self.assertEqual(ort_ctypes._dml_device_candidates(), [0])


if __name__ == "__main__":
    unittest.main()
