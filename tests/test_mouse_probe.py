import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mouse_probe import axis_delta


class AxisDeltaTests(unittest.TestCase):
    def test_maps_signed_counts_to_requested_axis(self):
        self.assertEqual(axis_delta("x", 8), (8, 0))
        self.assertEqual(axis_delta("y", -8), (0, -8))

    def test_rejects_unsupported_axis(self):
        with self.assertRaisesRegex(ValueError, "Unsupported axis"):
            axis_delta("z", 8)


if __name__ == "__main__":
    unittest.main()
