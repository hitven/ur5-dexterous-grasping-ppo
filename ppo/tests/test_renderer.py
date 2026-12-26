import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from render_checkpoint_eval import _rasterize_triangles
except Exception:
    _rasterize_triangles = None


@unittest.skipIf(_rasterize_triangles is None, "offline renderer dependencies unavailable")
class RasterizerTest(unittest.TestCase):
    def test_z_buffer_is_order_independent(self):
        far_tri = np.array([[[0.0, 0.0], [200.0, 0.0], [0.0, 200.0]]])
        near_tri = np.array([[[40.0, 40.0], [140.0, 40.0], [40.0, 140.0]]])
        points = np.concatenate([far_tri, near_tri], axis=0)
        depths = np.array(
            [[[10.0, 10.0, 11.0], [1.0, 1.0, 1.05]]], dtype=np.float64
        )[0]
        colors = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        for order in ((0, 1), (1, 0)):
            rgb = _rasterize_triangles(
                points[list(order)],
                depths[list(order)],
                colors[list(order)],
                200,
                200,
            )
            self.assertEqual(tuple(rgb[60, 60]), (0, 255, 0))
            self.assertEqual(tuple(rgb[10, 10]), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
