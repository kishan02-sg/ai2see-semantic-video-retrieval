import unittest

import numpy as np
from PIL import Image

from views import PADDING_RGB, center_crop_box, letterbox, max_over_views, tile_boxes


class ViewTests(unittest.TestCase):
    def test_letterbox_retains_edge_evidence_cut_by_center_crop(self):
        wide = Image.new("RGB", (8, 4), "white")
        wide.putpixel((0, 1), (255, 0, 0))
        wide.putpixel((7, 2), (0, 0, 255))
        self.assertEqual(center_crop_box(8, 4, 8), (2, 0, 6, 4))

        result = letterbox(wide, 8)
        self.assertEqual(result.size, (8, 8))
        self.assertEqual(result.getpixel((0, 3)), (255, 0, 0))
        self.assertEqual(result.getpixel((7, 4)), (0, 0, 255))
        self.assertEqual(result.getpixel((0, 1)), PADDING_RGB)
        self.assertEqual(result.getpixel((7, 6)), PADDING_RGB)

    def test_tile_boxes_cover_all_corners_with_twenty_percent_overlap(self):
        self.assertEqual(
            tile_boxes(180, 90),
            ((0, 0, 100, 50), (80, 0, 180, 50), (0, 40, 100, 90), (80, 40, 180, 90)),
        )

    def test_maximum_returns_one_score_per_frame_and_the_first_view_on_ties(self):
        scores, winners = max_over_views(np.asarray([[-0.4, -0.2, -0.6], [0.8, 0.8, 0.1]]))
        np.testing.assert_array_equal(scores, [-0.2, 0.8])
        np.testing.assert_array_equal(winners, [1, 0])


if __name__ == "__main__":
    unittest.main()
