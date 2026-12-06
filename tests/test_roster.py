import unittest

import numpy as np

from kinesia.inference import roster


class TilesTest(unittest.TestCase):
    def test_small_image_is_one_tile(self):
        self.assertEqual(roster.tiles(2000, 1500), [(0, 0, 2000, 1500)])

    def test_tiles_cover_and_overlap(self):
        boxes = roster.tiles(1920, 1080, 600)
        self.assertEqual(min(b[0] for b in boxes), 0)
        self.assertEqual(max(b[2] for b in boxes), 1920)
        self.assertEqual(max(b[3] for b in boxes), 1080)
        self.assertTrue(all(b[2] - b[0] <= 600 + 1 and b[3] - b[1] <= 600 + 1 for b in boxes))
        xs = sorted({(b[0], b[2]) for b in boxes})
        self.assertTrue(all(a[1] > b[0] for a, b in zip(xs, xs[1:])))  # neighbours share pixels


class RosterTest(unittest.TestCase):
    def test_more_people_than_any_cap_and_one_absence(self):
        stack = [[10, 30 * k, 30, 30 * k + 20] for k in range(250)]
        tracker = roster.Roster()
        names = [tracker.step([b for k, b in enumerate(stack) if k != 7 or not 10 <= f < 40]) for f in range(60)]
        self.assertEqual(len(set(names[0])), 250)
        self.assertEqual(len(names[20]), 249)
        # absent longer than PATIENCE frames: back under a new masklet, everyone else unchanged
        self.assertEqual(set(names[59]) - set(names[0]), {250})

    def test_two_people_crossing_under_one_mask_keep_their_masklets(self):
        frames = [[[x, 0, x + 20, 40], [200 - x, 0, 220 - x, 40]] for x in range(0, 90, 10)]
        frames += [[[90, 0, 130, 40]]] * 3
        frames += [[[200 - x, 0, 220 - x, 40], [x, 0, x + 20, 40]] for x in range(120, 200, 10)]
        tracker = roster.Roster()
        names = [tracker.step(boxes) for boxes in frames]
        self.assertEqual(names[0], [0, 1])
        self.assertEqual(names[-1], [1, 0])


class KeepTest(unittest.TestCase):
    def detection(self, score, x0, y0, w, h):
        return roster._Detection(score, (x0, y0, x0 + w, y0 + h), np.ones((h, w), bool), [x0, y0, x0 + w, y0 + h])

    def test_copy_from_a_neighbouring_tile_is_dropped(self):
        best = self.detection(0.9, 100, 100, 20, 60)
        copy = self.detection(0.8, 102, 100, 18, 60)
        other = self.detection(0.7, 300, 100, 20, 60)
        weak = self.detection(0.3, 500, 100, 20, 60)
        tiny = self.detection(0.9, 700, 100, 4, 4)
        self.assertEqual(roster.keep([copy, other, best, weak, tiny]), [best, other])


if __name__ == "__main__":
    unittest.main()
