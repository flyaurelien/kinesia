"""Cleaning SAM 3.1 masklets before they become people: glitches, hand-overs, spectators."""

import unittest

import numpy as np

from kinesia.scene import build
from kinesia.scene.keypoints import FEET, LEFT_HIP, LEFT_SHOULDER, NECK, RIGHT_HIP, RIGHT_SHOULDER

RATE = 25.0
FOCAL, CX, CY = 1500.0, 960.0, 540.0


def masklet(positions: np.ndarray, track: int = 0, first: int = 0) -> tuple[dict, np.ndarray]:
    """Rows of one masklet whose pelvis follows ``positions`` (camera coordinates, metres)."""
    n = len(positions)
    points = np.zeros((n, 70, 3))
    points[:, LEFT_HIP] = positions + [-0.1, 0, 0]
    points[:, RIGHT_HIP] = positions + [0.1, 0, 0]
    kp2d = np.zeros((n, 70, 2))
    for joint in (LEFT_HIP, RIGHT_HIP):
        kp2d[:, joint, 0] = CX + FOCAL * points[:, joint, 0] / points[:, joint, 2]
        kp2d[:, joint, 1] = CY + FOCAL * points[:, joint, 1] / points[:, joint, 2]
    height = FOCAL * 1.75 / positions[:, 2]
    x = CX + FOCAL * positions[:, 0] / positions[:, 2]
    box = np.column_stack([x - 0.2 * height, CY - 0.5 * height, x + 0.2 * height, CY + 0.5 * height])
    rows = {"track": np.full(n, track), "frame": np.arange(first, first + n), "kp2d": kp2d, "box": box}
    return rows, points


def walk(n: int, speed: float, depth: float = 15.0) -> np.ndarray:
    """Walking sideways at ``speed`` m/s, ``depth`` metres from the camera."""
    t = np.arange(n) / RATE
    return np.column_stack([speed * t - 3.0, np.full(n, 0.5), np.full(n, depth)])


class PiecesTest(unittest.TestCase):
    def test_a_box_that_shrinks_for_a_moment_is_a_partial_view(self):
        rows, points = masklet(walk(80, speed=1.0))
        box = rows["box"]
        hidden = slice(40, 46)  # someone in front: only the head and shoulders show
        box[hidden, 3] = box[hidden, 1] + 0.25 * (box[hidden, 3] - box[hidden, 1])
        crouch = slice(60, 70)  # bending down: shorter but wider
        box[crouch, 1] += 0.4 * (box[crouch, 3] - box[crouch, 1])
        box[crouch, 2] += 0.3 * (box[crouch, 2] - box[crouch, 0])
        partial = build._partial_views(rows, np.zeros(80, dtype=np.int64), RATE)
        self.assertEqual(np.flatnonzero(partial).tolist(), list(range(40, 46)))

    def test_a_sprinter_is_one_piece(self):
        rows, points = masklet(walk(80, speed=9.0))
        piece = build._pieces(rows, points, RATE)
        self.assertEqual(set(piece.tolist()), {0})

    def test_a_ballooning_mask_is_a_glitch_not_a_cut(self):
        positions = walk(80, speed=2.0)
        positions[40:42, 2] += 8.0  # the mask swallowed a neighbour for two frames
        rows, points = masklet(positions)
        piece = build._pieces(rows, points, RATE)
        self.assertEqual(piece[40:42].tolist(), [-1, -1])
        self.assertEqual(set(piece[piece >= 0].tolist()), {0})

    def test_a_hand_over_to_someone_far_behind_is_cut(self):
        positions = walk(100, speed=1.0, depth=20.0)
        positions[50:, 2] = 40.0  # now a spectator in the stands
        rows, points = masklet(positions)
        piece = build._pieces(rows, points, RATE)
        self.assertEqual(len(set(piece.tolist())), 2)
        self.assertTrue(np.all(piece[:48] == piece[0]) and np.all(piece[52:] == piece[-1]))

    def test_a_hand_over_to_a_neighbour_is_cut(self):
        positions = walk(100, speed=1.0)
        positions[50:, 0] += 4.0  # a player four metres to the side, same distance
        rows, points = masklet(positions)
        piece = build._pieces(rows, points, RATE)
        self.assertEqual(len(set(piece.tolist())), 2)

    def test_masklets_get_distinct_pieces(self):
        a, pa = masklet(walk(30, speed=1.0), track=3)
        b, pb = masklet(walk(30, speed=1.0, depth=12.0), track=8)
        rows = {key: np.concatenate([a[key], b[key]]) for key in a}
        piece = build._pieces(rows, np.concatenate([pa, pb]), RATE)
        self.assertEqual(len(set(piece[:30].tolist())), 1)
        self.assertEqual(len(set(piece[30:].tolist())), 1)
        self.assertNotEqual(piece[0], piece[30])


class FirstPeopleTest(unittest.TestCase):
    def test_who_walks_in_later_is_left_out(self):
        class Person:
            def __init__(self, first):
                self.frames = np.arange(first, first + 50)

        people = [(Person(first), first) for first in (12, 20, 26, 90)]  # 25 fps: 0.32 s, 0.56 s, 3.1 s after the first
        kept = [index for _, index in build._first_people(people, 25.0)]
        self.assertEqual(kept, [12, 20])


class RaisedFeetTest(unittest.TestCase):
    def test_someone_off_the_floor_takes_the_others_depth(self):
        class Person:
            def __init__(self, k):
                self.depth = np.full(10, k)

        people = [(Person(1.42), None), (Person(1.01), None), (Person(1.05), None)]
        self.assertAlmostEqual(build._scene_depth(people, [0]), 1.03)
        self.assertEqual(build._scene_depth(people[:1], [0]), 1.0)  # alone: SAM 3D Body's own depth


class WideBoxTest(unittest.TestCase):
    def test_a_banner_is_left_out_and_a_push_up_is_kept(self):
        rows = {"box": np.array([[0.0, 0.0, 400.0, 100.0], [0.0, 0.0, 400.0, 100.0], [0.0, 0.0, 100.0, 200.0]]),
                "kp2d": np.zeros((3, 70, 2))}  # fmt: skip
        rows["kp2d"][0, :, 0] = np.linspace(150.0, 250.0, 70)  # one upright figure in a wide mask
        rows["kp2d"][1, :, 0] = np.linspace(10.0, 390.0, 70)  # a body stretched along the floor
        rows["kp2d"][2, :, 0] = np.linspace(40.0, 60.0, 70)  # upright, in an upright box
        self.assertEqual(build._not_a_body(rows).tolist(), [True, False, False])


class FloorTest(unittest.TestCase):
    def test_someone_off_the_floor_is_left_out_and_gaps_are_filled(self):
        n = 40
        rows = {"frame": np.concatenate([np.arange(n), np.arange(n)])}
        piece = np.repeat([0, 1], n)
        depth = np.concatenate([np.linspace(0.9, 1.1, n), np.full(n, 1.7)])
        reachable = np.ones(2 * n, dtype=bool)
        reachable[5:8] = False  # piece 0: feet hidden for three frames
        reachable[n : n + 30] = False  # piece 1: in the stands
        depth[5:8] = 1.7
        cut = np.zeros(2 * n, dtype=bool)
        keep = build._keep_on_floor(rows, piece, depth, reachable, cut)
        self.assertTrue(keep[:n].all())
        self.assertFalse(keep[n:].any())
        np.testing.assert_allclose(depth[5:8], np.linspace(0.9, 1.1, n)[5:8], atol=1e-9)

    def test_nobody_is_left_out_when_nobody_reaches_the_floor(self):
        n = 40
        rows = {"frame": np.arange(n)}
        piece = np.zeros(n, dtype=int)
        depth = np.full(n, 1.7)
        reachable = np.zeros(n, dtype=bool)
        reachable[:5] = True  # alone, sitting most of the clip
        depth[:5] = 1.0
        cut = np.zeros(n, dtype=bool)
        self.assertTrue(build._keep_on_floor(rows, piece, depth, reachable, cut).all())
        np.testing.assert_allclose(depth, 1.0)  # unreachable frames take the reachable ones' factor

    def test_one_glimpse_of_feet_at_the_edge_does_not_put_someone_off_the_floor(self):
        n = 16
        rows = {"frame": np.arange(n)}
        piece = np.zeros(n, dtype=int)
        depth = np.ones(n)
        reachable = np.ones(n, dtype=bool)
        cut = np.ones(n, dtype=bool)  # feet below the picture...
        cut[3], reachable[3] = False, False  # ...but once, and that frame misses the floor
        self.assertTrue(build._keep_on_floor(rows, piece, depth, reachable, cut).all())


class PicturesTest(unittest.TestCase):
    def still_figure(self, track: int, frames: int, sway: float, rng: np.random.Generator) -> dict:
        """A 300 px tall figure whose joints wobble by ``sway`` pixels (detection noise or a living body)."""
        kp2d = rng.uniform(800, 1100, (1, 70, 2)) + rng.normal(0, sway, (frames, 70, 2))
        box = np.tile([850.0, 400.0, 1000.0, 700.0], (frames, 1))
        return {"track": np.full(frames, track), "frame": np.arange(frames), "kp2d": kp2d, "box": box}

    def test_only_figures_that_hold_their_pose_for_seconds_are_candidates(self):
        rng = np.random.default_rng(3)
        figures = [
            self.still_figure(0, 200, sway=1.5, rng=rng),  # a mural: the pose estimate barely jitters
            self.still_figure(1, 200, sway=15.0, rng=rng),  # someone standing: sways by about 5% of their height
            self.still_figure(2, 50, sway=1.5, rng=rng),  # someone frozen for two seconds only
        ]
        rows = {key: np.concatenate([f[key] for f in figures]) for key in figures[0]}
        self.assertEqual(build._still_poses(rows, RATE), [0])

    def test_a_still_bystander_is_kept_because_their_pixels_change(self):
        rng = np.random.default_rng(4)
        rows = {key: np.concatenate([f[key] for f in (self.still_figure(0, 100, 1.5, rng), self.still_figure(1, 100, 1.5, rng))])
                for key in ("track", "frame", "kp2d", "box")}
        rows["box"][100:] += [-400, 0, -400, 0]  # the bystander stands elsewhere in the picture
        wall = rng.uniform(0, 255, (1080, 1920)).astype(np.float32)

        def frames():
            for number in range(100):
                image = wall + rng.normal(0, 1.0, wall.shape)  # sensor noise everywhere
                image[400:700, 450:600] = rng.uniform(0, 255, (300, 150))  # a living body: its pixels keep changing
                if 40 <= number < 46:
                    image[400:700, 850:1000] = 0  # someone walks in front of the mural
                yield number, image

        self.assertEqual(build._unchanging(frames(), rows, [0, 1]), [0])

    def test_a_still_person_in_a_noiseless_video_is_kept(self):
        # A rendered (or very clean) video: the scenery does not change at all,
        # and a person who barely moves changes their pixels by a few levels
        # only, less than a living body does under a real camera's noise.
        rng = np.random.default_rng(5)
        rows = self.still_figure(0, 100, 1.5, rng)
        wall = rng.uniform(0, 255, (1080, 1920)).astype(np.float32)

        def frames():
            for number in range(100):
                image = wall.copy()
                image[400:700, 850:1000] += rng.normal(0, 5.0, (300, 150))  # small movements of a still body
                yield number, image

        self.assertEqual(build._unchanging(frames(), rows, [0]), [])


class FloorFitTest(unittest.TestCase):
    @staticmethod
    def standing(n: int, rng) -> np.ndarray:
        """Keypoints of people standing on a floor 1.5 m below the camera."""
        points = np.zeros((n, 70, 3))
        where = np.column_stack([rng.uniform(-2, 2, n), np.full(n, 1.5), rng.uniform(4, 9, n)])
        points[:] = where[:, None, :]
        points[:, LEFT_HIP] += [-0.1, -0.9, 0]
        points[:, RIGHT_HIP] += [0.1, -0.9, 0]
        points[:, NECK] += [0, -1.45, 0]
        return points

    def test_the_floor_is_measured_on_the_feet_in_the_picture(self):
        points = self.standing(200, np.random.default_rng(0))
        cut = np.zeros(200, dtype=bool)
        cut[:150] = True
        plane, measured, _ = build._floor(points, cut)
        self.assertTrue(measured)
        self.assertAlmostEqual(plane.offset, 1.5, delta=0.05)

    def test_feet_out_of_the_picture_give_a_guessed_floor_instead_of_an_error(self):
        points = self.standing(200, np.random.default_rng(1))
        cut = np.ones(200, dtype=bool)
        cut[:2] = False  # too few feet in the picture to measure anything
        plane, measured, _ = build._floor(points, cut)
        self.assertFalse(measured)
        self.assertAlmostEqual(plane.offset, 1.5, delta=0.05)

    def test_someone_lying_at_one_spot_gives_the_floor_not_a_wall(self):
        # One person, 2.5 m from a camera pitched 12 degrees down, 1.2 m above
        # the floor: lying across the picture, raising their legs, three
        # frames out of four; standing at the same spot otherwise. Their depth
        # errs by up to 30% along the camera rays, so their lowest points also
        # fit a plane through the camera that holds the rays.
        rng = np.random.default_rng(2)
        n = 400
        lying = np.arange(n) % 4 != 0
        points = np.zeros((n, 70, 3))
        spot = np.array([0.1, 1.2, 2.5])  # on the floor, camera y pointing down
        raise_legs = rng.uniform(0.0, np.deg2rad(80), n)
        for t in range(n):
            if lying[t]:  # body along x, back on the floor, legs raised towards -y
                back = spot + [0.0, -0.05, 0.0]
                points[t, [LEFT_HIP, RIGHT_HIP]] = back + [0.0, 0.0, -0.1], back + [0.0, 0.0, 0.1]
                points[t, [LEFT_SHOULDER, RIGHT_SHOULDER, NECK]] = back + [-0.5, 0.0, 0.0]
                points[t, list(FEET)] = back + 0.9 * np.array([np.cos(raise_legs[t]), -np.sin(raise_legs[t]), 0.0])
            else:
                points[t, list(FEET)] = spot
                points[t, [LEFT_HIP, RIGHT_HIP]] = spot + [0.0, -0.9, 0.0]
                points[t, NECK] = spot + [0.0, -1.45, 0.0]
        points *= rng.uniform(0.7, 1.3, n)[:, None, None]  # depth error along the rays
        pitch = np.deg2rad(12)
        turn = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
        points = points @ turn.T
        plane, measured, _ = build._floor(points, np.zeros(n, dtype=bool))
        self.assertTrue(measured)
        self.assertGreater(plane.normal @ (turn @ [0.0, -1.0, 0.0]), np.cos(np.deg2rad(10)))
        self.assertAlmostEqual(plane.offset, 1.2, delta=0.4)  # under the lowest points, whose depth errs


if __name__ == "__main__":
    unittest.main()
