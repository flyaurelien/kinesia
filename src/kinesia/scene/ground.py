"""The shared floor, and putting every person's feet on it.

A single image cannot tell a small person nearby from a tall one far away, so
each monocular reconstruction carries its own depth error: some people float,
others sink. With many people on one flat pitch the floor itself is well
determined, though. Kinesia fits one plane through everybody's lowest foot
point over the whole clip (RANSAC, so airborne feet do not count), then moves
each person along their camera ray until their feet meet it. Scaling a person
about the camera centre keeps their image exactly where it was; only their
distance and size change.

The per-frame factor is smoothed with a running median over about a second and
a half, so a jump (feet legitimately above the floor for a fraction of a
second) does not pull the jumper down: their image rises and the body with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import filters
from .keypoints import FEET, LEFT_HIP, LEFT_SHOULDER, NECK, RIGHT_HIP, RIGHT_SHOULDER

MIN_SCALE, MAX_SCALE = 0.6, 1.7
# What rests on the floor: the feet, or the trunk of someone lying. Not the
# hands: when people bend, their estimate can dip below the feet.
RESTING = (*FEET, LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER)
UPRIGHT = np.deg2rad(45.0)  # a trunk this close to "up" belongs to someone standing or sitting
TOLERANCE = 0.12  # metres: how far from the floor a foot nearby may be found (fit_plane's threshold)
MIN_SPREAD = 0.25  # metres (std) the feet must cover across their main direction for the floor's tilt to be measured


@dataclass
class Plane:
    normal: np.ndarray  # unit, pointing from the floor towards the camera
    offset: float  # camera height above the floor (metres): normal . X + offset = 0 on the floor

    def height(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal + self.offset


NEAR = 5.0  # metres: up to here a foot's height on the floor is known to ``threshold``
FAR_FACTOR = 2.0  # beyond, the tolerance grows with distance, up to this many times


def fit_plane(points: np.ndarray, threshold: float = 0.12, iterations: int = 800, seed: int = 0) -> tuple[Plane, np.ndarray]:
    """Robust plane through ``points`` (M, 3); returns the plane and its inliers.

    A body's depth from one image errs in proportion to its distance, and so
    does the height of its feet: a fixed tolerance either drops every far
    foot or lets near ones tilt the plane. Beyond ``NEAR`` metres the
    tolerance grows with distance (capped, so a jump still stands out), and
    the final fit weighs each foot by how precisely it is known.
    Candidates are ranked by truncated squared error (MSAC).
    """
    rng = np.random.default_rng(seed)
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("not enough foot points to find the floor")
    tolerance = threshold * np.clip(np.linalg.norm(points, axis=1) / NEAR, 1.0, FAR_FACTOR)
    best_inliers, best_cost = None, np.inf
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        scaled = ((points - a) @ normal) / tolerance
        # MSAC: a plane is judged by how closely it fits, not only by how many
        # points it touches, so a tilted plane cannot win by grazing far jumps
        cost = float(np.minimum(scaled**2, 1.0).sum())
        if cost < best_cost:
            best_cost, best_inliers = cost, np.abs(scaled) < 1.0
    chosen = points[best_inliers]
    weight = 1.0 / tolerance[best_inliers] ** 2
    centroid = (chosen * weight[:, None]).sum(axis=0) / weight.sum()
    _, _, vt = np.linalg.svd((chosen - centroid) * np.sqrt(weight)[:, None])
    normal = vt[-1]
    offset = -float(centroid @ normal)
    if offset < 0:  # orient the normal towards the camera (origin)
        normal, offset = -normal, -offset
    return Plane(normal, offset), best_inliers


def lowest_foot(points_cam: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The lowest foot keypoint of each person-frame along ``down``: (N, 70, 3) -> (N, 3)."""
    feet = points_cam[:, FEET, :]
    depth = feet @ down
    pick = np.argmax(depth, axis=1)
    return feet[np.arange(len(feet)), pick]


def lowest_point(points_cam: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The lowest resting keypoint of each person-frame along ``down``: (N, 70, 3) -> (N, 3).

    For someone upright (standing, or seated on a chair) that is a foot. For
    someone whose trunk lies level it is whatever is lowest of the feet, hips
    and shoulders: lying with raised legs, the feet are not on the floor.
    """
    trunk = points_cam[:, NECK] - 0.5 * (points_cam[:, LEFT_HIP] + points_cam[:, RIGHT_HIP])
    upright = -(trunk @ down) > np.cos(UPRIGHT) * np.linalg.norm(trunk, axis=1)
    out = np.empty((len(points_cam), 3))
    for keys, rows in ((FEET, upright), (RESTING, ~upright)):
        body = points_cam[rows][:, keys, :]
        out[rows] = body[np.arange(len(body)), np.argmax(body @ down, axis=1)]
    return out


def find_floor(points_world: np.ndarray, sample: int = 20000, seed: int = 0, up: np.ndarray | None = None) -> Plane:
    """Fit the floor to foot keypoints (N, 70, 3), given in rotation-compensated camera coordinates.

    Camera images are close to level, so the first guess of "down" is image
    down (+y); the plane found with it gives a better "down" for a second pass.

    Feet that stay along one line (two people barely moving, one of them
    seated with raised feet) do not fix the floor's tilt. Then, when ``up`` is
    given (the direction people's trunks point, on average), the floor is
    square to it, under the lowest feet.
    """
    rng = np.random.default_rng(seed)
    down = np.array([0.0, 1.0, 0.0])
    plane = None
    for _ in range(2):
        lowest = lowest_foot(points_world, down)
        if len(lowest) > sample:
            lowest = lowest[rng.choice(len(lowest), sample, replace=False)]
        plane, inliers = fit_plane(lowest)
        down = -plane.normal
    assert plane is not None
    if up is not None:
        feet = lowest[inliers]
        centred = feet - feet.mean(axis=0)
        flat = centred - np.outer(centred @ plane.normal, plane.normal)
        _, spread, axes = np.linalg.svd(flat, full_matrices=False)
        if spread[1] / np.sqrt(len(flat)) < MIN_SPREAD:
            normal = up / np.linalg.norm(up)
            offset = -float(np.percentile(feet @ normal, 10))  # the lowest feet stand on it
            if offset < 0:
                normal, offset = -normal, -offset
            plane = Plane(normal, offset)
    return plane


def lowest_gathering(below: np.ndarray, distance: np.ndarray, iterations: int = 50) -> float:
    """Where the lowest points gather, ``below`` the camera along "up" (metres).

    Starts among the lowest tenth (raised feet do not count) and moves to the
    middle of the points around it, within the floor's tolerance (mean
    shift): the floor runs through the feet on it, not under all of them,
    whose depth errs as much up as down.
    """
    tolerance = TOLERANCE * np.clip(distance / NEAR, 1.0, FAR_FACTOR)
    centre = float(np.percentile(below, 90))
    for _ in range(iterations):
        near = np.abs(below - centre) < tolerance
        if not near.any():
            break
        moved = float(np.mean(below[near]))
        if abs(moved - centre) < 1e-4:
            break
        centre = moved
    return centre


def floor_factors(lowest_world: np.ndarray, plane: Plane) -> tuple[np.ndarray, np.ndarray]:
    """Per person-frame factor ``k`` that puts the lowest foot on the floor, and whether it is plausible.

    When no factor in ``[MIN_SCALE, MAX_SCALE]`` brings the feet to the floor
    (someone in the stands, on a stage, or a bad reconstruction), the frame is
    not *reachable*: its factor is clipped and should not be trusted.
    """
    along = lowest_world @ plane.normal
    with np.errstate(divide="ignore", invalid="ignore"):
        k = -plane.offset / along
    solved = np.isfinite(k) & (k > 0)
    reachable = solved & (k >= MIN_SCALE) & (k <= MAX_SCALE)
    return np.clip(np.where(solved, k, 1.0), MIN_SCALE, MAX_SCALE), reachable


def depth_scales(lowest_world: np.ndarray, plane: Plane) -> np.ndarray:
    """Per person-frame factor ``k`` that puts the lowest foot on the floor."""
    return floor_factors(lowest_world, plane)[0]


def smooth_scales(k: np.ndarray, rate: float) -> np.ndarray:
    """Remove jumps and jitter from one person's depth factors (log domain)."""
    window = max(3, int(round(1.5 * rate)) | 1)
    median = filters.rolling_median(np.log(k), window)
    return np.exp(filters.smooth(median, rate, min_cutoff=0.4, beta=0.05))


@dataclass
class WorldFrame:
    """Z-up world with the floor at z = 0 and +y pointing away from the first view."""

    rotation: np.ndarray  # (3, 3) rows = world axes in compensated camera coordinates
    origin: np.ndarray  # (3,) world origin in compensated camera coordinates

    def apply(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.rotation.T

    @property
    def camera_position(self) -> np.ndarray:
        return self.apply(np.zeros(3))

    @classmethod
    def from_floor(cls, plane: Plane, centre: np.ndarray) -> "WorldFrame":
        up = plane.normal
        forward = np.array([0.0, 0.0, 1.0]) - up * up[2]  # first view direction, on the floor
        if np.linalg.norm(forward) < 1e-6:
            forward = np.array([0.0, 1.0, 0.0]) - up * up[1]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        origin = centre - up * (centre @ up + plane.offset)  # centre projected onto the floor
        return cls(np.stack([right, forward, up]), origin)
