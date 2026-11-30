"""Track a straight-ahead opening from onboard depth and local PX4 pose."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Doorway:
    center: tuple[float, float]
    heading: float
    width: float

    def offsets(self, position):
        north, east = np.subtract(position, self.center)
        cosine, sine = math.cos(self.heading), math.sin(self.heading)
        return float(north * cosine + east * sine), float(-north * sine + east * cosine)

    def crossed_between(self, before, after, margin):
        start, left = self.offsets(before)
        end, right = self.offsets(after)
        if not start < 0 <= end:
            return False
        offset = left + (right - left) * (-start / (end - start))
        return abs(offset) <= self.width / 2 - margin


def depth_wall_points(depth, position, yaw):
    """Project flight-height returns into local north/east coordinates."""
    height, width = depth.shape
    column = np.arange(0, width, 2)
    rows = depth[height // 2 - 2:height // 2 + 3, ::2]
    finite = np.isfinite(rows) & (rows > .12) & (rows <= 3.)
    distance = np.min(np.where(finite, rows, np.inf), axis=0)
    visible = np.isfinite(distance)
    focal = width / (2 * math.tan(1.25 / 2))
    forward = distance[visible] + .22
    right = distance[visible] * (column[visible] + .5 - width / 2) / focal
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((position[0] + forward * c - right * s,
                            position[1] + forward * s + right * c))


def find_opening(points, origin, heading, lateral_limit=.65):
    """Find a gap between two depth returns on the same near wall plane."""
    candidates = find_passages(points, origin, heading, lateral_limit, limit=1)
    return candidates[0] if candidates else None


def find_passages(points, origin, heading, lateral_limit=2.4, limit=4):
    """Candidate planar gaps between observed boundaries, independent of their object labels."""
    if not len(points):
        return []
    points = np.asarray(points) - origin
    found = []
    for delta in range(-24, 25, 3):
        angle = heading + math.radians(delta)
        forward = np.array([math.cos(angle), math.sin(angle)])
        right = np.array([-forward[1], forward[0]])
        along, across = points @ forward, points @ right
        candidates = np.unique(np.round(along[(along > .30) & (along < 2.2)] / .03)) * .03
        for distance in candidates:
            wall = np.abs(along - distance) <= .046
            lateral = np.sort(across[wall & (np.abs(across) < lateral_limit+1.75)])
            for edge in np.flatnonzero((np.diff(lateral) >= 1.10) & (np.diff(lateral) <= 2.5)):
                left, right_edge = lateral[edge:edge + 2]
                midpoint = (left + right_edge) / 2
                if abs(midpoint) > lateral_limit:
                    continue
                left_support = lateral[:edge + 1]
                right_support = lateral[edge + 1:]
                if (len(left_support) < 5 or len(right_support) < 5
                        or np.ptp(left_support) < .20 or np.ptp(right_support) < .20):
                    continue
                # Prefer the nearer supported wall, then the orientation with the most returns.
                rank = (round(distance / .15), -min(len(left_support), len(right_support)), abs(delta))
                center = np.asarray(origin) + distance * forward + midpoint * right
                found.append((rank, Doorway(tuple(map(float, center)), angle, float(right_edge - left))))
    result = []
    for _, passage in sorted(found, key=lambda item:item[0]):
        if all(math.dist(passage.center, p.center) > .8 for p in result):
            result.append(passage)
            if len(result) == limit:
                break
    return result
