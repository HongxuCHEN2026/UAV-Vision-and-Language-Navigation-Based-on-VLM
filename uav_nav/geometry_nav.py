"""Observed-space navigation for the fixed-altitude Gazebo geometry pilot."""

from collections import deque
import math

import numpy as np

from .occupancy import CARDINAL, FrontierMap, raster
from .panorama import CAMERA_FOV, CAMERA_FORWARD_M, CAMERA_UP_M


CELL = .10
CLEARANCE = .45
HALF_HEIGHT = .35
RANGE = 6.


def cell(position):
    return tuple(round(value / CELL) for value in position[:2])


def metric(point):
    return tuple(value * CELL for value in point)


class GeometryMap:
    def __init__(self):
        self.free = set()
        self.occupied = set()

    def observe(self, position, yaw, depth):
        if (depth.ndim != 2 or min(depth.shape) < 8 or
                not all(math.isfinite(v) for v in (*position, yaw))):
            raise ValueError("Invalid depth shape or observation pose")
        height, width = depth.shape
        focal = width / (2 * math.tan(CAMERA_FOV / 2))
        origin = (position[0] + CAMERA_FORWARD_M * math.cos(yaw),
                  position[1] + CAMERA_FORWARD_M * math.sin(yaw))
        start = cell(origin)
        down_ray = (np.arange(height) + .5 - height / 2) / focal
        finite = np.isfinite(depth) & (depth > .08)
        down = np.where(finite, depth, 0.) * down_ray[:, None] - CAMERA_UP_M
        in_band = finite & (np.abs(down) <= HALF_HEIGHT)
        free, occupied = set(), set()
        # The caller supplies settled, contact-free hover observations.
        body = cell(position)
        free.update((body[0] + dn, body[1] + de)
                    for dn in range(-3, 4) for de in range(-3, 4)
                    if math.hypot(dn, de) * CELL <= .30)
        for column in range(width):
            # Inspect the whole image for obstacles in the aircraft's height band.
            hits = depth[:, column][in_band[:, column]]
            central = depth[height * 45 // 100:height * 55 // 100, column]
            valid = (np.isfinite(central) & (central > .08)) | np.isposinf(central)
            if not valid.all():
                continue
            distance = min(float(hits.min()), RANGE) if hits.size else RANGE
            hit = bool(hits.size and hits.min() < RANGE)
            right = distance * (column + .5 - width / 2) / focal
            end = cell((origin[0] + distance * math.cos(yaw) - right * math.sin(yaw),
                        origin[1] + distance * math.sin(yaw) + right * math.cos(yaw)))
            ray = raster(start, end)
            free.update(ray[:-1] if hit else ray)
            if hit:
                occupied.add(end)
        # shortcut: static, level-flight ray projection; use voxels for vertical/dynamic flight.
        # Retain measured obstacles across views rather than clearing them with a crossing ray.
        self.occupied.update(occupied)
        self.free.update(free)
        self.free.difference_update(self.occupied)

    def safe_cells(self):
        if not self.free:
            return set()
        points = np.array(list(self.free), dtype=int)
        lo, hi = points.min(axis=0), points.max(axis=0)
        radius = CLEARANCE + CELL / math.sqrt(2)
        padding = math.ceil(radius / CELL)
        known = np.zeros(tuple(hi - lo + 1 + 2 * padding), dtype=bool)
        indices = points - lo + padding
        known[tuple(indices.T)] = True
        safe = np.ones(tuple(hi - lo + 1), dtype=bool)
        # Include half a cell diagonal so occupied and unknown cell edges stay outside the body.
        for dn in range(-padding, padding + 1):
            for de in range(-padding, padding + 1):
                if math.hypot(dn, de) * CELL <= radius:
                    safe &= known[padding + dn:padding + dn + safe.shape[0],
                                  padding + de:padding + de + safe.shape[1]]
        return {tuple(p + lo) for p in np.argwhere(safe)}

    def plan(self, position, goal=None, allowed=None):
        safe = self.safe_cells()
        if allowed is not None:
            safe &= allowed
        start = cell(position)
        if start not in safe:
            radius = CLEARANCE + CELL / math.sqrt(2)
            offsets = [(dn, de) for dn in range(-6, 7) for de in range(-6, 7)
                       if math.hypot(dn, de) * CELL <= radius]
            missing = [(dn, de) for dn, de in offsets
                       if (start[0] + dn, start[1] + de) not in self.free]
            result = {"status": "start_unverified", "path": []}
            if missing and not any((start[0] + dn, start[1] + de) in self.occupied for dn, de in missing):
                dn, de = min(missing, key=lambda p: math.hypot(*p))
                result["scan_yaw_rad"] = math.atan2(de, dn)
            return result
        destination = cell(goal) if goal is not None else None
        if destination is not None and destination not in safe:
            return {"status": "goal_unverified", "path": []}
        parents = {start: None}
        queue = deque([start])
        while queue:
            here = queue.popleft()
            if here == destination:
                break
            for dn, de in CARDINAL:
                neighbor = (here[0] + dn, here[1] + de)
                if neighbor in safe and neighbor not in parents:
                    parents[neighbor] = here
                    queue.append(neighbor)
        if destination is None:
            candidates = [p for p in parents if 1.5 <= math.dist(start, p) * CELL <= 3.]
            if not candidates:
                return {"status": "no_observed_goal", "path": []}
            # Prefer a goal requiring a detour; neither object labels nor world coordinates are used.
            destination = min(candidates, key=lambda p: (
                FrontierMap.clear_segment(start, p, safe),
                abs(math.dist(start, p) * CELL - 2.5), p))
        if destination not in parents:
            return {"status": "unreachable", "path": []}
        route = [destination]
        while route[-1] != start:
            route.append(parents[route[-1]])
        route.reverse()
        path = [start]
        index = 0
        while index < len(route) - 1:
            end = len(route) - 1
            while not FrontierMap.clear_segment(route[index], route[end], safe):
                end -= 1
            path.append(route[end])
            index = end
        return {"status": "ready", "goal": metric(destination),
                "path": [metric(p) for p in path],
                "direct_clear": FrontierMap.clear_segment(start, destination, safe)}

    def snapshot(self):
        return {"cell_size_m": CELL, "clearance_m": CLEARANCE,
                "flight_half_height_m": HALF_HEIGHT,
                "free": sorted(self.free), "occupied": sorted(self.occupied)}


def update_plan(mapping, views, position, goal):
    for view in views:
        mapping.observe(view["position"], view["yaw"], view["depth"])
    return mapping.plan(position, goal)
