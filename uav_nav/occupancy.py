from collections import deque
import math

import numpy as np


CELL = .01
# Occupancy inflation used by the RGB-D navigation grid.
CLEARANCE = .40
SCAN_CLEARANCE = .65
HOVER_FOOTPRINT = .30
SENSOR_RANGE = 4.5
CARDINAL = ((-1, 0), (0, -1), (0, 1), (1, 0))


def corridor_clearance(depth):
    height, width = depth.shape
    focal = width / (2 * math.tan(1.25 / 2))
    valid = np.isfinite(depth) & (depth > .08)
    distance = np.where(valid, depth, 0)
    lateral = distance * (np.arange(width) + .5 - width / 2) / focal
    vertical = distance * (np.arange(height)[:, None] + .5 - height / 2) / focal
    returns = depth[valid & (np.abs(lateral) < .52) & (np.abs(vertical) < .28)]
    if np.isneginf(depth[43*height//120:77*height//120]).any():
        return .08
    return float(np.min(returns)) if returns.size else math.inf


def cell(north, east):
    return round(north / CELL), round(east / CELL)


def raster(start, end):
    steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
    return [(round(start[0] + (end[0] - start[0]) * i / steps),
             round(start[1] + (end[1] - start[1]) * i / steps))
            for i in range(steps + 1)]


class FrontierMap:
    def __init__(self, camera_forward_m=.22):
        self.camera_forward_m = camera_forward_m
        self.free = set()
        self.occupied = set()
        self.visits = set()
        self.rejected_stops = set()
        self.evidence = {}
        self._safe = {}

    def observe(self, north, east, yaw, depth):
        self._safe.clear()
        origin = (north + self.camera_forward_m * math.cos(yaw), east + self.camera_forward_m * math.sin(yaw))
        start = cell(*origin)
        body = cell(north, east)
        # A settled, contact-free hover directly observes its own swept footprint.
        radius = math.ceil(HOVER_FOOTPRINT / CELL)
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                point = (body[0] + i, body[1] + j)
                if math.hypot(point[0]*CELL - north, point[1]*CELL - east) <= HOVER_FOOTPRINT:
                    self.free.add(point)
        self.free.update(raster(body, start))
        height, width = depth.shape
        top, bottom = 43*height//120, 77*height//120
        focal = width / (2 * math.tan(1.25 / 2))
        free_hits, obstacle_hits = set(), set()
        vertical = np.abs(np.arange(top, bottom) + .5 - height / 2) / focal
        for column in range(width):
            band = depth[top:bottom, column]
            finite = np.isfinite(band) & (band > .08)
            in_flight_band = vertical * np.where(finite, band, 0) <= .32
            returns = band[finite & in_flight_band]
            if np.isneginf(band).any():
                hit, distance = True, .08
            elif returns.size:
                nearest = float(np.min(returns))
                hit, distance = nearest < SENSOR_RANGE, min(nearest, SENSOR_RANGE)
            elif np.isposinf(band).any():
                hit, distance = False, SENSOR_RANGE
            else:
                continue
            right = distance * (column + .5 - width / 2) / focal
            endpoint = cell(origin[0] + distance * math.cos(yaw) - right * math.sin(yaw),
                            origin[1] + distance * math.sin(yaw) + right * math.cos(yaw))
            ray = raster(start, endpoint)
            free_hits.update(ray[:-1] if hit else ray)
            if hit:
                obstacle_hits.add(endpoint)
        for point in free_hits - obstacle_hits:
            score = max(-3, self.evidence.get(point, 0) - 1)
            self.evidence[point] = score
            self.free.add(point)
            if score < 0:
                self.occupied.discard(point)
        for point in obstacle_hits:
            score = min(4, max(0, self.evidence.get(point, 0)) + 2)
            self.evidence[point] = score
            self.occupied.add(point)

    def safe_cells(self, clearance=CLEARANCE):
        if clearance not in self._safe:
            if not self.occupied or not self.free:
                self._safe[clearance] = set(self.free)
                return self._safe[clearance]
            radius = math.ceil(clearance / CELL)
            occupied = np.array(list(self.occupied), dtype=np.int32)
            free = np.array(list(self.free), dtype=np.int32)
            lo = np.minimum(occupied.min(axis=0) - radius, free.min(axis=0))
            hi = np.maximum(occupied.max(axis=0) + radius, free.max(axis=0))
            diff = np.zeros(tuple(hi - lo + (1, 2)), dtype=np.int32)
            rows, cols = (occupied - lo).T
            for dn in range(-radius, radius + 1):
                if abs(dn) * CELL > clearance:
                    continue
                span = math.floor(math.sqrt(max(0, clearance**2 - (dn * CELL)**2)) / CELL + 1e-9)
                np.add.at(diff, (rows + dn, cols - span), 1)
                np.add.at(diff, (rows + dn, cols + span + 1), -1)
            nr, er = (free - lo).T
            clear = diff.cumsum(axis=1, dtype=np.int32)[nr, er] == 0
            self._safe[clearance] = set(map(tuple, free[clear].tolist()))
        return self._safe[clearance]

    @staticmethod
    def clear_segment(start, end, safe):
        previous = start
        for point in raster(start, end)[1:]:
            if point not in safe:
                return False
            if point[0] != previous[0] and point[1] != previous[1]:
                if (point[0], previous[1]) not in safe or (previous[0], point[1]) not in safe:
                    return False
            previous = point
        return True

    def usable_stop(self, start, end, safe, scan_safe):
        if end not in safe:
            return False
        if end not in scan_safe:
            dn, de = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dn, de)
            if not length:
                return False
            extension = .30 / (CELL * length)
            ahead = (round(end[0] + dn * extension), round(end[1] + de * extension))
            if not self.clear_segment(end, ahead, safe):
                return False
        return self.clear_segment(start, end, safe)

    def next_viewpoint(self, north, east, yaw=None):
        choices = self.viewpoints(north, east, yaw, limit=1)
        return choices[0] if choices else None

    def viewpoints(self, north, east, yaw=None, limit=4):
        start = cell(north, east)
        self.visits.add(start)
        safe = self.safe_cells()
        scan_safe = self.safe_cells(SCAN_CLEARANCE)
        can_turn = start in scan_safe or yaw is None
        parents = {start: None}
        distances = {start: 0}
        queue = deque([start])
        frontier = []
        observed = self.free | self.occupied
        window = math.floor(.975 / CELL)
        cells = np.array(list(observed | {start}), dtype=np.int32)
        lo = cells.min(axis=0) - window
        hi = cells.max(axis=0) + window
        integral = np.zeros(tuple(hi - lo + 2), dtype=np.int32)
        integral[tuple((cells - lo + 1).T)] = 1
        integral = integral.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
        n0, e0 = map(int, lo)
        width = 2 * window + 1
        while queue:
            here = queue.popleft()
            n, e = here
            distance = distances[here] * CELL
            if distance >= .60 and all(math.dist(here, past) * CELL >= .60 for past in self.visits):
                i, j = n - n0 - window, e - e0 - window
                known = integral[i + width, j + width] - integral[i, j + width] - integral[i + width, j] + integral[i, j]
                unknown = width * width - int(known)
                unknown_area = unknown * CELL**2
                if unknown_area >= .54:
                    frontier.append(((.8 / .15) * distance - (.19 / .15**2) * unknown_area, here))
            for i, j in CARDINAL:
                neighbor = (n+i, e+j)
                if neighbor in safe and neighbor not in parents:
                    parents[neighbor] = here
                    distances[neighbor] = distances[here] + 1
                    queue.append(neighbor)
        checked_stops = {start}
        choices = []
        for _, goal in sorted(frontier):
            step = goal
            while step not in checked_stops:
                candidate = step
                checked_stops.add(candidate)
                step = parents[candidate]
                if candidate in self.rejected_stops or math.dist(start, candidate) * CELL > 2.25:
                    continue
                delta = (candidate[0] * CELL - north, candidate[1] * CELL - east)
                if math.hypot(*delta) < .12:
                    continue
                heading = math.atan2(delta[1], delta[0])
                if not can_turn and abs(math.remainder(heading - yaw, math.tau)) > .25:
                    continue
                if self.usable_stop(start, candidate, safe, scan_safe):
                    point = (candidate[0] * CELL, candidate[1] * CELL)
                    if all(math.dist(point, previous[0]) >= .4 for previous in choices):
                        choices.append((point, goal))
                        if len(choices) >= limit:
                            return choices
        return choices
