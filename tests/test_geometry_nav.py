import math
import unittest

import numpy as np

from uav_nav.geometry_nav import CELL, GeometryMap, cell, metric
from uav_nav.occupancy import FrontierMap


class GeometryNavigationTests(unittest.TestCase):
    def test_route_detours_and_never_crosses_unknown_or_obstacle_margin(self):
        mapping = GeometryMap()
        mapping.free = {(n, e) for n in range(-20, 61) for e in range(-30, 31)}
        mapping.occupied = {(n, e) for n in range(18, 23) for e in range(-8, 9)}
        mapping.free -= mapping.occupied
        plan = mapping.plan((0., 0.), (4., 0.))
        self.assertEqual(plan["status"], "ready")
        self.assertFalse(plan["direct_clear"])
        self.assertGreater(len(plan["path"]), 2)
        safe = mapping.safe_cells()
        for a, b in zip(plan["path"], plan["path"][1:]):
            self.assertTrue(FrontierMap.clear_segment(cell(a), cell(b), safe))
        self.assertGreater(max(abs(p[1]) for p in plan["path"]), 1.2)
        self.assertEqual(mapping.plan((0., 0.), (7., 0.))["status"], "goal_unverified")
        mapping.free -= {(n, e) for n in range(10, 16) for e in range(-30, 31)}
        self.assertEqual(mapping.plan((0., 0.), (4., 0.))["status"], "unreachable")

    def test_unknown_is_inflated_and_unknown_start_cannot_seed_search(self):
        mapping = GeometryMap()
        mapping.free = {(n, e) for n in range(30) for e in range(7)}
        self.assertFalse(mapping.safe_cells())
        self.assertEqual(mapping.plan((0., 0.))["status"], "start_unverified")

    def test_depth_projection_rotates_and_accumulates(self):
        mapping = GeometryMap()
        depth = np.full((120, 160), 2.)
        mapping.observe((0., 0., -1.5), 0., depth)
        first = set(mapping.occupied)
        self.assertTrue(first)
        self.assertTrue(all(abs(metric(p)[0] - 2.22) < CELL for p in first))
        mapping.observe((0., 0., -1.5), math.pi / 2, depth)
        self.assertTrue(first <= mapping.occupied)
        self.assertTrue(any(abs(metric(p)[1] - 2.22) < CELL for p in mapping.occupied - first))

    def test_height_band_uses_obstacles_outside_the_old_center_crop(self):
        mapping = GeometryMap()
        depth = np.full((120, 160), np.inf)
        # At 0.6 m, this high image row is still within the aircraft height band.
        depth[15, 80] = .6
        mapping.observe((0., 0., -1.5), 0., depth)
        self.assertIn(cell((.82, 0.)), mapping.occupied)

    def test_nan_and_negative_infinity_do_not_clear_space(self):
        for invalid in (np.nan, -np.inf, 0.):
            mapping = GeometryMap()
            mapping.observe((0., 0., -1.5), 0., np.full((120, 160), invalid))
            self.assertTrue(all(math.dist(metric(p), (0., 0.)) <= .30 for p in mapping.free))
            self.assertFalse(mapping.safe_cells())
        with self.assertRaises(ValueError):
            GeometryMap().observe((math.nan, 0.), 0., np.ones((120, 160)))

    def test_twelve_observed_views_provide_goal_without_world_coordinates(self):
        mapping = GeometryMap()
        for yaw in np.arange(12) * math.pi / 6:
            mapping.observe((0., 0., -1.5), yaw, np.full((120, 160), 4.))
        plan = mapping.plan((0., 0.))
        self.assertEqual(plan["status"], "ready")
        self.assertAlmostEqual(math.dist(plan["goal"], (0., 0.)), 2.5, delta=.1)

    def test_missing_start_cell_requests_observation_not_permission_to_move(self):
        mapping = GeometryMap()
        mapping.free = {(n, e) for n in range(-40, 41) for e in range(-40, 41)}
        mapping.free.remove((1, -3))
        plan = mapping.plan((0., 0.))
        self.assertEqual(plan["status"], "start_unverified")
        self.assertFalse(plan["path"])
        self.assertAlmostEqual(plan["scan_yaw_rad"], math.atan2(-3, 1))
        mapping.observe((0., 0., -1.5), plan["scan_yaw_rad"], np.full((120, 160), 4.))
        self.assertEqual(mapping.plan((0., 0.))["status"], "ready")
        mapping.free.remove((1, -3))
        mapping.occupied.add((1, -3))
        self.assertNotIn("scan_yaw_rad", mapping.plan((0., 0.)))


if __name__ == "__main__":
    unittest.main()
