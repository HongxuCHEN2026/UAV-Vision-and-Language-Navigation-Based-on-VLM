import math
import unittest

import numpy as np

from uav_nav.doorway import depth_wall_points, find_opening


class DoorwayTests(unittest.TestCase):
    def test_projects_center_range_from_camera_offset(self):
        depth = np.full((240, 320), np.inf)
        depth[119:122, 160] = 1.
        point, = depth_wall_points(depth, (0., 0.), math.pi / 2)
        self.assertAlmostEqual(point[1], 1.22)
        self.assertAlmostEqual(point[0], 0., delta=.003)

    def test_tracks_crossing_between_two_measured_jambs(self):
        lateral = np.r_[np.linspace(-1.4, -.85, 50), np.linspace(.80, 1.4, 50)]
        wall = np.column_stack((.15 + lateral, np.ones_like(lateral)))
        gate = find_opening(wall, (0., 0.), math.pi / 2 + .10)
        self.assertIsNotNone(gate)
        self.assertAlmostEqual(gate.width, 1.65, delta=.05)
        self.assertAlmostEqual(gate.center[1], 1., delta=.07)
        self.assertFalse(gate.crossed_between((0., 0.), (.24, .70), .40))
        self.assertFalse(gate.crossed_between((1., .5), (1., 1.5), .40))
        self.assertTrue(gate.crossed_between((.15, .5), (.15, 1.5), .40))
        self.assertFalse(gate.crossed_between((.15, 1.5), (.15, .5), .40))

    def test_solid_wall_and_missing_jamb_are_not_an_opening(self):
        lateral = np.linspace(-1.4, 1.4, 80)
        wall = np.column_stack((lateral, np.ones_like(lateral)))
        self.assertIsNone(find_opening(wall, (0., 0.), math.pi / 2))
        self.assertIsNone(find_opening(wall[:16], (0., 0.), math.pi / 2))

    def test_side_opening_can_require_lateral_alignment(self):
        lateral = np.r_[np.linspace(-.5, .675, 70), np.linspace(2.325, 3.1, 50)]
        wall = np.column_stack((lateral, np.full_like(lateral, 1.9)))
        self.assertIsNone(find_opening(wall, (0.,0.), 0., 2.4))
        self.assertIsNone(find_opening(wall, (0.,0.), math.pi/2))
        opening = find_opening(wall, (0.,0.), math.pi/2, 2.4)
        self.assertIsNotNone(opening)
        np.testing.assert_allclose(opening.center, (1.5,1.9), atol=.04)
        self.assertFalse(opening.crossed_between((0.,0.),(0.,2.6),.45))
        self.assertTrue(opening.crossed_between((1.5,1.2),(1.5,2.6),.45))
