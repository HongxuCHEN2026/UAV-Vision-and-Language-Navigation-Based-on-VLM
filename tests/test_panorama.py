import io
import math
import unittest

import numpy as np
from PIL import Image

from uav_nav.panorama import (
    HEADINGS, add_waypoint_markers, compose, covers_circle, project_waypoint, verified_step, yaw_offset,
)


class PanoramaTests(unittest.TestCase):
    def test_marks_eighteen_points_and_uses_actual_view_heading(self):
        reference = math.radians(170)
        headings = [math.remainder(reference + math.radians(angle), math.tau) for angle in HEADINGS]
        headings[1] += math.radians(2)
        views = [{"yaw": yaw, "rgb": np.zeros((240, 320, 3), dtype=np.uint8),
                  "depth": np.full((240, 320), 2.)} for yaw in headings]
        raw, points = compose(views, reference, lambda _depth, angle: .7 if angle < 0 else 2., 1.05, .2)
        self.assertEqual(Image.open(io.BytesIO(raw)).size, (720, 360))
        self.assertEqual(len(points), 18)
        self.assertIsNone(points["2L"]["mean_depth_m"])
        self.assertAlmostEqual(points["2C"]["angle_deg"], 62.)
        self.assertAlmostEqual(points["2R"]["angle_deg"], 82.)
        self.assertEqual(points["2C"]["point_px"], [360, 90])
        self.assertAlmostEqual(yaw_offset(points["6C"]["yaw_rad"], reference), -60.)

    def test_clean_panorama_keeps_view_titles_and_has_no_candidates(self):
        views = [{"yaw": math.radians(angle), "rgb": np.zeros((240, 320, 3), dtype=np.uint8),
                  "depth": np.full((240, 320), 2.)} for angle in HEADINGS]
        args = (views, 0., lambda _depth, _angle: 2., 1.05, .2)
        marked, candidates = compose(*args)
        clean, clean_candidates = compose(*args, show_waypoints=False)
        self.assertEqual(len(candidates), 18)
        self.assertEqual(clean_candidates, {})
        marked = np.array(Image.open(io.BytesIO(marked)))
        clean = np.array(Image.open(io.BytesIO(clean)))
        np.testing.assert_array_equal(clean[:20], marked[:20])
        np.testing.assert_array_equal(clean[80:118], 0)
        self.assertTrue(marked[80:118].any())

    def test_free_point_projects_selected_view_depth_into_local_coordinates(self):
        views = [{"yaw": math.radians(angle), "depth": np.full((240, 320), 2.),
                  "position": (5., 7., -1.5)}
                 for angle in HEADINGS]

        def clearance(depth, angle):
            self.assertIs(depth, views[4]["depth"])
            self.assertGreater(angle, 0.)
            return 1.2

        chosen = project_waypoint([425, 265], views, 0., clearance)
        self.assertEqual(chosen["view"], 5)
        self.assertAlmostEqual(chosen["depth_m"], 2.)
        self.assertGreater(chosen["angle_deg"], -120.)
        right = 2. * (185.5 - 120.) * math.tan(1.25 / 2) / 120.
        down = 2. * (85.5 - 90.) * math.tan(1.25 / 2) / 120.
        self.assertAlmostEqual(chosen["waypoint_ned_m"][0], 5. - 2.22 / 2 + right * math.sqrt(3) / 2)
        self.assertAlmostEqual(chosen["waypoint_ned_m"][1], 7. - 2.22 * math.sqrt(3) / 2 - right / 2)
        self.assertAlmostEqual(chosen["waypoint_ned_m"][2], -1.56 + down)
        self.assertEqual(project_waypoint([437, 277], views, 0., clearance, gutter=12),
                         {**chosen, "point_px": [437, 277]})
        for pixel in ([240, 100], [300, 180], [300, 192], [744, 265], [437, 372]):
            self.assertIsNone(project_waypoint(pixel, views, 0., clearance, gutter=12))
        self.assertIsNone(project_waypoint([425, 185], views, 0., clearance))
        self.assertIsNone(project_waypoint([720, 265], views, 0., clearance))
        views[4]["depth"][109:118, 243:253] = np.inf
        self.assertIsNone(project_waypoint([425, 265], views, 0., clearance)["waypoint_ned_m"])
        self.assertNotIn("direction_only", project_waypoint([425, 265], views, 0., clearance))

    def test_all_far_returns_preserve_the_marker_ray_without_a_range(self):
        views = [{"yaw": math.radians(angle), "depth": np.full((240, 320), np.inf)} for angle in HEADINGS]
        pixel = [544, 100]
        point = project_waypoint(pixel, views, 0., None, gutter=12)
        self.assertEqual(point["view"], 3)
        self.assertEqual(point["point_px"], pixel)
        self.assertTrue(point["direction_only"])
        self.assertIsNone(point["waypoint_ned_m"])
        angle = math.atan((40.5 - 120.) * math.tan(1.25 / 2) / 120.)
        self.assertAlmostEqual(point["yaw_rad"], math.radians(120) + angle)
        self.assertAlmostEqual(point["angle_deg"], 120 + math.degrees(angle))

    def test_lettered_markers_draw_all_points_at_the_lookup_coordinates(self):
        buffer = io.BytesIO()
        Image.new("RGB", (720, 360)).save(buffer, format="PNG")
        raw, points = add_waypoint_markers(buffer.getvalue())
        image = Image.open(io.BytesIO(raw))
        self.assertEqual(image.size, (744, 372))
        for x, y in ((239, 179), (252, 179), (0, 192), (504, 192)):
            self.assertEqual(image.getpixel((x, y)), (0, 0, 0))
        for x, y in ((240, 179), (251, 179), (0, 180), (0, 191), (492, 192), (503, 192)):
            self.assertEqual(image.getpixel((x, y)), (16, 25, 20))
        expected = {(x, y) for y in (46, 100, 153, 238, 292, 345)
                    for x in (40, 120, 200, 292, 372, 452, 544, 624, 704)}
        self.assertEqual({tuple(point["point_px"]) for point in points.values()}, expected)
        for key, point in points.items():
            self.assertEqual(key, f"{point['view']}{point['marker']}")
            self.assertEqual(image.getpixel(tuple(point["point_px"])), (255, 255, 255))
        self.assertEqual(points["6i"], {"view": 6, "marker": "i", "point_px": [704, 345]})

    def test_gaps_in_circle_are_rejected(self):
        headings = list(map(math.radians, [0, 60, 120, 180, 240, 282]))
        self.assertFalse(covers_circle(headings))

    def test_fresh_depth_shortens_an_advance_and_keeps_the_buffer(self):
        self.assertAlmostEqual(verified_step(.856, .65, .40), .406)
        self.assertEqual(verified_step(1.5, .65, .40), .65)
        self.assertEqual(verified_step(.6, .65, .40), 0.)
        self.assertAlmostEqual(verified_step(.548, .65, .20), .298)
        self.assertEqual(verified_step(.449, .65, .20), 0.)
        self.assertEqual(verified_step(.50, .13, .20, minimum=.13), .13)
