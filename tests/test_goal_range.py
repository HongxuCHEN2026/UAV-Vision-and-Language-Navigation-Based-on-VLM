import math
import unittest
from unittest.mock import patch

import numpy as np

from uav_nav import goal_range


class GoalRangeTests(unittest.TestCase):
    def test_goal_view_selection_includes_all_six_views_and_can_abstain(self):
        task = {"command": "Fly through the opening and stop near the bookshelf."}
        with patch.object(goal_range, "evaluate") as score:
            score.return_value = {"choice": "view_6", "probabilities": {"view_6": .8}}
            self.assertEqual(goal_range.select_goal_view("http://scorer", "frame", task, b"panorama"), (6, .8))
            request = score.call_args.args[1]
            self.assertEqual([choice["name"] for choice in request["choices"]],
                             [*(f"view_{number}" for number in range(1, 7)), "not_visible"])
            self.assertIn("shows the bookshelf", request["state"]["question"])
            self.assertIn("Ignore the waypoint marks.", request["state"]["question"])
            self.assertEqual(goal_range.select_goal_view(
                "http://scorer", "frame", task, b"panorama", waypoint_overlays=False), (6, .8))
            self.assertNotIn("waypoint marks", score.call_args.args[1]["state"]["question"])
            score.return_value = {"choice": "not_visible", "probabilities": {"not_visible": .9}}
            self.assertEqual(goal_range.select_goal_view("http://scorer", "frame", task, b"panorama"), (None, .9))

    def test_depth_patch_accepts_spread_up_to_fifty_centimeters(self):
        depth = np.full((11, 11), .25)
        depth[:3, :] = .75
        self.assertEqual(goal_range.patch_range(depth, 5, 5), .25)
        depth[:3, :] = .76
        self.assertIsNone(goal_range.patch_range(depth, 5, 5))

    def test_completion_boundary_and_unknown_range(self):
        for distance, expected in ((.49, True), (.50, False), (.51, False),
                                   (None, False), (math.nan, False)):
            with self.subTest(distance=distance):
                self.assertEqual(goal_range.within_goal_range({
                    "range_status": "valid", "range_m": distance,
                }), expected)
        self.assertFalse(goal_range.within_goal_range({"range_status": "unknown", "range_m": .49}))

    def test_grounded_rgb_coordinate_selects_only_its_aligned_depth(self):
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.full((120, 160), 3.)
        depth[55:66, 75:86] = .47
        task = {"command": "Stop near the cabinet.", "completion_condition": "Close to the cabinet."}
        with patch.object(goal_range, "evaluate") as score:
            score.return_value = {"choice": "r3c3", "probabilities": {"r3c3": .8}}
            info, _ = goal_range.measure_goal("http://scorer", "frame-1", task, rgb, depth)
            self.assertEqual(info["point_px"], (80, 60))
            self.assertEqual(info["range_m"], .47)
            self.assertTrue(goal_range.within_goal_range(info))
            state = score.call_args.args[1]["state"]
            self.assertEqual(state["command"], task["command"])
            self.assertIn("inside the visible outline of the cabinet.", state["question"])
            depth[55:61, 75:86] = 3.
            mixed, _ = goal_range.measure_goal("http://scorer", "frame-2", task, rgb, depth)
            self.assertIsNone(mixed["range_m"])
            score.return_value = {"choice": "not_visible", "probabilities": {"not_visible": .9}}
            absent, _ = goal_range.measure_goal("http://scorer", "frame-3", task, rgb, depth)
            self.assertFalse(goal_range.within_goal_range(absent))

    def test_full_mission_range_uses_the_final_approach_target(self):
        task = {"command": "Fly through the wall opening and stop near the bookshelf . "
                           "Go around its right side. Finally, approach the red box through open space."}
        self.assertEqual(goal_range.goal_name(task), "the red box")
        self.assertEqual(goal_range.goal_name({**task,"grounding_target":"the blue cabinet"}),"the blue cabinet")

    def test_prompt_names_the_object_at_the_end_of_the_active_command(self):
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.full((120, 160), 2.)
        with patch.object(goal_range, "evaluate", return_value={
            "choice": "not_visible", "probabilities": {"not_visible": 1.},
        }) as score:
            for command, target in (
                ("Fly through the opening and stop near the bookshelf.", "the bookshelf"),
                ("Approach the red box on the tall stand through open space.", "the red box on the tall stand"),
                ("Fly closer to the cabinet.", "the physical landmark named in the active command 'Fly closer to the cabinet.'"),
                ("Go around the right side of the cabinet.", "the physical landmark named in the active command 'Go around the right side of the cabinet.'"),
                ("Find the blue crate.", "the physical landmark named in the active command 'Find the blue crate.'"),
            ):
                with self.subTest(command=command):
                    goal_range.measure_goal("http://scorer", "frame", {"command": command}, rgb, depth)
                    prompt = score.call_args.args[1]["state"]["question"]
                    self.assertIn(f"inside the visible outline of {target}.", prompt)
                    self.assertIn("choose not_visible", prompt)
