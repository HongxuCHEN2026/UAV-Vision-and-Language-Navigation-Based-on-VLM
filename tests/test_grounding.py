import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from uav_nav.geometry_nav import GeometryMap, cell
from uav_nav.goal_range import encode
from uav_nav.grounding import ObjectMemory, color_supported, destinations, observe_object, project_landmark, select_objective, tracked_surface, zoom_localize


class GroundingTests(unittest.TestCase):
    def test_explicit_color_requires_matching_raw_pixels_before_memory(self):
        task={"command":"Locate the blue box.","grounding_target":"the blue box"}
        blue=np.full((20,20,3),(12,14,180),dtype=np.uint8)
        yellow=np.full((20,20,3),(180,170,12),dtype=np.uint8)
        self.assertTrue(color_supported(blue,(10,10),task))
        self.assertFalse(color_supported(yellow,(10,10),task))
        self.assertFalse(color_supported(blue,None,task))
        self.assertTrue(color_supported(yellow,(10,10),{"command":"Locate the bookshelf."}))
        views=[{"position":[0.,0.,-1.5],"yaw":0.,"frame_sim_s":10.,
                "rgb":yellow,"depth":np.full((20,20),2.)} for _ in range(12)]
        def request(endpoint,payload):
            key=payload["observation_id"]
            choice="view_1" if key.endswith("-view") else "r3c3" if key.endswith("-point") else "region_13"
            return {"choice":choice,"probabilities":{choice:1.}}
        old=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                memory=ObjectMemory()
                result=observe_object(request,"local","wrong-color",task,b"image",views,memory,1)
                self.assertEqual(result["status"],"color_evidence_rejected")
                self.assertFalse(memory.records)
            finally: os.chdir(old)

    def test_surface_projection_uses_matched_view_pose_and_camera_mount(self):
        view = {"position": [2., 3., -1.5], "yaw": math.pi/2, "depth": np.ones((240, 320))}
        evidence = {"range_status": "valid", "range_m": 2., "point_px": [160, 120]}
        point = project_landmark(view, evidence)
        self.assertAlmostEqual(point[1], 5.22)
        self.assertAlmostEqual(point[0], 2., delta=.01)
        self.assertAlmostEqual(point[2], -1.56, delta=.01)
        self.assertIsNone(project_landmark(view, {**evidence, "range_m": None}))

    def test_memory_keeps_identity_evidence_and_distinct_instances(self):
        memory = ObjectMemory()
        first = memory.remember("Approach the shelf", [3., 0., -1.5], "one.png", {}, 1, 10.)
        second = memory.remember("Observe the bookcase", [3.1, .1, -1.5], "two.png", {}, 2, 20., first["id"])
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(second["observations"]), 2)
        self.assertEqual(len(second["references"]), 2)
        memory.remember("Observe the bookcase", [3.1, .1, -1.5], "two.png", {}, 2, 20., first["id"])
        self.assertEqual(len(second["observations"]), 2)
        self.assertFalse(memory.nearby([6., 0., -1.5]))
        other = memory.remember("Approach the shelf", [6., 0., -1.5], "three.png", {}, 3, 30.)
        self.assertNotEqual(other["id"], first["id"])
        with self.assertRaises(ValueError):
            memory.remember("shelf", [6., 0., -1.5], "bad.png", {}, 4, 40., first["id"])
        json.dumps(memory.records, allow_nan=False)

    def test_objective_cannot_skip_route_prerequisites(self):
        tasks = [{"command": "Cross the opening", "completion_condition": "crossed"},
                 {"command": "Approach the shelf", "completion_condition": "near"}]
        answers = iter([{"choice": "step_1"}, {"choice": "route_constraint"}])
        result = select_objective(lambda *args: next(answers), "local", "Cross then approach", tasks)
        self.assertEqual(result["status"], "requires_route_verifier")
        result = select_objective(lambda *args: {"choice": "step_2"}, "local", "Cross then approach", tasks)
        self.assertEqual(result["status"], "objective_order_unverified")

    def test_destinations_are_reachable_standoff_positions_not_object_surfaces(self):
        mapping = GeometryMap()
        mapping.free = {(n, e) for n in range(-20, 61) for e in range(-30, 31)}
        mapping.occupied = {(n, e) for n in range(28, 33) for e in range(-4, 5)}
        mapping.free -= mapping.occupied
        record = {"position_ned_m": [3., 0., -1.5]}
        candidates = destinations(mapping, (0., 0., -1.5), record, 0.)
        self.assertGreaterEqual(len(candidates), 2)
        for candidate in candidates:
            goal = candidate["goal_ned_m"]
            self.assertIn(cell(goal), mapping.safe_cells())
            self.assertEqual(mapping.plan((0., 0.), goal)["status"], "ready")
            self.assertGreaterEqual(math.dist((*goal, -1.5), record["position_ned_m"]), 1.2)
            self.assertLessEqual(math.dist((*goal, -1.5), record["position_ned_m"]), 1.6)
        self.assertFalse(destinations(mapping, (8., 0., -1.5), record, 0.))

    def test_reobservation_keeps_id_and_absence_does_not_erase_memory(self):
        task = {"command": "Approach the bookshelf", "completion_condition": "near"}
        views = [{"position": [0., 0., -1.5], "yaw": 0., "frame_sim_s": 10.,
                  "rgb": np.zeros((240, 320, 3), dtype=np.uint8),
                  "depth": np.full((240, 320), 2. + i/10)} for i in range(12)]
        def request(endpoint, payload):
            key = payload["observation_id"]
            if key.startswith("two"):
                self.assertEqual(payload["state"]["objective"]["tracked_object_id"], "object_001")
            choice = ("view_6" if key.endswith("-view") else "r3c3" if key.endswith("-point")
                      else "on_target" if key.endswith("-verify") else "object_001")
            return {"choice": choice, "probabilities": {choice: .9}}
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                memory = ObjectMemory()
                panorama = encode(Image.new("RGB", (720, 360)))
                a = observe_object(request, "local", "one", task, panorama, views, memory, 1)
                self.assertAlmostEqual(a["evidence"]["range_m"], 3.)
                # A rolling object estimate must not move the original surface-tracking anchor.
                memory.records[a["object_id"]]["position_ned_m"] = [3.72, 0., -1.56]
                b = observe_object(request, "local", "two", task, panorama, views, memory, 2, a["object_id"])
                self.assertEqual(a["object_id"], b["object_id"])
                self.assertEqual(b["evidence"]["mark"], "projected_memory")
                def changed(endpoint, payload):
                    if payload["observation_id"].endswith("-associate"):
                        return {"choice": "new_object"}
                    return request(endpoint, payload)
                rejected = observe_object(changed, "local", "changed", task, panorama, views, memory, 3, a["object_id"])
                self.assertEqual(rejected["status"], "identity_uncertain")
                for view in views:
                    view["depth"].fill(np.nan)
                result = observe_object(lambda *args: self.fail("Unseen object reached Qwen"),
                                        "local", "absent", task, panorama, views, memory, 3, a["object_id"])
                self.assertEqual(result["status"], "not_visible")
                self.assertEqual(len(memory.records["object_001"]["observations"]), 2)
            finally:
                os.chdir(old)

    def test_zoom_keeps_depth_and_pixel_coordinates_in_the_original_frame(self):
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        depth = np.arange(240*320).reshape(240, 320)
        def measured(endpoint, key, task, cropped_rgb, cropped_depth, **kwargs):
            np.testing.assert_array_equal(cropped_depth, depth[96:240, 192:320])
            self.assertEqual(cropped_rgb.shape[:2], cropped_depth.shape)
            return {"point_px": [12, 20], "range_m": 2., "range_status": "valid"}, b"unused"
        with patch("uav_nav.grounding.measure_goal", side_effect=measured):
            evidence, _ = zoom_localize(lambda *args: {"choice": "region_20"}, "local", "crop",
                                         {"command": "Approach target"}, {"rgb": rgb, "depth": depth})
        self.assertEqual(evidence["point_px"], [204, 116])

    def test_incompatible_landmark_does_not_hide_another_view(self):
        views = [{"position":[0.,0.,-1.5],"yaw":0.,"frame_sim_s":10.,
                  "rgb":np.zeros((240,320,3),dtype=np.uint8),
                  "depth":np.full((240,320),2.+i/10)} for i in range(12)]
        def request(endpoint,payload):
            key=payload["observation_id"]
            if key.endswith("-view"):
                return {"choice":"view_6","probabilities":{"view_6":.6,"view_1":.3,"not_visible":.1}}
            choice="r3c3" if key.endswith("-point") else "on_target"
            return {"choice":choice,"probabilities":{choice:1.}}
        old=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                memory=ObjectMemory()
                result=observe_object(request,"local","probe",{"command":"Approach cabinet"},b"image",
                                      views,memory,1,position_filter=lambda p:p[0]<3.2)
                self.assertEqual(result["status"],"observed")
                self.assertEqual(result["view"],10)
                self.assertEqual(len(memory.records),1)
                self.assertAlmostEqual(result["position_ned_m"][0],3.12)
            finally: os.chdir(old)

    def test_projected_memory_tracks_pose_and_rejects_occlusion(self):
        view = {"position": [.5, 0., -1.5], "yaw": 0., "depth": np.full((240, 320), 1.5)}
        point = [2.22, 0., -1.56]
        index, evidence = tracked_surface([view], point)
        self.assertEqual(index, 0)
        self.assertAlmostEqual(evidence["predicted_depth_m"], 1.5)
        self.assertTrue(all(abs(a-b) <= 1 for a,b in zip(evidence["point_px"], [160,120])))
        view["depth"].fill(1.)
        self.assertIsNone(tracked_surface([view], point))
        view["depth"].fill(1.5)
        view["yaw"] = math.pi
        self.assertIsNone(tracked_surface([view], point))


if __name__ == "__main__":
    unittest.main()
