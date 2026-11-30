"""Exercise the restored runner without Gazebo or an inference server."""

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from sim import navigation


class RunnerTests(unittest.TestCase):
    def test_invalid_depth_never_allows_translation(self):
        for value in (np.nan, -np.inf, 0.0):
            self.assertEqual(navigation.clearance(np.full((120, 160), value)), 0.0)
        self.assertEqual(navigation.clearance(np.full((120, 160), np.inf)), 0.0)
        self.assertEqual(
            navigation.clearance(np.full((120, 160), np.inf), allow_no_return=True), 8.0
        )

    def run_with_fake_mission(self, review, startup_error=None, armed=False):
        instances = []

        class Mission:
            def __init__(self, scenario, stack):
                instances.append(self)
                self.startup = Mock(side_effect=startup_error)
                self.armed = Mock(return_value=armed)
                self.event = Mock()
                self.close = Mock()
                self.land = Mock()
                self.execute = Mock()

        module = SimpleNamespace(
            Mission=Mission, angle_error=lambda a, b: a - b, mavutil=object()
        )
        with patch.dict(sys.modules, {"sim.mission": module}), patch.dict(
            os.environ,
            {
                "HOUSE_WORLD": "house-bookshelf",
                "HOUSE_INSTRUCTION": "Find the red box",
                "HOUSE_QWEN_ENDPOINT": "http://local",
            },
        ), patch(
            "uav_nav.navigation_plan.request_navigation_plan",
            return_value=[{"command": "Find the red box"}],
        ), patch(
            "uav_nav.grounding.choose", return_value={"choice": review}
        ):
            navigation.run()
        return instances[0]

    def test_rejected_plan_never_starts_simulation_or_motion(self):
        mission = self.run_with_fake_mission("reject")
        mission.startup.assert_not_called()
        mission.execute.assert_not_called()
        mission.close.assert_called_once()
        self.assertEqual(mission.reason, "navigation_requirements_not_preserved")

    def test_failure_lands_if_armed_and_always_closes(self):
        mission = self.run_with_fake_mission(
            "accept", RuntimeError("camera stale"), armed=True
        )
        mission.execute.assert_not_called()
        mission.land.assert_called_once()
        mission.close.assert_called_once()
        self.assertEqual(mission.reason, "camera stale")

    def test_accepted_plan_reaches_current_runner(self):
        mission = self.run_with_fake_mission("accept")
        mission.startup.assert_called_once()
        mission.execute.assert_called_once_with(None)
        mission.close.assert_called_once()
