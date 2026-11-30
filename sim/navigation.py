"""Closed-loop RGB-D language navigation in the existing Gazebo house."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import math
import os
from pathlib import Path
import time
import uuid
import numpy as np
from PIL import Image

STEP = 0.65
BUFFER = 0.4
PANORAMA_RETURN_HEADING_LIMIT_DEG = 10.0
SIM_LIMIT_S = 300
WALL_LIMIT_S = 420
MIN_REGION_DEPTH_M = 0.2
LOOP_METHOD = "qwen-loop"


def clearance(depth, degrees=0, *, allow_no_return=False):
    h, w = depth.shape
    focal = w / (2 * math.tan(1.25 / 2))
    angle = math.radians(degrees)
    col = round(w / 2 + focal * math.tan(angle))
    margin = int(w * 0.12)
    central = depth[
        h * 36 // 100 : h * 64 // 100, max(0, col - margin) : min(w, col + margin)
    ]
    valid = np.isfinite(central) & (central > 0.08)
    if allow_no_return:
        valid |= np.isposinf(central)
    if np.isneginf(central).any() or np.mean(valid) < 0.6:
        return 0.0
    valid = np.isfinite(depth) & (depth > 0.08)
    d = np.where(valid, depth, 0.0)
    side = d * (np.arange(w) + 0.5 - w / 2) / focal
    vertical = d * (np.arange(h)[:, None] + 0.5 - h / 2) / focal
    forward = d * math.cos(angle) + side * math.sin(angle)
    lateral = side * math.cos(angle) - d * math.sin(angle)
    hits = forward[
        valid & (forward > 0.08) & (np.abs(lateral) < 0.52) & (np.abs(vertical) < 0.28)
    ]
    if hits.size:
        return float(np.min(hits))
    return 8.0 if allow_no_return and np.isposinf(central).any() else 0.0


def encode(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def heading_after(yaw, degrees):
    target = yaw + math.radians(degrees)
    return math.atan2(math.sin(target), math.cos(target))


def run():
    from .mission import Mission, angle_error, mavutil

    class ClosedLoop(Mission):

        def contact(self, message):
            before = set(self.contacts)
            super().contact(message)
            for pair in self.contacts - before:
                self.event(
                    "contact",
                    collision_pair=list(pair),
                    phase=getattr(self, "contact_phase", "flight"),
                    position_ned_m=getattr(self, "position", None),
                    world_pose=getattr(self, "audit_drone", None),
                )

        def audit_pose(self, message):
            super().audit_pose(message)
            if (
                getattr(self, "method", None) == LOOP_METHOD
                and self.audit_drone is not None
                and (self.sim >= getattr(self, "next_mission_audit", 0.0))
            ):
                self.event("mission_audit_pose", world_pose=self.audit_drone)
                self.next_mission_audit = self.sim + 0.2

        def land(self, *args, **kwargs):
            self.contact_phase = "landing"
            try:
                result = super().land(*args, **kwargs)
            except Exception:
                self.contact_phase = "landing_unverified"
                raise
            self.contact_phase = "landed"
            return result

        def guard(self):
            self.drain()
            if (
                getattr(self, "method", None) == LOOP_METHOD
                and self.audit_drone is not None
                and (self.sim >= getattr(self, "next_mission_audit", 0.0))
            ):
                self.event("mission_audit_pose", world_pose=self.audit_drone)
                self.next_mission_audit = self.sim + 0.2
            if self.contacts:
                raise RuntimeError("contact")
            if not self.armed() or self.heartbeat.custom_mode >> 16 & 255 != 6:
                raise RuntimeError("offboard_lost")
            if time.monotonic() - self.position_wall >= 1:
                raise RuntimeError("pose_stale")
            if self.sim - self.flight_start >= getattr(
                self, "sim_limit", SIM_LIMIT_S
            ) or time.monotonic() - self.flight_wall >= getattr(
                self, "wall_limit", WALL_LIMIT_S
            ):
                raise RuntimeError("mission_timeout")
            if (
                self.frame is None
                or self.depth is None
                or self.sim - self.frame[0] > 0.65
                or (self.sim - self.depth[0] > 0.65)
            ):
                raise RuntimeError("camera_stale")
            self.perceive(False)

        def settle(
            self,
            target,
            check_forward=False,
            position_tolerance=0.11,
            *,
            allow_no_return=False,
        ):
            deadline = time.monotonic() + 12
            since = None
            while time.monotonic() < deadline:
                self.guard()
                remaining = math.dist(self.position[:2], target[:2])
                if check_forward:
                    heading_error = angle_error(target[3], self.attitude)
                    direction = math.degrees(heading_error) if allow_no_return else 0.0
                    if (
                        abs(heading_error) > 0.21
                        or clearance(
                            self.depth[1], direction, allow_no_return=allow_no_return
                        )
                        < remaining + self.forward_buffer
                    ):
                        self.setpoint(*self.position[:2], self.down, self.attitude)
                        return "depth_veto"
                self.setpoint(*target)
                arrived = (
                    remaining < position_tolerance
                    and abs(self.position[2] - target[2]) < 0.17
                    and (abs(angle_error(target[3], self.attitude)) < 0.085)
                    and (math.hypot(*self.velocity[:2]) < 0.12)
                )
                if arrived:
                    if since is None:
                        since = self.sim
                    elif self.sim - since >= 0.35:
                        return "reached"
                else:
                    since = None
                time.sleep(0.08)
            return "action_timeout"

        def observe(self):
            hold = (
                *getattr(self, "navigation_hold", self.position[:2]),
                self.down,
                self.attitude,
            )
            after = self.sim
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                self.guard()
                self.setpoint(*hold)
                stamp, rgb = self.frame
                depth_stamp, depth = self.depth
                if stamp > after and abs(stamp - depth_stamp) <= 0.08:
                    return (stamp, rgb, depth)
                time.sleep(0.075)
            raise RuntimeError("no_fresh_rgbd_pair")

        def scan_panorama(self, key):
            from uav_nav.panorama import compose, yaw_offset

            self.phase = "vln_panorama"
            origin = getattr(self, "navigation_hold", self.position[:2])
            stamp, rgb, depth = self.observe()
            reference = self.attitude
            views = []
            headings = range(0, 360, 30)
            for index, offset in enumerate(headings, 1):
                if offset:
                    result = self.settle(
                        (*origin, self.down, heading_after(reference, offset))
                    )
                    if result != "reached":
                        raise RuntimeError(f"panorama_view_{index}_{result}")
                    stamp, rgb, depth = self.observe()
                if math.dist(self.position[:2], origin) > 0.16:
                    raise RuntimeError("panorama_hover_drift")
                if max(abs(self.roll), abs(self.pitch)) > 0.04:
                    raise RuntimeError("geometry_scan_not_level")
                view = {
                    "rgb": rgb,
                    "depth": depth,
                    "yaw": self.attitude,
                    "position": self.position,
                    "frame_sim_s": stamp,
                }
                views.append(view)
                image = f"{key}-view-{index}.png"
                depth_path = f"{key}-view-{index}-depth.npy"
                Path(image).write_bytes(encode(rgb))
                np.save(depth_path, depth, allow_pickle=False)
                self.event(
                    "panorama_view",
                    decision=key,
                    view=index,
                    planned_deg=offset,
                    measured_deg=yaw_offset(view["yaw"], reference),
                    image=image,
                    depth_image=depth_path,
                    frame_sim_s=stamp,
                    yaw_rad=view["yaw"],
                    position_ned_m=view["position"][:2],
                    down_m=view["position"][2],
                )
            result = self.settle((*origin, self.down, reference))
            if result != "reached":
                raise RuntimeError(f"panorama_return_{result}")
            forward = self.observe()
            error = yaw_offset(self.attitude, reference)
            drift = math.dist(self.position[:2], origin)
            if abs(error) > PANORAMA_RETURN_HEADING_LIMIT_DEG or drift > 0.16:
                self.event(
                    "panorama_return_rejected",
                    decision=key,
                    return_offset_deg=error,
                    return_drift_m=drift,
                )
                raise RuntimeError("panorama_return_pose_unverified")
            display_views = views[::2]
            goal_raw, points = compose(
                display_views,
                reference,
                clearance,
                STEP + self.forward_buffer,
                MIN_REGION_DEPTH_M,
                show_waypoints=False,
            )
            raw = goal_raw
            path = f"{key}-panorama.png"
            Path(path).write_bytes(raw)
            self.event(
                "panorama_ready",
                decision=key,
                reference_yaw_rad=reference,
                return_offset_deg=error,
                image=path,
                sha256=hashlib.sha256(raw).hexdigest(),
                waypoint_overlays=False,
                waypoint_marker_layout=None,
                scan_seconds=round(forward[0] - views[0]["frame_sim_s"], 3),
            )
            return (forward, raw, points, views, goal_raw)

        def execute(self, tasks):
            self.method = "qwen-loop"
            from uav_nav.navigation_loop import SIM_LIMIT, WALL_LIMIT

            self.sim_limit, self.wall_limit = (SIM_LIMIT, WALL_LIMIT)
            self.forward_buffer = BUFFER
            instruction = os.environ["HOUSE_INSTRUCTION"]
            self.event(
                "vln_config",
                method=self.method,
                instruction=instruction,
                step_m=STEP,
                obstacle_buffer_m=self.forward_buffer,
                waypoint_standoff_m=None,
                panorama_return_heading_limit_deg=PANORAMA_RETURN_HEADING_LIMIT_DEG,
                scan_deg=360,
                decision_limit=120,
                sim_limit_s=self.sim_limit,
                wall_limit_s=self.wall_limit,
                decision_trigger="six yaw-tagged views per point selection",
            )
            hold = (*self.origin, self.attitude)
            until = time.monotonic() + 2
            deadline = until + 25
            next_command = 0.0
            while time.monotonic() < until or not self.armed():
                self.drain()
                self.perceive(False)
                self.setpoint(*hold)
                now = time.monotonic()
                if now >= deadline:
                    raise RuntimeError("not_armed")
                if (
                    now >= until
                    and now >= next_command
                    and self.fresh_mag(self.gz_mag)
                    and self.fresh_mag(self.px4_mag)
                ):
                    if self.heartbeat.custom_mode >> 16 & 255 == 6:
                        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
                    else:
                        self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE, 1, 6)
                    next_command = now + 1
                time.sleep(0.1)
            self.flight_start, self.flight_wall = (self.sim, time.monotonic())
            self.down = self.origin[2] - 1.5
            self.phase = "takeoff"
            self.event("phase", phase=self.phase, yaw=self.attitude)
            if self.settle((*self.origin[:2], self.down, self.attitude)) != "reached":
                raise RuntimeError("takeoff_timeout")
            self.planner = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
            from uav_nav.navigation_loop import execute

            return execute(self, clearance)

    os.environ["GZ_PARTITION"] = "agv_" + uuid.uuid4().hex
    scenario = os.environ.get("HOUSE_WORLD", "house-bookshelf")
    if scenario not in ("house", "house-bookshelf"):
        raise ValueError("Unknown house scenario")
    with ExitStack() as stack:
        mission = ClosedLoop(scenario, stack)
        try:
            tasks = None
            from uav_nav.navigation_plan import request_navigation_plan
            from uav_nav.client import evaluate as checked_evaluate
            from uav_nav.grounding import choose

            instruction = os.environ["HOUSE_INSTRUCTION"]
            mission.navigation_requirements = request_navigation_plan(
                os.environ["HOUSE_QWEN_ENDPOINT"], instruction
            )
            review = choose(
                checked_evaluate,
                os.environ["HOUSE_QWEN_ENDPOINT"],
                "navigation-plan-review",
                {
                    "instruction": instruction,
                    "requirements": mission.navigation_requirements,
                    "question": "Does this plan preserve EVERY requested action, order, direction, number, target attribute and condition without inventing requirements? Reject omitted or unsupported requirements.",
                },
                [
                    ("accept", "All requirements are represented faithfully."),
                    ("reject", "Something is missing, altered or unsupported."),
                ],
            )
            mission.event(
                "navigation_requirements",
                instruction=instruction,
                requirements=mission.navigation_requirements,
                review=review,
            )
            if review["choice"] != "accept":
                raise ValueError("navigation_requirements_not_preserved")
            mission.startup()
            mission.execute(tasks)
        except Exception as exc:
            mission.outcome, mission.reason = ("aborted", str(exc))
            mission.event("error", reason=str(exc), exception_type=type(exc).__name__)
            if mission.armed():
                try:
                    mission.land()
                except Exception as landing_error:
                    mission.event("landing_error", reason=str(landing_error))
        finally:
            mission.close()


if __name__ == "__main__":
    run()
