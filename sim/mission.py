import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.contacts_pb2 import Contacts
from gz.msgs10.image_pb2 import Image
from gz.msgs10.magnetometer_pb2 import Magnetometer
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node
import numpy as np
from PIL import Image as PillowImage
from pymavlink import mavutil
from .world import MODELS, PX4, world_name, write_world

NED = mavutil.mavlink.MAV_FRAME_LOCAL_NED
POSITION_YAW = 8 | 16 | 32 | 64 | 128 | 256 | 2048


def seconds(stamp):
    return stamp.sec + stamp.nsec * 1e-09


def has_red_component(mask, minimum=12):
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        pending = [remaining.pop()]
        size = 0
        while pending:
            y, x = pending.pop()
            size += 1
            if size >= minimum:
                return True
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
    return False


def angle_error(target, actual):
    return math.atan2(math.sin(target - actual), math.cos(target - actual))


class Mission:

    def __init__(self, scenario, stack):
        self.scenario = scenario
        self.world_name = world_name(scenario)
        self.stack = stack
        self.start = time.monotonic()
        self.sim = 0.0
        self.frames = 0
        self.camera_start = None
        self.search_seconds = None
        self.frame = None
        self.depth = None
        self.contacts = set()
        self.audit_north = None
        self.audit_drone = None
        self.accepted_rgb = None
        self.found_north = None
        self.processes = []
        self.planner = None
        self.mav = None
        self.next_heartbeat = 0.0
        self.position_wall = None
        self.gz_mag = None
        self.px4_mag = None
        self.position = self.attitude = self.heartbeat = self.landed = None
        self.events = stack.enter_context(open("events.jsonl", "w", encoding="utf-8"))
        self.trajectory = csv.writer(
            stack.enter_context(open("trajectory.csv", "w", newline=""))
        )
        self.trajectory.writerow(["sim_s", "north_m", "east_m", "down_m", "yaw_rad"])
        self.node = Node()
        self.subscribe(Clock, f"/world/{self.world_name}/clock", self.clock)
        self.subscribe(Pose_V, f"/world/{self.world_name}/pose/info", self.audit_pose)
        self.subscribe(
            Magnetometer,
            f"/world/{self.world_name}/model/agv_x500/link/base_link/sensor/magnetometer_sensor/magnetometer",
            self.magnetometer,
        )
        self.subscribe(Image, "/agv/rgbd/image", self.rgb)
        self.subscribe(Image, "/agv/rgbd/depth_image", self.depth_image)
        for topic in write_world(scenario):
            self.subscribe(Contacts, topic, self.contact)
        Path("frames").mkdir()
        self.phase = "startup"
        self.outcome = "aborted"
        self.reason = "startup_failed"
        self.room = None
        self.origin = None

    def subscribe(self, message, topic, callback):
        if not self.node.subscribe(message, topic, callback):
            raise RuntimeError(f"Cannot subscribe to {topic}")

    def clock(self, message):
        self.sim = seconds(message.sim)

    def audit_pose(self, message):
        for pose in message.pose:
            if pose.name == "agv_x500":
                self.audit_north = pose.position.y
                p, q = (pose.position, pose.orientation)
                self.audit_drone = (self.sim, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
                break

    def magnetometer(self, message):
        field = message.field_tesla
        vector = (field.x, field.y, field.z)
        if all(map(math.isfinite, vector)) and math.hypot(*vector) > 0:
            self.gz_mag = (time.monotonic(), vector)

    @staticmethod
    def fresh_mag(sample):
        return sample is not None and time.monotonic() - sample[0] < 1

    def rgb(self, message):
        if len(message.data) == message.width * message.height * 3:
            frame = np.frombuffer(message.data, dtype=np.uint8).reshape(
                message.height, message.width, 3
            )
            self.frame = (seconds(message.header.stamp), frame)

    def depth_image(self, message):
        if len(message.data) == message.width * message.height * 4:
            depth = np.frombuffer(message.data, dtype="<f4").reshape(
                message.height, message.width
            )
            self.depth = (seconds(message.header.stamp), depth)

    def contact(self, message):
        for contact in message.contact:
            names = sorted((contact.collision1.name, contact.collision2.name))
            if any(("agv_x500" in name for name in names)):
                self.contacts.add(tuple(names))

    def event(self, kind, **details):
        print(
            json.dumps({"sim_s": self.sim, "event": kind, **details}),
            file=self.events,
            flush=True,
        )

    def spawn(self, label, command, env, cwd="."):
        log = self.stack.enter_context(open(f"{label}.log", "wb"))
        self.processes.append(
            (
                label,
                subprocess.Popen(
                    command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT
                ),
            )
        )

    def drain(self):
        while (message := self.mav.recv_match(blocking=False)) is not None:
            if message.get_srcSystem() != 1:
                continue
            kind = message.get_type()
            if kind == "LOCAL_POSITION_NED":
                if all(
                    (
                        math.isfinite(value)
                        for value in (message.x, message.y, message.z)
                    )
                ):
                    self.position = (message.x, message.y, message.z)
                    self.velocity = (message.vx, message.vy, message.vz)
                    self.position_wall = time.monotonic()
                    if self.attitude is not None:
                        self.trajectory.writerow(
                            [round(self.sim, 3), *self.position, self.attitude]
                        )
            elif kind == "ATTITUDE":
                self.attitude = message.yaw
                self.roll, self.pitch = (message.roll, message.pitch)
            elif kind == "HEARTBEAT":
                self.heartbeat = message
            elif kind == "EXTENDED_SYS_STATE":
                self.landed = (
                    message.landed_state == mavutil.mavlink.MAV_LANDED_STATE_ON_GROUND
                )
            elif kind == "HIGHRES_IMU" and message.fields_updated & 448 == 448:
                vector = (message.xmag, message.ymag, message.zmag)
                if all(map(math.isfinite, vector)) and math.hypot(*vector) > 0:
                    self.px4_mag = (time.monotonic(), vector)
            elif kind == "STATUSTEXT":
                self.event("px4_status", text=message.text)
            elif kind == "COMMAND_ACK":
                self.event(
                    "command_ack", command=message.command, result=message.result
                )
        now = time.monotonic()
        if self.heartbeat and now >= self.next_heartbeat:
            self.mav.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                0,
            )
            self.next_heartbeat = now + 1

    def wait(self, check, timeout, error):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for label, proc in self.processes:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"{label} exited with {proc.returncode}; see {label}.log"
                    )
            if self.mav is not None:
                self.drain()
            if check():
                return
            time.sleep(0.03)
        raise TimeoutError(error)

    def command(self, command, *params):
        self.mav.mav.command_long_send(
            1, 1, command, 0, *params, *[0] * (7 - len(params))
        )

    def startup(self):
        env = dict(
            os.environ,
            GZ_SIM_RESOURCE_PATH=str(MODELS),
            GZ_SIM_SYSTEM_PLUGIN_PATH=str(
                PX4 / "build/px4_sitl_default/src/modules/simulation/gz_plugins"
            ),
        )
        self.spawn(
            "gazebo",
            [
                "gz",
                "sim",
                "-r",
                "-s",
                "--headless-rendering",
                "--force-version",
                "8",
                str(Path("world.sdf").resolve()),
            ],
            env,
        )
        self.wait(lambda: self.sim >= 1, 75, "Gazebo clock unavailable")
        self.wait(
            lambda: self.frame is not None and self.depth is not None,
            45,
            "RGB-D frames unavailable",
        )
        self.wait(
            lambda: self.fresh_mag(self.gz_mag), 15, "Gazebo compass stream unavailable"
        )
        self.event("gazebo_compass_ready", field=list(self.gz_mag[1]))
        self.mav = mavutil.mavlink_connection(
            "udpin:127.0.0.1:14540", source_system=245
        )
        build = PX4 / "build/px4_sitl_default"
        Path("rootfs").mkdir()
        env.update(
            PX4_SYS_AUTOSTART="4001",
            PX4_GZ_STANDALONE="1",
            PX4_GZ_WORLD=self.world_name,
            PX4_GZ_MODEL_NAME="agv_x500",
            PX4_PARAM_COM_RC_IN_MODE="4",
            PX4_PARAM_NAV_DLL_ACT="0",
            PX4_PARAM_COM_OF_LOSS_T="0.5",
            PX4_PARAM_COM_OBL_RC_ACT="4",
            PX4_PARAM_MPC_XY_VEL_MAX="0.5",
            PX4_PARAM_MPC_XY_CRUISE="0.5",
            PX4_PARAM_COM_DISARM_LAND="2",
        )
        self.spawn(
            "px4", [str(build / "bin/px4"), "-d", str(build / "etc")], env, "rootfs"
        )
        self.wait(lambda: self.heartbeat is not None, 45, "PX4 heartbeat unavailable")
        for name, hz in (
            ("LOCAL_POSITION_NED", 10),
            ("ATTITUDE", 10),
            ("EXTENDED_SYS_STATE", 5),
            ("HIGHRES_IMU", 10),
        ):
            msg_id = getattr(mavutil.mavlink, "MAVLINK_MSG_ID_" + name)
            self.command(
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 1000000 / hz
            )
        self.wait(
            lambda: self.position is not None
            and self.attitude is not None
            and (self.landed is True),
            75,
            "PX4 local pose or landed state unavailable",
        )

        def compass_ready():
            return self.fresh_mag(self.gz_mag) and self.fresh_mag(self.px4_mag)

        try:
            self.wait(compass_ready, 20, "Compass readiness timed out before arming")
        except TimeoutError:
            self.event(
                "compass_readiness_timeout",
                gazebo_fresh=self.fresh_mag(self.gz_mag),
                px4_fresh=self.fresh_mag(self.px4_mag),
            )
            raise
        self.event("px4_compass_ready", field_gauss=list(self.px4_mag[1]))
        self.origin = self.position
        self.flight_start = self.sim
        self.flight_wall = time.monotonic()
        self.last_frame = -1.0
        self.event("ready", origin=self.origin)

    def setpoint(self, north, east, down, yaw, velocity=None):
        mask = POSITION_YAW if velocity is None else POSITION_YAW & ~(8 | 16 | 32)
        vn, ve, vd = velocity if velocity is not None else (0, 0, 0)
        self.mav.mav.set_position_target_local_ned_send(
            0, 1, 1, NED, mask, north, east, down, vn, ve, vd, 0, 0, 0, yaw, 0
        )

    def perceive(self, scan):
        if self.frame is None or self.depth is None:
            return (None, False)
        timestamp, rgb = self.frame
        depth_time, depth = self.depth
        if timestamp <= self.last_frame or abs(timestamp - depth_time) > 0.08:
            return (None, False)
        self.last_frame = timestamp
        self.accepted_rgb = rgb
        if self.camera_start is None:
            self.camera_start = timestamp
        self.frames += 1
        PillowImage.fromarray(rgb).save(f"frames/{self.frames:06d}.jpg", quality=82)
        h, w = depth.shape
        patch = depth[42 * h // 120 : 78 * h // 120, 60 * w // 160 : 100 * w // 160]
        valid = patch[np.isfinite(patch) & (patch > 0.08)]
        clearance = float(np.percentile(valid, 10)) if valid.size else math.inf
        if not scan:
            return (clearance, False)
        red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
        mask = (red > 100) & (red > 1.6 * green) & (red > 1.6 * blue)
        mask &= np.isfinite(depth) & (depth > 0.15) & (depth < 2.5)
        detected = has_red_component(mask)
        if detected:
            self.event(
                "marker_frame",
                frame=self.frames,
                phase=self.phase,
                depth_m=float(np.median(depth[mask])),
            )
        return (clearance, detected)

    def armed(self):
        return bool(
            self.heartbeat
            and self.heartbeat.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
        )

    def land(self, request=True):
        self.event("landing", request=request)
        next_request = 0.0

        def on_ground():
            nonlocal next_request
            self.perceive(False)
            if self.landed and (not self.armed()):
                return True
            now = time.monotonic()
            if request and now >= next_request:
                self.command(
                    mavutil.mavlink.MAV_CMD_NAV_LAND,
                    0,
                    0,
                    0,
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                )
                next_request = now + 1
            return False

        self.wait(on_ground, 45, "Landing/disarm could not be verified")
        self.event("landed")

    def abort(self, reason):
        self.outcome, self.reason = ("aborted", reason)
        self.event("abort", reason=reason, contacts=sorted(self.contacts))
        self.land()

    def close(self):
        for _, proc in reversed(self.processes):
            if proc.poll() is None:
                proc.terminate()
        for _, proc in reversed(self.processes):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        sim_duration = self.sim
        wall_duration = time.monotonic() - self.start
        if self.frames:
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-framerate",
                    "8",
                    "-i",
                    "frames/%06d.jpg",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "rgb.mp4",
                ],
                check=True,
            )
        versions = subprocess.check_output(
            [
                "dpkg-query",
                "-W",
                "gz-harmonic",
                "libgz-sim8",
                "python3-gz-transport13",
                "python3-gz-msgs10",
            ],
            text=True,
        ).splitlines()
        summary = dict(
            scenario=self.scenario,
            outcome=self.outcome,
            reason=self.reason,
            room=self.room,
            collision_count=len(self.contacts),
            landed=bool(self.landed and (not self.armed())),
            rgb_frames=self.frames,
            search_seconds=self.search_seconds,
            found_world_north_m=self.found_north,
            recorded_rgb_hz=(
                (self.frames - 1) / (self.last_frame - self.camera_start)
                if self.frames > 1
                else 0
            ),
            sim_seconds=sim_duration,
            wall_seconds=wall_duration,
            sim_realtime_factor=sim_duration / wall_duration,
            px4_commit="d6f12ad1c4f70ad3230afd7d86e971421e02fef4",
            gazebo_packages=versions,
        )
        Path("summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
