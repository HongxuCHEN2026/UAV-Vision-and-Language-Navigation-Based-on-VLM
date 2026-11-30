"""Ground cross(target) in a marked measured passage; bypass uses grounded obstacle bounds."""

from dataclasses import asdict
import math
from pathlib import Path
from PIL import Image, ImageDraw
from .doorway import depth_wall_points, find_passages
from .goal_range import encode
from .grounding import choose
from .panorama import CAMERA_FOV, CAMERA_FORWARD_M, CAMERA_UP_M
from .geometry_nav import CLEARANCE, GeometryMap, cell, metric
from .mission_nav import reachable
import numpy as np


def relation(requirement):
    return {
        "crossed": "cross",
        "passed": "bypass",
        "near": "approach",
        "visible": "find",
        "heading": "rotate",
    }[requirement["until"][0]]


def marked_passage(passage, views):
    """Project the candidate into an actual posed view, without requiring depth on empty space."""
    options = []
    for index, view in enumerate(views):
        dn, de = np.subtract(passage.center, view["position"][:2])
        c, s = (math.cos(view["yaw"]), math.sin(view["yaw"]))
        forward, right = (dn * c + de * s - CAMERA_FORWARD_M, -dn * s + de * c)
        if forward <= 0.15:
            continue
        height, width = view["rgb"].shape[:2]
        focal = width / (2 * math.tan(CAMERA_FOV / 2))
        x, y = (
            width / 2 - 0.5 + focal * right / forward,
            height / 2 - 0.5 + focal * CAMERA_UP_M / forward,
        )
        if 12 <= x < width - 12 and 12 <= y < height - 12:
            options.append((abs(right / forward), index, (round(x), round(y))))
    if not options:
        return None
    _, index, point = min(options)
    indices = []
    for offset in (-math.pi / 3, 0, math.pi / 3):
        yaw = views[index]["yaw"] + offset
        chosen = min(
            range(len(views)),
            key=lambda i: abs(
                math.atan2(
                    math.sin(views[i]["yaw"] - yaw), math.cos(views[i]["yaw"] - yaw)
                )
            ),
        )
        if chosen not in indices:
            indices.append(chosen)
    height, width = views[index]["rgb"].shape[:2]
    image = Image.new("RGB", (width * len(indices), height))
    for panel, chosen in enumerate(indices):
        view = views[chosen]
        part = Image.fromarray(view["rgb"])
        draw = ImageDraw.Draw(part)
        focal = width / (2 * math.tan(CAMERA_FOV / 2))
        endpoints = []
        for side in (-1, 1):
            n = passage.center[0] - side * passage.width / 2 * math.sin(passage.heading)
            e = passage.center[1] + side * passage.width / 2 * math.cos(passage.heading)
            dn, de = (n - view["position"][0], e - view["position"][1])
            c, s = (math.cos(view["yaw"]), math.sin(view["yaw"]))
            forward, right = (dn * c + de * s - CAMERA_FORWARD_M, -dn * s + de * c)
            if forward > 0.1:
                px = max(
                    -width,
                    min(2 * width, round(width / 2 - 0.5 + focal * right / forward)),
                )
                py = round(height / 2 - 0.5 + focal * CAMERA_UP_M / forward)
                endpoints.append((px, py))
                draw.line((px, py - 35, px, py + 35), fill="#00ffff", width=3)
        if len(endpoints) == 2:
            draw.line((*endpoints[0], *endpoints[1]), fill="#00ffff", width=2)
        draw.text((5, 5), "CYAN: same gap, view " + str(chosen + 1), fill="#00ffff")
        image.paste(part, (panel * width, 0))
    point = (point[0] + indices.index(index) * width, point[1])
    return (encode(image), index, point)


def passage_route(mapping, position, passage, requirement, heading):
    """Require observed clearance to a stop beyond the aperture, not a partial waypoint."""
    dn, de = np.subtract(passage.center, position[:2])
    forward = dn * math.cos(heading) + de * math.sin(heading)
    right = -dn * math.sin(heading) + de * math.cos(heading)
    bearing = abs(math.atan2(right, forward))
    directed = (
        requirement["travel"] == "forward" or requirement["heading_deg"] is not None
    )
    if directed and (forward <= 0.3 or bearing > math.radians(35)):
        return {
            "status": "direction_incompatible",
            "bearing_deg": math.degrees(bearing),
        }
    allowed = {
        p
        for p in mapping.safe_cells()
        if abs(passage.offsets(metric(p))[0]) > 0.4
        or abs(passage.offsets(metric(p))[1]) <= passage.width / 2 - CLEARANCE
    }
    if cell(position) not in allowed:
        return {"status": "start_unverified"}
    reached = reachable(mapping, position, allowed)
    exits = [
        metric(p)
        for p in reached
        if 0.65 <= passage.offsets(metric(p))[0] <= 1.0
        and abs(passage.offsets(metric(p))[1]) <= passage.width / 2 - CLEARANCE
    ]
    if not exits:
        return {"status": "exit_route_unverified", "reachable_cells": len(reached)}
    goal = min(
        exits,
        key=lambda p: (abs(passage.offsets(p)[1]), abs(passage.offsets(p)[0] - 0.7)),
    )
    plan = mapping.plan(position, goal, allowed)
    if plan["status"] != "ready" or not any(
        (
            passage.crossed_between(a, b, CLEARANCE)
            for a, b in zip(plan["path"], plan["path"][1:])
        )
    ):
        return {"status": "aperture_route_unverified"}
    return {
        "status": "ready",
        "goal": goal,
        "path": plan["path"],
        "bearing_deg": math.degrees(bearing),
    }


def ground_passage(
    request,
    endpoint,
    key,
    instruction,
    requirement,
    views,
    position,
    heading,
    crossed_regions,
    previous=None,
    detect=find_passages,
    mapping=None,
    checks=None,
    validate=passage_route,
):
    """Bind a named passage before crossing; never treat a solid-object surface as its opening."""
    if mapping is None:
        mapping = GeometryMap()
        for view in views:
            mapping.observe(view["position"], view["yaw"], view["depth"])
    points = np.concatenate(
        [depth_wall_points(v["depth"], v["position"][:2], v["yaw"]) for v in views]
    )
    headings = (
        [heading]
        if requirement["travel"] == "forward" or requirement["heading_deg"] is not None
        else [heading + math.radians(a) for a in range(0, 360, 45)]
    )
    candidates = []
    for direction in headings:
        for candidate in detect(points, position[:2], direction):
            if any((math.dist(candidate.center, p.center) < 0.8 for p in candidates)):
                continue
            if (
                previous is not None
                and math.dist(candidate.center, previous["center"]) > 0.8
            ):
                continue
            if any(
                (
                    math.dist(candidate.center, p["center"]) < 0.8
                    for p in crossed_regions
                )
            ):
                continue
            candidates.append(candidate)
    for number, candidate in enumerate(candidates, 1):
        validation = validate(mapping, position, candidate, requirement, heading)
        if checks is not None:
            checks.append(
                {
                    "candidate": asdict(candidate),
                    "position": tuple(position),
                    "validation": validation,
                }
            )
        if validation["status"] != "ready":
            continue
        marked = marked_passage(candidate, views)
        if marked is None:
            continue
        raw, index, point = marked
        image = f"{key}-passage-{number}.png"
        Path(image).write_bytes(raw)
        answer = choose(
            request,
            endpoint,
            f"{key}-passage-{number}",
            {
                "instruction": instruction,
                "relation": "cross",
                "target": requirement["target"],
                "candidate": asdict(candidate),
                "point_px": point,
                "validated_free_route": {
                    k: v for k, v in validation.items() if k != "path"
                },
                "question": "Does the gap BETWEEN the CYAN end marks match the passage named by target, including its attributes and relations? The cyan line spans measured empty space at flight height. Objects visible BEHIND that span are background, not necessarily a blockage: depth has verified clearance through and beyond this plane. Judge the gap and its boundaries. It must be a bounded passage through empty space, such as a doorway, archway or gap between obstacles. A solid object, an entire room or an extended corridor is not this planar passage. Reject uncertain identity, blocked apertures, wrong passages or unsupported target types.",
            },
            [
                (
                    "match",
                    "The marked traversable passage matches the complete target description.",
                ),
                ("different", "Wrong passage, blocked passage, or uncertain identity."),
                (
                    "unsupported",
                    "The target is solid or is not a bounded planar passage.",
                ),
            ],
            raw,
        )
        if answer["choice"] == "unsupported":
            raise RuntimeError("navigation_cross_target_unsupported")
        if answer["choice"] not in ("match", "different"):
            raise ValueError("Unknown passage grounding response")
        if answer["choice"] == "match":
            return (
                candidate,
                {
                    "target": requirement["target"],
                    "relation": "cross",
                    **asdict(candidate),
                    "image": image,
                    "view": index + 1,
                    "point_px": point,
                    "frame_sim_s": views[index]["frame_sim_s"],
                    "validation": validation,
                    "grounding": answer,
                },
            )
    return (None, None)
