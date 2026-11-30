"""Ordered language navigation with measured completion and bounded recovery."""

import base64
from collections import deque
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from .client import evaluate
from .doorway import depth_wall_points, find_opening
from .geometry_nav import CELL, CLEARANCE, GeometryMap, cell, metric
from .grounding import ObjectMemory, choose, destinations, observe_object, select_destination
from .panorama import CAMERA_FOV, verified_step
from .occupancy import CARDINAL


SIM_LIMIT = 1500
WALL_LIMIT = 1800
RECOVERY_LIMIT = 6


def mission_limits(tasks):
    return (3600, 4500, 100) if any(t["kind"] == "search_forward" for t in tasks) else (SIM_LIMIT, WALL_LIMIT, 44)


def surface_distance(observed, views):
    evidence = observed["evidence"]
    h,w = views[observed["view"]-1]["depth"].shape
    x,y = evidence["point_px"]
    focal = w/(2*math.tan(CAMERA_FOV/2))
    return evidence["range_m"]*math.sqrt(1+((x+.5-w/2)/focal)**2+((y+.5-h/2)/focal)**2)


def landmark_phrase(request, endpoint, task, key):
    phrases = []
    for part in re.split(r"\b(?:around|through|past|until|towards?|on|beside|near|behind|of|with|to|in|at)\b",
                         task["command"], flags=re.I):
        part = re.sub(r"^(?:fly|go|move|find|locate|observe|approach|stop)\b\s*", "",
                      part.strip(), flags=re.I).strip(" .,!;")
        if part and part not in phrases:
            phrases.append(part)
    answer = choose(request, endpoint, key,
                    {"command":task["command"], "question":"Select the physical OBJECT acted on by "
                     "this command. Preserve its color and other identifying attributes. Do not select "
                     "its support, the side/direction, open space, or a pronoun."},
                    [(f"phrase_{i}",phrase) for i,phrase in enumerate(phrases,1)] +
                    [("uncertain","No clear target object phrase.")])
    if answer["choice"] == "uncertain":
        raise ValueError("Unclear command landmark")
    return phrases[int(answer["choice"].split("_")[1])-1]


def classify_tasks(request, endpoint, instruction, tasks):
    result = []
    kinds = [("cross", "Cross the opening straight ahead and stop on its far side."),
             ("cross_right", "Turn right, align with the opening on the right, and cross into the next room."),
             ("turn_back", "Turn back / turn around in place to face the opposite route direction (180 degrees), then stop. No forward flight."),
             ("bypass_right", "Move around the right side of the named obstacle until past it."),
             ("bypass_left", "Move around the left side of the named obstacle until past it."),
             ("find", "Find and visually identify the named object."),
             ("search_forward", "Keep exploring forward through successive observed wall openings UNTIL the named target is visually identified. Repeat observation and crossing as needed; do not approach the target yet."),
             ("approach", "Approach the named object through free space."),
             ("unsupported", "Any other motion, explicit distance/angle, or combined unfinished actions.")]
    for index, task in enumerate(tasks, 1):
        answer = choose(request, endpoint, f"mission-type-{index}",
                        {"full_instruction": instruction, "active_command": task,
                         "question": "Classify only this active command, preserving its side and actions. "
                         "Do not classify later commands. Select unsupported for a command that needs "
                         "multiple different motion types or a numeric distance/angle not represented here."}, kinds)
        if answer["choice"] == "unsupported":
            raise ValueError(f"Unsupported mission command {index}")
        record = {**task, "kind": answer["choice"]}
        if record["kind"] == "turn_back" and not re.search(
                r"\b(?:turn\s+(?:back|around)|(?:turn|rotate)\b[^.!?;]*(?:\b180\b|\bopposite\b)|"
                r"half[- ]turn|reverse\s+(?:the\s+)?(?:heading|direction|orientation))\b",
                task["command"], re.I):
            raise ValueError(f"Mission command {index} has no explicit heading reversal")
        if record["kind"] == "turn_back" and re.search(
                r"\b(?:fly|move|travel|go|return|backtrack|cross|pass)\b", task["command"], re.I):
            raise ValueError(f"Mission command {index} combines heading reversal with translation")
        explicit_turn = re.search(r"\bturn\s+(right|left)\b", task["command"], re.I)
        if explicit_turn and (explicit_turn[1].lower() != "right" or record["kind"] != "cross_right"):
            raise ValueError(f"Mission command {index} lost its explicit turn")
        if re.search(r"\bturn\s+(?:back|around)\b", task["command"], re.I) and record["kind"] != "turn_back":
            raise ValueError(f"Mission command {index} lost its explicit turn back")
        if record["kind"] in ("cross", "cross_right"):
            record.update(kind="cross", direction="right" if record["kind"] == "cross_right" else "ahead")
        if record["kind"] not in ("cross", "turn_back"):
            record["landmark"] = landmark_phrase(request, endpoint, task, f"mission-landmark-{index}")
        result.append(record)
    return result


class Progress:
    def __init__(self, tasks):
        self.tasks = [{**task, "status": "pending", "recoveries": []} for task in tasks]
        self.index = 0

    def enter(self, position, heading):
        task = self.tasks[self.index]
        task.update(status="active", entry_position=list(position), entry_heading=heading)
        if task["kind"] == "cross":
            task["crossing_heading"] = heading + (math.pi/2 if task.get("direction") == "right" else 0)
        elif task["kind"] == "turn_back":
            task["target_heading"] = math.atan2(math.sin(heading+math.pi), math.cos(heading+math.pi))
        return task

    def recover(self, reason, position):
        task = self.tasks[self.index]
        task["recoveries"].append({"reason": reason, "position": list(position)})
        return len(task["recoveries"]) <= RECOVERY_LIMIT

    def complete(self, evidence):
        task = self.tasks[self.index]
        required = {"cross": ("crossed", "clear_of_plane"),
                    "turn_back": ("opposite_heading", "position_held"),
                    "bypass_right": ("passed_on_required_side", "visual_confirmed"),
                    "bypass_left": ("passed_on_required_side", "visual_confirmed"),
                    "find": ("fresh_identity",),
                    "search_forward": ("fresh_identity",),
                    "approach": ("fresh_identity", "range_below_half_metre", "approach_motion")}[task["kind"]]
        if task["status"] != "active" or not all(evidence.get(k) is True for k in required):
            raise ValueError("Cannot complete an unverified mission step")
        task.update(status="completed", evidence=evidence)
        self.index += 1

    @property
    def done(self):
        return self.index == len(self.tasks)

    def snapshot(self):
        return {"active_index": self.index, "mission_completed": self.done, "tasks": self.tasks}


def offsets(point, heading):
    n, e = point[:2]
    c, s = math.cos(heading), math.sin(heading)
    return n*c + e*s, -n*s + e*c


def coordinates(forward, right, heading):
    c, s = math.cos(heading), math.sin(heading)
    return forward*c - right*s, forward*s + right*c


def object_bounds(mapping, record, heading):
    """Connected measured obstacle returns near a visually grounded surface."""
    if not mapping.occupied:
        return None
    anchor = record["observations"][0]["position_ned_m"][:2]
    seed = min(mapping.occupied, key=lambda p: math.dist(metric(p), anchor))
    if math.dist(metric(seed), anchor) > .6:
        return None
    seen, queue = {seed}, deque([seed])
    while queue:
        n, e = queue.popleft()
        for dn in range(-2, 3):
            for de in range(-2, 3):
                other = (n+dn, e+de)
                if other in mapping.occupied and other not in seen:
                    seen.add(other)
                    queue.append(other)
        if len(seen) > 600:
            return None
    points = np.array([offsets(metric(p), heading) for p in seen])
    lo, hi = points.min(axis=0), points.max(axis=0)
    if len(points) < 4 or max(hi-lo) > 3.5:
        return None
    return {"forward_min": float(lo[0]-.05), "forward_max": float(hi[0]+.05),
            "right_min": float(lo[1]-.05), "right_max": float(hi[1]+.05),
            "heading": heading, "observed_cells": len(seen)}


def bypass_candidate(mapping, point, entry, heading):
    if offsets(point,heading)[0] <= offsets(entry,heading)[0]+.3:
        return False
    return object_bounds(mapping,{"observations":[{"position_ned_m":point}]},heading) is not None


def bypass_allowed(point, bounds, side):
    f, r = offsets(point, bounds["heading"])
    if bounds["forward_min"] - CLEARANCE <= f <= bounds["forward_max"] + CLEARANCE:
        return r >= bounds["right_max"] + CLEARANCE if side == "right" else r <= bounds["right_min"] - CLEARANCE
    return True


def bypass_verified(route, bounds, side):
    points = [offsets(p, bounds["heading"]) for p in route]
    if (len(points) < 2 or points[0][0] >= bounds["forward_min"]
            or points[-1][0] < bounds["forward_max"] + CLEARANCE):
        return False
    crossed = False
    for (f0, r0), (f1, r1) in zip(points, points[1:]):
        lo, hi = sorted((f0, f1))
        if hi < bounds["forward_min"] or lo > bounds["forward_max"]:
            continue
        crossed = True
        for f in (max(lo, bounds["forward_min"]), min(hi, bounds["forward_max"])):
            r = r0 if f1 == f0 else r0 + (r1-r0)*(f-f0)/(f1-f0)
            if side == "right" and r < bounds["right_max"] + CLEARANCE:
                return False
            if side == "left" and r > bounds["right_min"] - CLEARANCE:
                return False
    return crossed


def reachable(mapping, position, allowed):
    safe = mapping.safe_cells() & allowed
    start = cell(position)
    if start not in safe:
        return set()
    seen, queue = {start}, deque([start])
    while queue:
        n, e = queue.popleft()
        for dn, de in CARDINAL:
            p = n+dn, e+de
            if p in safe and p not in seen:
                seen.add(p)
                queue.append(p)
    return seen


def toward(mapping, position, goal, allowed):
    plan = mapping.plan(position, goal, allowed)
    if plan["status"] == "ready":
        return plan
    candidates = reachable(mapping, position, allowed)
    candidates = [p for p in candidates if math.dist(metric(p), position[:2]) >= .35
                  and math.dist(metric(p), goal) < math.dist(position[:2], goal) - .15]
    if not candidates:
        return plan
    stop = min(candidates, key=lambda p: (math.dist(metric(p), goal), math.dist(metric(p), position[:2])))
    return mapping.plan(position, metric(stop), allowed)


def crossing_goal(mapping, position, opening, allowed):
    preferred = tuple(a+.7*b for a,b in zip(opening.center,
                      (math.cos(opening.heading),math.sin(opening.heading))))
    if cell(preferred) in allowed:
        return preferred
    # A blocked center must not hide a reachable stop elsewhere inside the aperture.
    candidates = [metric(p) for p in reachable(mapping, position, allowed)
                  if .65 <= opening.offsets(metric(p))[0] <= 1.
                  and abs(opening.offsets(metric(p))[1]) <= opening.width/2-CLEARANCE]
    return min(candidates, key=lambda p: math.dist(p,preferred)) if candidates else preferred


def exploration(mapping, position, visited, allowed):
    observed = mapping.free | mapping.occupied
    candidates = []
    for p in reachable(mapping, position, allowed):
        point = metric(p)
        distance = math.dist(point, position[:2])
        if not .65 <= distance <= 2.5 or any(math.dist(point, old) < .65 for old in visited):
            continue
        unknown = sum((p[0]+i, p[1]+j) not in observed for i in range(-8, 9, 2) for j in range(-8, 9, 2))
        candidates.append((-unknown, distance, p))
    result = []
    for _, _, p in sorted(candidates):
        point = metric(p)
        if any(math.dist(point, old["goal_ned_m"]) < .7 for old in result):
            continue
        result.append({"name": f"viewpoint_{len(result)+1}", "goal_ned_m": point,
                       "heading_rad": math.atan2(point[1]-position[1], point[0]-position[0])})
        if len(result) == 4:
            break
    return result


def forward_viewpoints(mapping, position, visited, allowed, heading):
    """Offer observed, reachable progress in the instruction's direction, without a scene route."""
    candidates = []
    for p in reachable(mapping, position, allowed):
        point = metric(p)
        forward, lateral = offsets(np.subtract(point, position[:2]), heading)
        if (not .5 <= forward <= 2.5 or math.dist(point, position[:2]) > 2.7
                or any(math.dist(point, old) < .65 for old in visited)):
            continue
        candidates.append((-round(forward/.3), abs(lateral), p))
    result = []
    for _, _, p in sorted(candidates):
        point = metric(p)
        if any(math.dist(point, c["goal_ned_m"]) < .7 for c in result):
            continue
        forward, lateral = offsets(np.subtract(point, position[:2]), heading)
        result.append({"name":f"viewpoint_{len(result)+1}", "goal_ned_m":point,
                       "forward_m":round(forward,2), "right_m":round(lateral,2)})
        if len(result) == 4:
            break
    return result


def execute(m, clearance):
    mapping, memory = GeometryMap(), ObjectMemory()
    progress = Progress(m.mission_tasks)
    endpoint, instruction = os.environ["HOUSE_QWEN_ENDPOINT"], os.environ["HOUSE_INSTRUCTION"]
    route_heading = m.attitude
    prior_object = None
    completed_opening = None
    visited, rejected = [], set()
    active = None
    sim_limit, wall_limit, decision_limit = mission_limits(m.mission_tasks)

    def held(work, *args):
        answer, _ = m.plan_while_holding(work, args, m.down, sim_limit, wall_limit,
                                         time.monotonic(), "mission_planning")
        return answer

    def request(endpoint, payload):
        payload.setdefault("scoring", {"passes": 2})
        if "image_base64" in payload:
            Path(payload["observation_id"] + "-input.png").write_bytes(base64.b64decode(payload["image_base64"]))
        answer = held(evaluate, endpoint, payload)
        m.event("mission_qwen", request={k:v for k,v in payload.items() if k != "image_base64"}, answer=answer)
        return answer

    def save():
        Path("mission-state.json").write_text(json.dumps(progress.snapshot(), indent=2))
        Path("object-memory.json").write_text(json.dumps(memory.records, indent=2))

    def recover(reason):
        okay = progress.recover(reason, m.position)
        m.event("mission_recovery", task_number=progress.index+1, reason=reason,
                attempt=len(active["recoveries"]), position_ned_m=m.position)
        save()
        if not okay:
            raise RuntimeError("mission_recovery_exhausted:" + reason)

    def finish(evidence):
        nonlocal active, prior_object, route_heading, completed_opening
        number = progress.index+1
        evidence.update(position_ned_m=list(m.position), sim_s=m.sim)
        progress.complete(evidence)
        prior_object = target_id
        if opening is not None and active["kind"] == "cross":
            route_heading = opening.heading
            completed_opening = opening
        elif active["kind"] == "turn_back":
            route_heading = active["target_heading"]
            completed_opening = None
        m.event("mission_step_verified", task_number=number, primitive=active["kind"], evidence=evidence)
        save()
        active = None

    for decision in range(1, decision_limit+1):
        if progress.done:
            m.event("mission_verified", tasks=progress.tasks, mission_completed=True)
            m.outcome, m.reason = "mission_completed", None
            return m.land()
        if active is None:
            active = progress.enter(m.position, route_heading)
            active.update(full_instruction=instruction, verified_completed_commands=[
                t["command"] for t in progress.tasks[:progress.index]])
            target_id = prior_object if active["kind"] in ("approach", "turn_back") else None
            opening, crossed, bounds, goal = None, False, None, None
            reobserving = False
            searched_openings = []
            route = [m.position[:2]]
            rejected.clear()
            m.event("mission_step_started", task_number=progress.index+1, task=active)
            save()
        if active["kind"] == "turn_back":
            origin, heading = active["entry_position"], active["target_heading"]
            m.event("mission_turn_back", task_number=progress.index+1,
                    entry_heading_rad=active["entry_heading"], target_heading_rad=heading,
                    start_ned_m=origin)
            # Reuse the panorama's 30-degree increments to avoid a sudden half-turn setpoint.
            for segment in range(1, 7):
                yaw = active["entry_heading"] + segment*math.pi/6
                yaw = math.atan2(math.sin(yaw), math.cos(yaw))
                result = m.settle((*origin[:2], m.down, yaw))
                m.event("mission_turn_back_segment", task_number=progress.index+1,
                        segment=segment, target_heading_rad=yaw, result=result)
                if result != "reached":
                    raise RuntimeError("mission_turn_back_" + result)
            error = abs(math.atan2(math.sin(m.attitude-heading), math.cos(m.attitude-heading)))
            drift = math.dist(m.position[:2], origin[:2])
            altitude_error = abs(m.position[2]-m.down)
            if not (error < .085 and drift < .11 and altitude_error < .17):
                raise RuntimeError("mission_turn_back_pose_unverified")
            finish({"opposite_heading": True, "position_held": True,
                    "target_heading_rad": heading, "measured_heading_rad": m.attitude,
                    "heading_error_rad": error, "horizontal_drift_m": drift,
                    "altitude_error_m": altitude_error})
            continue
        key = f"mission-{decision:02d}"
        _, _, _, views, panorama = m.scan_panorama(key)
        if any(t["kind"] == "search_forward" for t in m.mission_tasks):
            # Long routes accumulate pose-biased obstacle ghosts; plan only in freshly observed space.
            mapping = GeometryMap()
        for view in views:
            held(mapping.observe, view["position"], view["yaw"], view["depth"])
        Path(key + "-map.json").write_text(json.dumps(mapping.snapshot()))
        route.append(m.position[:2])
        allowed = mapping.safe_cells() - rejected
        if completed_opening is not None:
            allowed = {p for p in allowed if completed_opening.offsets(metric(p))[0] >= .4}
        if cell(m.position) not in allowed:
            recover("start_unverified_rescan")
            continue
        kind = active["kind"]
        observed = None
        if kind == "cross":
            if opening is None:
                points = np.concatenate([depth_wall_points(v["depth"], v["position"][:2], v["yaw"]) for v in views])
                direction = active.get("direction", "ahead")
                opening = held(find_opening, points, active["entry_position"][:2], active["crossing_heading"],
                               2.4 if direction == "right" else .65)
                if opening is None:
                    recover("opening_not_measured")
                    continue
                answer = choose(request, endpoint, key + "-opening", {"objective": active,
                                "opening": asdict(opening), "question": "Does this panorama show the "
                                f"measured opening {direction} relative to the command-entry heading, "
                                "as requested by the active instruction?"},
                                [("yes", "The measured opening matches the requested direction."), ("uncertain", "Not verified.")], panorama)
                if answer["choice"] != "yes":
                    opening = None
                    recover("opening_identity_uncertain")
                    continue
                m.event("mission_opening", task_number=progress.index+1, **asdict(opening))
            crossed |= any(opening.crossed_between(a, b, CLEARANCE) for a,b in zip(route, route[1:]))
            beyond, lateral = opening.offsets(m.position[:2])
            if crossed and beyond >= .55 and abs(lateral) <= opening.width/2-CLEARANCE:
                finish({"crossed": True, "clear_of_plane": True, "opening": asdict(opening),
                        "signed_distance_m": beyond, "lateral_m": lateral})
                continue
            allowed = {p for p in allowed if abs(opening.offsets(metric(p))[0]) > .4 or
                       abs(opening.offsets(metric(p))[1]) <= opening.width/2-CLEARANCE}
            goal = held(crossing_goal, mapping, m.position, opening, allowed)
            plan = held(toward, mapping, m.position, goal, allowed)
        else:
            if kind == "search_forward" and opening is not None:
                crossed |= any(opening.crossed_between(a,b,CLEARANCE) for a,b in zip(route,route[1:]))
                beyond, lateral = opening.offsets(m.position[:2])
                if crossed and beyond >= .55 and abs(lateral) <= opening.width/2-CLEARANCE:
                    searched_openings.append(asdict(opening))
                    m.event("mission_search_crossed", task_number=progress.index+1, opening=asdict(opening),
                            signed_distance_m=beyond, lateral_m=lateral)
                    completed_opening = opening
                    opening, goal, crossed = None, None, False
                    route = [m.position[:2]]
            perception_task = {"command":f"Locate {active['landmark']} in the image.",
                               "grounding_target":active["landmark"],
                               "completion_condition":"The specified physical landmark is visually identified."}
            compatible = (lambda p: held(bypass_candidate,mapping,p,active["entry_position"],active["entry_heading"])) if kind.startswith("bypass") else None
            observed = observe_object(request, endpoint, key, perception_task, panorama, views, memory, decision, target_id, compatible)
            if target_id is not None and observed["status"] != "observed":
                # A viewpoint change can hide the anchor; reacquisition must retain the original identity.
                retry = observe_object(request, endpoint, key+"-reacquire", perception_task, panorama, views, memory, decision, position_filter=compatible)
                if retry.get("object_id") == target_id:
                    observed = retry
            elif kind == "approach" and target_id is not None and observed["evidence"]["range_m"] < .8:
                # A different visible face can be nearer than the original anchor, but its ID must match.
                retry = observe_object(request, endpoint, key+"-near-surface", perception_task, panorama, views, memory, decision)
                if retry.get("object_id") == target_id and surface_distance(retry,views) < surface_distance(observed,views):
                    observed = retry
            if observed["status"] == "observed":
                if target_id is not None and observed["object_id"] != target_id:
                    raise RuntimeError("mission_target_identity_changed")
                target_id = observed["object_id"]
            m.event("mission_object", task_number=progress.index+1, decision=decision, **observed)
            save()
            if kind in ("find", "search_forward") and observed["status"] == "observed":
                finish({"fresh_identity": True, "object_id": target_id, "observation": observed,
                        "crossed_openings":searched_openings})
                continue
            if kind == "approach" and observed["status"] == "observed":
                distance = surface_distance(observed, views)
                anchor = memory.records[target_id]["observations"][0]["position_ned_m"]
                motion = (math.dist(active["entry_position"][:2], m.position[:2]) >= .25 and
                          math.dist(m.position, anchor) <= math.dist(active["entry_position"], anchor) - .2)
                if distance < .5 and motion:
                    finish({"fresh_identity": True, "range_below_half_metre": True, "approach_motion": True,
                            "object_id": target_id, "range_m": distance,
                            "axial_depth_m": observed["evidence"]["range_m"], "observation": observed})
                    continue
            if kind == "search_forward":
                if opening is None:
                    points = np.concatenate([depth_wall_points(v["depth"],v["position"][:2],v["yaw"]) for v in views])
                    candidate = held(find_opening,points,m.position[:2],active["entry_heading"],2.4)
                    if candidate is not None and all(math.dist(candidate.center,o["center"]) > .8 for o in searched_openings):
                        answer = choose(request,endpoint,key+"-search-opening",
                                        {"objective":active,"opening":asdict(candidate),
                                         "question":"The target has not been verified. Does the panorama show this measured wall opening as a route forward compatible with the instruction?"},
                                        [("cross","Use this forward wall opening to continue searching."),
                                         ("uncertain","This is not a verified instruction-compatible wall opening.")],panorama)
                        if answer["choice"] == "cross":
                            opening, goal, crossed = candidate, None, False
                            route = [m.position[:2]]
                            m.event("mission_opening",task_number=progress.index+1,**asdict(opening))
                if opening is not None:
                    allowed = {p for p in allowed if abs(opening.offsets(metric(p))[0]) > .4 or
                               abs(opening.offsets(metric(p))[1]) <= opening.width/2-CLEARANCE}
                    goal = held(crossing_goal,mapping,m.position,opening,allowed)
                    plan = held(toward,mapping,m.position,goal,allowed)
                else:
                    if goal is None or math.dist(m.position[:2],goal) < .18:
                        choices = held(forward_viewpoints,mapping,m.position,visited,allowed,active["entry_heading"])
                        if not choices:
                            recover("no_forward_observation_destination")
                            continue
                        answer = choose(request,endpoint,key+"-search-progress",
                                        {"objective":active,"crossed_openings":searched_openings,"viewpoints":choices,
                                         "question":"Choose a reachable forward observation position to continue the active search. Prefer the forward route toward a wall opening. The target is not verified yet."},
                                        [(c["name"],f"{c['forward_m']} m forward, {c['right_m']} m right relative to the search direction.") for c in choices]+
                                        [("uncertain","No offered position is compatible with the instruction.")],panorama)
                        selected = next((c for c in choices if c["name"]==answer["choice"]),None)
                        m.event("mission_search_choice",task_number=progress.index+1,candidates=choices,answer=answer)
                        if selected is None:
                            recover("search_destination_uncertain")
                            continue
                        goal = selected["goal_ned_m"]
                    plan = held(toward,mapping,m.position,goal,allowed)
            elif kind.startswith("bypass") and target_id is not None:
                side = kind.split("_")[1]
                bounds = held(object_bounds, mapping, memory.records[target_id], active["entry_heading"])
                if bounds is None:
                    recover("object_extent_unverified")
                    continue
                m.event("mission_bounds", task_number=progress.index+1, object_id=target_id, bounds=bounds)
                if bypass_verified(route, bounds, side):
                    answer = choose(request, endpoint, key+"-passed", {"objective": active, "bounds": bounds,
                                    "measured_route": route, "question": "Measured motion passed the obstacle "
                                    "on the required side. Do the current views agree that the named object "
                                    "has been passed? Choose uncertain if the wrong object was bypassed."},
                                    [("passed", "The named obstacle has been passed."), ("uncertain", "Not verified.")], panorama)
                    if answer["choice"] == "passed":
                        finish({"passed_on_required_side": True, "visual_confirmed": True,
                                "object_id": target_id, "bounds": bounds, "route": route, "side": side})
                        continue
                    recover("bypass_visual_uncertain")
                    continue
                allowed = {p for p in allowed if bypass_allowed(metric(p), bounds, side)}
                r = bounds["right_max"]+.75 if side == "right" else bounds["right_min"]-.75
                goal = coordinates(bounds["forward_max"]+.75, r, bounds["heading"])
                plan = held(toward, mapping, m.position, goal, allowed)
            elif kind == "approach" and target_id is not None:
                if goal is None or math.dist(m.position[:2], goal) < .15:
                    if goal is not None and reobserving:
                        # Reconsider a rejected move only after reaching a different observation position.
                        rejected.clear()
                        allowed = mapping.safe_cells()
                        if completed_opening is not None:
                            allowed = {p for p in allowed if completed_opening.offsets(metric(p))[0] >= .4}
                        reobserving = False
                    candidates = held(destinations, mapping, m.position, memory.records[target_id],
                                      active["entry_heading"], (.62, .72, .66))
                    candidates = [c for c in candidates if cell(c["goal_ned_m"]) not in rejected]
                    distance = math.dist(m.position,memory.records[target_id]["position_ned_m"])
                    if not candidates and distance > 2.:
                        # A remembered target may be beyond the local map or briefly occluded.
                        candidates = held(destinations,mapping,m.position,memory.records[target_id],
                                          active["entry_heading"],(1.2,distance-.35,max(1.3,distance-2.)))
                        candidates = [c for c in candidates if cell(c["goal_ned_m"]) in allowed
                                      and math.dist(c["goal_ned_m"],m.position[:2]) >= .35]
                        if candidates:
                            m.event("mission_approach_progress",task_number=progress.index+1,
                                    object_id=target_id,fresh_identity=observed["status"]=="observed",
                                    remembered_surface_distance_m=distance,candidates=candidates)
                    if not candidates:
                        candidates = held(destinations, mapping, m.position, memory.records[target_id],
                                          active["entry_heading"], (1.1,1.5,1.3))
                        candidates = [c for c in candidates if cell(c["goal_ned_m"]) not in rejected
                                      and math.dist(c["goal_ned_m"],m.position[:2]) >= .35]
                        recover("approach_needs_another_viewpoint")
                        reobserving = True
                    selected, answer = select_destination(request, endpoint, key, instruction, active,
                                                         memory.records[target_id], candidates, active["entry_heading"])
                    m.event("mission_destinations", candidates=candidates, selected=selected, answer=answer)
                    goal = selected["goal_ned_m"] if selected else None
                plan = held(toward, mapping, m.position, goal, allowed) if goal is not None else {"status":"no_approach_destination", "path":[]}
            else:
                choices = held(exploration, mapping, m.position, visited, allowed)
                if not choices:
                    recover("no_unvisited_viewpoint")
                    continue
                answer = choose(request, endpoint, key+"-search", {"full_instruction":instruction,
                                "objective":active, "viewpoints":choices, "question":"Choose a reachable "
                                "new observation position to find the active target. Do not skip this objective."},
                                [(c["name"], f"Observe from local NED {c['goal_ned_m']}.") for c in choices], panorama)
                selected = next(c for c in choices if c["name"] == answer["choice"])
                goal = selected["goal_ned_m"]
                plan = held(mapping.plan, m.position, goal, allowed)
                recover("target_not_visible_new_viewpoint")
        m.event("mission_plan", decision=decision, task_number=progress.index+1, primitive=kind,
                bounds=bounds, goal_requested=goal, **plan)
        if plan["status"] != "ready" or len(plan["path"]) < 2:
            goal = None
            recover("replan_"+plan["status"])
            continue
        next_point = plan["path"][1]
        n, e = m.position[:2]
        heading = math.atan2(next_point[1]-e, next_point[0]-n)
        turn = m.settle((n,e,m.down,heading))
        if turn != "reached":
            raise RuntimeError("mission_turn_"+turn)
        _, _, depth = m.observe()
        remaining = math.dist(m.position[:2], next_point)
        clear = clearance(depth, allow_no_return=True)
        minimum = .04 if kind == "approach" else .12
        advance = verified_step(clear, min(.65, remaining), m.forward_buffer, minimum=min(minimum,remaining))
        m.event("mission_forward_check", decision=decision, clearance_m=clear, advance_m=advance,
                minimum_step_m=minimum, obstacle_buffer_m=m.forward_buffer)
        if not advance:
            n, e = m.position[:2]
            length = min(.65, remaining)
            target = n+length*math.cos(heading), e+length*math.sin(heading)
            result = "depth_veto"
        else:
            n,e = m.position[:2]
            target = n+advance*math.cos(heading),e+advance*math.sin(heading)
            m.event("mission_move", decision=decision, task_number=progress.index+1,
                    start_ned_m=(n,e), target_ned_m=target, advance_m=advance, clearance_m=clear)
            result = m.settle((*target,m.down,heading), check_forward=True,
                              position_tolerance=min(.06,advance/3), allow_no_return=True)
            route.append(m.position[:2])
            visited.append(m.position[:2])
        if result != "reached":
            if result not in ("depth_veto", "action_timeout"):
                raise RuntimeError("mission_move_"+result)
            rejected.update(p for p in mapping.free if math.dist(metric(p),target) < .3
                            and math.dist(metric(p),m.position[:2]) > .2)
            goal = None
            recover(result+"_rescan_replan")
    return m.abort("mission_decision_budget")
