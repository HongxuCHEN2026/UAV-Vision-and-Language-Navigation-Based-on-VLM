"""Language-selected observation goals and persistent, evidence-backed landmarks."""

import base64
from collections import deque
import math
import re
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from .geometry_nav import cell, metric
from .goal_range import encode, measure_goal, select_goal_view
from .panorama import CAMERA_FOV, CAMERA_FORWARD_M, CAMERA_UP_M, patch_range
from .occupancy import CARDINAL


def choose(request, endpoint, key, state, choices, raw=None):
    payload = {"observation_id": key, "timestamp": time.time(), "state": state,
               "input_mode": "vision" if raw is not None else "state_only",
               "choices": [{"name": name, "description": description} for name, description in choices],
               "scoring": {"passes": 2}}
    if raw is not None:
        payload["image_base64"] = base64.b64encode(raw).decode("ascii")
    return request(endpoint, payload)


def select_objective(request, endpoint, instruction, tasks):
    answer = choose(request, endpoint, "grounding-objective",
                    {"full_instruction": instruction, "verified_completed_steps": [],
                     "question": "Select the FIRST unfinished objective in the mission's required order. "
                     "Nothing has been completed. Do not skip an earlier step to choose an easier target."},
                    [(f"step_{i}", task["command"]) for i, task in enumerate(tasks, 1)] +
                    [("uncertain", "The plan does not preserve the instruction.")])
    # Objective generation is model-driven; sequence order is not delegated to a visual guess.
    if answer["choice"] != "step_1":
        return {"status": "objective_order_unverified", "selection": answer}
    task = tasks[0]
    kind = choose(request, endpoint, "grounding-objective-type",
                  {"full_instruction": instruction, "objective": task,
                   "question": "Does the command require a SPECIFIC intermediate crossing or bypass "
                   "before reaching its object? Merely moving through free/open space or avoiding "
                   "collisions is allowed for object_approach. Example: 'Approach the chair through "
                   "open space' is object_approach. 'Cross the arch, then approach the chair' and "
                   "'Pass the chair on its left' are route_constraint. Preserve every prerequisite."},
                  [("object_approach", "Only approach or observe the named target; ordinary collision avoidance is allowed."),
                   ("route_constraint", "A particular opening must be crossed or a landmark must be passed/bypassed."),
                   ("uncertain", "The objective cannot be classified reliably.")])
    return {"status": "ready" if kind["choice"] == "object_approach" else "requires_route_verifier",
            "task": task, "selection": answer, "classification": kind}


def project_landmark(view, evidence):
    depth = evidence["range_m"]
    if evidence["range_status"] != "valid" or depth is None or not math.isfinite(depth):
        return None
    x, y = evidence["point_px"]
    height, width = view["depth"].shape
    focal = width / (2 * math.tan(CAMERA_FOV / 2))
    forward = depth + CAMERA_FORWARD_M
    right = depth * (x + .5 - width / 2) / focal
    down = depth * (y + .5 - height / 2) / focal - CAMERA_UP_M
    n, e, d = view["position"]
    c, s = math.cos(view["yaw"]), math.sin(view["yaw"])
    return [n + forward * c - right * s, e + forward * s + right * c, d + down]


class ObjectMemory:
    def __init__(self):
        self.records = {}

    def nearby(self, position):
        return [r for r in self.records.values() if math.dist(r["position_ned_m"], position) <= .8]

    def remember(self, command, position, image, evidence, step, stamp, object_id=None):
        if len(position) != 3 or not all(math.isfinite(v) for v in position):
            raise ValueError("Object observation needs a finite 3D position")
        if object_id is not None:
            if object_id not in self.records or math.dist(self.records[object_id]["position_ned_m"], position) > .8:
                raise ValueError("Object association exceeds its geometric gate")
            record = self.records[object_id]
        else:
            object_id = f"object_{len(self.records) + 1:03d}"
            record = {"id": object_id, "references": [], "observations": []}
            self.records[object_id] = record
        if command not in record["references"]:
            record["references"].append(command)
        if any(o["image"] == image for o in record["observations"]):
            return record
        record["observations"].append({"position_ned_m": position, "image": image,
                                       "frame_sim_s": stamp, "step": step, **evidence})
        record["position_ned_m"] = np.median(
            [o["position_ned_m"] for o in record["observations"][-3:]], axis=0).tolist()
        record.update(last_seen_step=step, last_seen_sim_s=stamp, image=image,
                      geometry="observed surface samples, not whole-object bounds")
        return record


def color_supported(rgb, point, task):
    """Reject contradictory pixel evidence for explicit primary-color landmarks."""
    colors = re.findall(r"\b(red|green|blue|yellow)\b", task.get("grounding_target",task["command"]), re.I)
    if len(set(c.lower() for c in colors)) != 1:
        return True
    if point is None:
        return False
    x,y = point
    patch = rgb[max(0,y-2):y+3,max(0,x-2):x+3].astype(float)
    if not patch.size:
        return False
    r,g,b = patch[...,0],patch[...,1],patch[...,2]
    # This is only an evidence veto; Qwen still localizes and verifies the object.
    masks = {"red":(r>1.3*g)&(r>1.3*b)&(r>25),
             "green":(g>1.3*r)&(g>1.3*b)&(g>25),
             "blue":(b>1.3*r)&(b>1.3*g)&(b>25),
             "yellow":(r>1.5*b)&(g>1.5*b)&(r>25)&(g>25)}
    return float(masks[colors[0].lower()].mean()) >= .6


def observe_object(request, endpoint, key, task, panorama, views, memory, step, expected_id=None, position_filter=None):
    # Reproject a measured anchor; a rolling median can drift between different shelf depths.
    anchor = memory.records[expected_id]["observations"][0]["position_ned_m"] if expected_id is not None else None
    tracked = tracked_surface(views, anchor) if anchor is not None else None
    if expected_id is not None and tracked is None:
        return {"status": "not_visible", "object_id": expected_id, "reason": "remembered_surface_not_depth_supported"}
    if expected_id is not None:
        reference = memory.records[expected_id]
        task = {**task, "tracked_object_id": expected_id,
                "reference_instruction": "The yellow square projects the SAME physical object's remembered "
                "surface into this view. Confirm the current pixels still show that named object.",
                "remembered_position_ned_m": anchor}
    rankings = {}
    def view_request(endpoint, payload):
        answer = request(endpoint, payload)
        rankings.update(answer["probabilities"])
        return answer
    if tracked is None:
        number, score = select_goal_view(endpoint, key + "-view", task, panorama,
                                         waypoint_overlays=False, evaluate_fn=view_request)
        if number is None:
            return {"status": "not_visible", "view_score": score}
        ranked = [2*(int(n.split("_")[1])-1) for n in sorted(
            (n for n in rankings if n.startswith("view_")), key=lambda n: -rankings[n])[:3]]
        # The intervening native views center objects clipped at a six-tile panorama edge.
        ordered = list(dict.fromkeys(j for i in ranked for j in (i,(i-1)%len(views),(i+1)%len(views))))
    else:
        ordered = [tracked[0]]
    failure = {"status": "not_visible"}
    for view_index in ordered:
        number = view_index + 1
        view = views[view_index]
        if tracked is not None:
            evidence = tracked[1]
            marked_frame = Image.fromarray(view["rgb"])
            x, y = evidence["point_px"]
            ImageDraw.Draw(marked_frame).rectangle((x-8, y-8, x+8, y+8), outline="#fff26a", width=2)
            marked = encode(marked_frame)
        else:
            evidence, marked = measure_goal(endpoint, key + f"-v{number}-point", task, view["rgb"], view["depth"],
                                            evaluate_fn=request)
            if evidence["range_status"] != "valid" or not color_supported(view["rgb"],evidence["point_px"],task):
                evidence, marked = zoom_localize(request, endpoint, key + f"-v{number}", task, view)
        position = project_landmark(view, evidence)
        image_path = f"{key}-v{number}-target.png"
        Path(image_path).write_bytes(marked)
        if not color_supported(view["rgb"],evidence["point_px"],task):
            failure = {"status":"color_evidence_rejected", "view":number,"evidence":evidence,"image":image_path}
            continue
        if position is None:
            failure = {"status": "depth_unknown", "view": number, "evidence": evidence, "image": image_path}
            continue
        if position_filter is not None and not position_filter(position):
            failure = {"status":"instruction_incompatible", "view":number, "image":image_path}
            continue
        if expected_id is not None and math.dist(memory.records[expected_id]["position_ned_m"], position) > .8:
            failure = {"status": "identity_uncertain", "view": number, "image": image_path}
            continue
        verification = choose(request, endpoint, key + f"-v{number}-verify",
                              {"objective": task, "question": "The yellow square marks the exact surface "
                               "used for depth. Does its CENTER lie inside the specific object named in the "
                               "objective, rather than the floor, background, support, or a different object?"},
                              [("on_target", "The square center is on the named object."),
                               ("not_target", "The square center is elsewhere or uncertain.")], marked)
        if verification["choice"] == "on_target":
            break
        failure = {"status": "localization_rejected", "view": number, "evidence": evidence,
                   "image": image_path, "verification": verification}
    else:
        return failure
    nearby = memory.nearby(position)
    if expected_id is not None:
        nearby = [memory.records[expected_id]]
    object_id = None
    if len(nearby) > 3:
        return {"status": "identity_uncertain", "image": image_path}
    if nearby:
        sheet = Image.new("RGB", (320 * (len(nearby) + 1), 260), "#152132")
        for i, (label, path) in enumerate([("CURRENT", image_path)] + [(r["id"], r["image"]) for r in nearby]):
            sheet.paste(Image.open(path).convert("RGB").resize((320, 240)), (i * 320, 20))
            ImageDraw.Draw(sheet).text((i * 320 + 8, 4), label, fill="white")
        association = choose(request, endpoint, key + "-associate",
                             {"objective": task, "question": "Match the object at the yellow square in "
                              "CURRENT to the SAME physical object in the remembered images. A different "
                              "viewpoint is allowed. Choose new_object for a distinct instance, uncertain "
                              "if identity is unclear."},
                             [(r["id"], "The same object as in image " + r["id"]) for r in nearby] +
                             [("new_object", "A different physical object."), ("uncertain", "Identity is unclear.")],
                             encode(sheet))
        if association["choice"] == "uncertain":
            return {"status": "identity_uncertain", "image": image_path}
        if expected_id is not None and association["choice"] != expected_id:
            return {"status": "identity_uncertain", "image": image_path}
        if association["choice"] != "new_object":
            object_id = association["choice"]
    record = memory.remember(task["command"], position, image_path,
                             {**evidence, "view": number}, step, view["frame_sim_s"], object_id)
    return {"status": "observed", "object_id": record["id"], "view": number,
            "position_ned_m": record["position_ned_m"], "image": image_path, "evidence": evidence}


def tracked_surface(views, position):
    candidates = []
    for index, view in enumerate(views):
        dn, de, dd = [a-b for a, b in zip(position, view["position"])]
        c, s = math.cos(view["yaw"]), math.sin(view["yaw"])
        forward = dn*c + de*s - CAMERA_FORWARD_M
        if forward <= .08:
            continue
        height, width = view["depth"].shape
        focal = width / (2 * math.tan(CAMERA_FOV / 2))
        x = round(width/2 + (-dn*s + de*c)*focal/forward - .5)
        y = round(height/2 + (dd + CAMERA_UP_M)*focal/forward - .5)
        if not (5 <= x < width-5 and 5 <= y < height-5):
            continue
        depth = patch_range(view["depth"], x, y)
        if depth is None or abs(depth-forward) > .25:
            continue
        candidates.append((abs(x-width/2)/width + abs(y-height/2)/height, index,
                           {"mark": "projected_memory", "point_px": [x, y], "range_m": depth,
                            "range_status": "valid", "predicted_depth_m": forward}))
    if not candidates:
        return None
    _, index, evidence = min(candidates)
    return index, evidence


def zoom_localize(request, endpoint, key, task, view):
    frame = Image.fromarray(view["rgb"])
    w, h = frame.size
    marked = frame.copy()
    draw = ImageDraw.Draw(marked)
    choices = []
    for r in range(5):
        for c in range(5):
            name = f"region_{r*5+c+1}"
            x, y = c*w//5, r*h//5
            draw.rectangle((x, y, (c+1)*w//5-1, (r+1)*h//5-1), outline="#97b9ce")
            draw.text((x+2, y+2), str(r*5+c+1), fill="white", stroke_width=1, stroke_fill="black")
            choices.append((name, f"Rectangle {r*5+c+1}, row {r+1}, column {c+1}."))
    answer = choose(request, endpoint, key + "-region",
                    {"objective": task, "question": "Choose the numbered rectangle containing the "
                     "center of the named target object. This chooses a crop, not a flight waypoint. "
                     "Choose not_visible if the object cannot be identified."},
                    choices + [("not_visible", "The target is not identifiable here.")], encode(marked))
    if answer["choice"] == "not_visible":
        return {"range_m": None, "range_status": "unknown", "point_px": None}, encode(frame)
    r, c = divmod(int(answer["choice"].split("_")[1]) - 1, 5)
    left, top = max(0, (c-1)*w//5), max(0, (r-1)*h//5)
    right, bottom = min(w, (c+2)*w//5), min(h, (r+2)*h//5)
    evidence, _ = measure_goal(endpoint, key + "-zoom-point", task,
                              view["rgb"][top:bottom, left:right], view["depth"][top:bottom, left:right],
                              evaluate_fn=request)
    if evidence["point_px"] is not None:
        x, y = evidence["point_px"]
        x, y = x + left, y + top
        evidence["point_px"] = [x, y]
        ImageDraw.Draw(frame).rectangle((x-8, y-8, x+8, y+8), outline="#fff26a", width=2)
    return {**evidence, "crop_bounds_px": [left, top, right, bottom]}, encode(frame)


def destinations(mapping, position, record, entry_yaw, standoff=(1.2, 1.6, 1.4)):
    safe = mapping.safe_cells()
    start = cell(position)
    if start not in safe:
        return []
    reachable, queue = {start}, deque([start])
    while queue:
        n, e = queue.popleft()
        for dn, de in CARDINAL:
            p = (n + dn, e + de)
            if p in safe and p not in reachable:
                reachable.add(p)
                queue.append(p)
    target = record["position_ned_m"]
    candidates = []
    for p in reachable:
        point = metric(p)
        distance = math.dist((*point, position[2]), target)
        # shortcut: a surface point is not an object boundary; keep observation standoff until bounds are modeled.
        if standoff[0] <= distance <= standoff[1]:
            candidates.append((abs(distance - standoff[2]), math.dist(position[:2], point), point, distance))
    result = []
    for _, _, point, distance in sorted(candidates):
        if any(math.dist(point, previous["goal_ned_m"]) < .5 for previous in result):
            continue
        plan = mapping.plan(position, point)
        dn, de = point[0] - target[0], point[1] - target[1]
        result.append({"name": f"destination_{len(result)+1}", "goal_ned_m": point,
                       "surface_distance_m": round(distance, 2),
                       "right_of_target_m": round(-dn * math.sin(entry_yaw) + de * math.cos(entry_yaw), 2),
                       "forward_of_target_m": round(dn * math.cos(entry_yaw) + de * math.sin(entry_yaw), 2),
                       "path_length_m": round(sum(math.dist(a, b) for a, b in zip(plan["path"], plan["path"][1:])), 2)})
        if len(result) == 4:
            break
    return result


def select_destination(request, endpoint, key, instruction, task, record, candidates, entry_yaw):
    if not candidates:
        return None, None
    answer = choose(request, endpoint, key + "-destination",
                    {"full_instruction": instruction, "active_objective": task,
                     "object_id": record["id"], "object_position_ned_m": record["position_ned_m"],
                     "entry_yaw_rad": entry_yaw, "destinations": candidates,
                     "question": "Select a reachable observation destination that advances the ACTIVE "
                     "objective and respects its side constraints. Right/forward are fixed to the UAV "
                     "heading at objective entry. This is an intermediate destination, NOT permission "
                     "to mark the objective or mission completed. Choose uncertain if none is suitable."},
                    [(c["name"], f"{c['surface_distance_m']} m from target surface; "
                      f"{c['right_of_target_m']} m right of target; path {c['path_length_m']} m") for c in candidates] +
                    [("uncertain", "No offered destination is instruction-compatible.")],
                    Path(record["image"]).read_bytes())
    return next((c for c in candidates if c["name"] == answer["choice"]), None), answer
