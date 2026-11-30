"""Qwen chooses each bounded action; measured predicates gate ordered progress."""

import base64
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from .client import evaluate
from .doorway import Doorway, depth_wall_points, find_opening, find_passages
from .geometry_nav import CLEARANCE, GeometryMap, cell, metric
from .grounding import ObjectMemory, choose, destinations, observe_object
from .mission_nav import (
    bypass_allowed,
    bypass_candidate,
    bypass_verified,
    coordinates,
    crossing_goal,
    exploration,
    forward_viewpoints,
    object_bounds,
    reachable,
    surface_distance,
    toward,
)
from .navigation_plan import validate_navigation_plan
from .panorama import verified_step
from .spatial_relations import ground_passage, passage_route, relation
from .navigation_progress import approach_candidates, objective_progress

SIM_LIMIT, WALL_LIMIT, DECISION_LIMIT = (3600, 4500, 120)


def angle_error(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def rotate(m, heading):
    """One parameterized skill for left, right, reverse and arbitrary bounded yaw."""
    origin = (*getattr(m, "navigation_hold", m.position[:2]), m.down)
    start = m.attitude
    delta = angle_error(heading, start)
    count = max(1, math.ceil(abs(delta) / math.radians(30)))
    max_drift = 0.0
    for i in range(1, count + 1):
        target = angle_error(start + delta * i / count, 0)
        result = m.settle((*origin[:2], m.down, target))
        max_drift = max(max_drift, math.dist(m.position[:2], origin[:2]))
        if (
            result != "reached"
            or max_drift >= 0.11
            or abs(m.position[2] - m.down) >= 0.17
        ):
            raise RuntimeError("navigation_rotation_unverified:" + result)
    if abs(angle_error(m.attitude, heading)) >= 0.085:
        raise RuntimeError("navigation_rotation_heading_unverified")
    return {"heading_rad": m.attitude, "max_drift_m": max_drift}


def measured_predicates(
    requirement,
    position,
    entry,
    heading_done,
    observed,
    views,
    route,
    bounds,
    crossed,
    memory,
):
    fresh = observed.get("status") == "observed"
    evidence = {
        "heading": heading_done,
        "visible": fresh,
        "crossed": crossed,
        "passed": False,
        "near": False,
    }
    if bounds is not None and requirement["side"]:
        evidence["passed"] = bypass_verified(route, bounds, requirement["side"])
    if fresh and "near" in requirement["until"]:
        anchor = memory.records[observed["object_id"]]["observations"][0][
            "position_ned_m"
        ]
        evidence["surface_distance_m"] = surface_distance(observed, views)
        evidence["approach_motion"] = (
            math.dist(position[:2], entry[:2]) >= 0.25
            and math.dist(position, anchor) < math.dist(entry, anchor) - 0.2
        )
        evidence["near"] = (
            evidence["surface_distance_m"] < requirement["distance_m"]
            and evidence["approach_motion"]
        )
    return evidence


def centered_crossing_goal(mapping, position, opening, allowed):
    """Use the observed jamb clearance, rather than a noisy fitted gap midpoint."""
    if mapping.occupied:
        obstacles = np.array([metric(p) for p in mapping.occupied])
        gates = []
        for p in reachable(mapping, position, allowed):
            point = metric(p)
            forward, right = opening.offsets(point)
            if abs(forward) <= 0.1 and abs(right) <= opening.width / 2 - CLEARANCE:
                margin = float(
                    np.linalg.norm(obstacles - np.array(point), axis=1).min()
                )
                gates.append((-margin, abs(right), point, forward))
        for _, _, point, forward in sorted(gates):
            goal = (
                point[0] + (0.7 - forward) * math.cos(opening.heading),
                point[1] + (0.7 - forward) * math.sin(opening.heading),
            )
            if cell(goal) in allowed:
                return goal
    return crossing_goal(mapping, position, opening, allowed)


def movement_candidates(
    mapping,
    position,
    requirement,
    heading,
    visited,
    opening,
    bounds,
    record,
    previous_goal=None,
    diagnostics=None,
    unbound_passages=(),
):
    """All offered moves use the same planner and obey the active spatial constraints."""
    if not uses_opening(requirement):
        opening = None
    allowed = mapping.safe_cells()
    if "crossed" in requirement["until"] and opening is None:
        for passage in unbound_passages:
            allowed = {p for p in allowed if passage.offsets(metric(p))[0] <= -0.3}
    if diagnostics is not None:
        diagnostics.update(
            position_ned_m=tuple(position), safe_cells=len(allowed), rejections=[]
        )
    if requirement["side"]:
        if bounds is None:
            return []
        allowed = {
            p for p in allowed if bypass_allowed(metric(p), bounds, requirement["side"])
        }
    if opening is not None:
        allowed = {
            p
            for p in allowed
            if abs(opening.offsets(metric(p))[0]) > 0.4
            or abs(opening.offsets(metric(p))[1]) <= opening.width / 2 - CLEARANCE
        }
    if cell(position) not in allowed:
        if diagnostics is not None:
            diagnostics["status"] = "start_unverified"
        return []
    goals = []
    if previous_goal is not None and (math.dist(position[:2], previous_goal) >= 0.18):
        goals.append(
            (previous_goal, "Continue toward the previously selected destination.")
        )
    if opening is not None:
        goals.append(
            (
                centered_crossing_goal(mapping, position, opening, allowed),
                "Cross the measured opening toward its far side.",
            )
        )
    if bounds is not None and requirement["side"]:
        right = (
            bounds["right_max"] + 0.75
            if requirement["side"] == "right"
            else bounds["right_min"] - 0.75
        )
        goals.append(
            (
                coordinates(bounds["forward_max"] + 0.75, right, heading),
                "Toward the far side of the target on its required "
                + requirement["side"]
                + " side.",
            )
        )
    if record is not None and "near" in requirement["until"]:
        distance = math.dist(position, record["position_ned_m"])
        threshold = requirement["distance_m"]
        for standoff in (
            (threshold + 0.12, threshold + 0.22, threshold + 0.16),
            (1.2, max(1.2, distance - 0.35), max(1.3, distance - 2)),
        ):
            for candidate in destinations(mapping, position, record, heading, standoff):
                goals.append(
                    (
                        candidate["goal_ned_m"],
                        "Toward the remembered target; fresh identity still required.",
                    )
                )
    observations = (
        forward_viewpoints(mapping, position, visited, allowed, heading)
        if requirement["travel"] == "forward"
        else exploration(mapping, position, visited, allowed)
    )
    goals.extend(
        (
            (
                c["goal_ned_m"],
                "Move through observed free space to obtain a new view for the active requirement.",
            )
            for c in observations
        )
    )
    result = []
    for goal, description in goals:
        plan = toward(mapping, position, goal, allowed)
        if plan["status"] != "ready" or len(plan["path"]) < 2:
            if diagnostics is not None:
                diagnostics["rejections"].append(
                    {"goal": goal, "reason": plan["status"]}
                )
            continue
        if (
            "crossed" in requirement["until"]
            and opening is not None
            and ("Cross the measured" in description)
        ):
            if math.dist(plan["path"][-1], goal) > 0.15:
                if diagnostics is not None:
                    diagnostics["rejections"].append(
                        {"goal": goal, "reason": "partial_crossing_route"}
                    )
                continue
        actual = plan["path"][-1]
        if any((math.dist(actual, c["waypoint"]) < 0.25 for c in result)):
            continue
        if requirement["travel"] == "forward":
            forward = sum(
                (
                    (actual[i] - position[i]) * v
                    for i, v in enumerate((math.cos(heading), math.sin(heading)))
                )
            )
            if forward < -0.1:
                continue
        if math.dist(actual, goal) > 0.15:
            description += " Only an intermediate waypoint is currently reachable."
        dn, de = (actual[0] - position[0], actual[1] - position[1])
        forward, right = (
            dn * math.cos(heading) + de * math.sin(heading),
            -dn * math.sin(heading) + de * math.cos(heading),
        )
        description += f" Waypoint: {forward:.2f} m forward, {right:.2f} m right relative to the required route heading."
        result.append(
            {
                "name": "move_" + str(len(result) + 1),
                "kind": "move",
                "goal": goal,
                "waypoint": actual,
                "description": description,
                "path": plan["path"],
            }
        )
        if len(result) == 8 and "near" not in requirement["until"]:
            break
    if record is not None and "near" in requirement["until"]:
        details = []
        result = approach_candidates(
            result, position, record, mapping, visited, details, filter_candidates=True
        )
        if diagnostics is not None:
            diagnostics["approach"] = details
    if diagnostics is not None:
        diagnostics["status"] = "ready" if result else "no_eligible_move"
    return result


def uses_opening(requirement):
    return "crossed" in requirement["until"] or "visible" in requirement["until"]


def prompt_precision(value):
    """Millimetre display precision; controller and logged geometry remain unrounded."""
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: prompt_precision(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [prompt_precision(v) for v in value]
    return value


def select_action(
    request, endpoint, key, instruction, requirement, state, candidates, panorama
):
    if all((state["evidence"].get(p) is True for p in requirement["until"])):
        return (
            {
                "name": "verify",
                "kind": "verify",
                "description": "Check the satisfied active requirement.",
            },
            {"choice": "verify", "source": "measured_predicate_gate"},
        )
    actions = [
        {
            "name": "observe",
            "kind": "observe",
            "description": "Hover and obtain fresh observations.",
        },
        {
            "name": "stop",
            "kind": "stop",
            "description": "Abort and land; the mission is NOT complete.",
        },
    ]
    if requirement["heading_deg"] is not None and (not state["evidence"]["heading"]):
        actions.append(
            {
                "name": "rotate",
                "kind": "rotate",
                "heading": state["route_heading_rad"],
                "description": "Rotate in place to the requirement's measured route heading.",
            }
        )
    if requirement["until"] != ["heading"]:
        blocked = [
            h["waypoint"]
            for h in state.get("recent_actions", [])
            if h["result"] == "depth_veto"
            and h.get("waypoint") is not None
            and (math.dist(state["position_ned_m"][:2], h["position_ned_m"][:2]) < 0.2)
        ]
        actions.extend(
            (
                c
                for c in candidates
                if not any((math.dist(c["waypoint"], p) < 0.25 for p in blocked))
            )
        )
    if state.get("decisions_without_progress", 0) >= 2 and any(
        (a["kind"] in ("move", "rotate") for a in actions)
    ):
        actions = [a for a in actions if a["kind"] != "observe"]
    relevant = {p: state["evidence"][p] for p in requirement["until"]}
    answer = choose(
        request,
        endpoint,
        key + "-action",
        prompt_precision(
            {
                "instruction": instruction,
                "active_requirement": requirement,
                **state,
                "evidence": relevant,
                "candidates": [
                    {
                        k: v
                        for k, v in a.items()
                        if k not in ("path", "description", "kind")
                    }
                    for a in actions
                ],
                "question": "Choose ONE next action for the active requirement using the image, measured evidence and history. Keep searching when the requested object is unverified; an opening crossing does not finish an until-visible requirement. Respect route direction and side. Do not repeat a completed rotation. Prefer useful progress over repeated observation when a safe compatible move exists. When stalled, choose a different reachable viewpoint. If the target is absent from the current panorama, continue searching from a new viewpoint. An unseen target alone is not a reason to abort. Goals are intended destinations; waypoints may stop short of them. During approach, prefer target progress and predicted line of sight; detours are bounded repositioning when direct progress is unavailable, not an invitation to explore away. A move is only one bounded segment, not completion. Stop if the instruction cannot be met.",
            }
        ),
        [(a["name"], a["description"]) for a in actions],
        panorama,
    )
    selected = next((a for a in actions if a["name"] == answer["choice"]), None)
    if selected is None:
        raise ValueError("Unknown or stale navigation action")
    return (selected, {**answer, "eligible_actions": actions})


def bind_object(request, endpoint, key, instruction, requirement, memory, bindings):
    target = requirement["target"]
    if target is None or "crossed" in requirement["until"] or (not memory.records):
        return None
    if target in bindings:
        return bindings[target]
    records = list(memory.records.values())[-6:]
    answer = choose(
        request,
        endpoint,
        key + "-binding",
        {
            "instruction": instruction,
            "active_requirement": requirement,
            "remembered_objects": [
                {
                    "id": r["id"],
                    "descriptions": r["references"],
                    "position_ned_m": r["position_ned_m"],
                }
                for r in records
            ],
            "question": "Resolve the active target reference. A shortened description or pronoun referring to the object just found must keep that object's ID. Select new_object only for a different or not-yet-observed target; uncertain for ambiguous references. This binds identity; it does not assert the object is currently visible.",
        },
        [(r["id"], "The same physical object: " + r["references"][-1]) for r in records]
        + [
            ("new_object", "A different or not-yet-observed target."),
            ("uncertain", "Identity is ambiguous."),
        ],
    )
    if answer["choice"] == "uncertain":
        raise RuntimeError("navigation_reference_uncertain")
    if answer["choice"] == "new_object":
        return None
    if answer["choice"] not in {r["id"] for r in records}:
        raise ValueError("Unknown remembered object")
    return answer["choice"]


def verify_requirement(
    request, endpoint, key, instruction, requirement, evidence, panorama
):
    if not all((evidence.get(p) is True for p in requirement["until"])):
        return {"choice": "uncertain", "source": "missing_measured_evidence"}
    if "crossed" in requirement["until"]:
        return {
            "choice": (
                "verified" if evidence.get("target_grounded") is True else "uncertain"
            ),
            "source": "grounded_passage_and_measured_crossing",
        }
    if requirement["target"] is None:
        return {"choice": "verified", "source": "measured_predicates"}
    return choose(
        request,
        endpoint,
        key + "-verify",
        {
            "instruction": instruction,
            "requirement": requirement,
            "measured_evidence": evidence,
            "question": "Do the current views support the target's identity and complete visual description, including its attributes and relations? Motion predicates are already measured; judge the visual evidence only. Reject uncertain identity or attributes.",
        },
        [
            ("verified", "The visual evidence agrees with the target description."),
            ("uncertain", "The target description is not fully supported."),
        ],
        panorama,
    )


def execute(m, clearance):
    requirements = validate_navigation_plan(m.navigation_requirements)
    instruction, endpoint = (
        os.environ["HOUSE_INSTRUCTION"],
        os.environ["HOUSE_QWEN_ENDPOINT"],
    )
    memory, bindings, portals, places, history, regions = (
        ObjectMemory(),
        {},
        [],
        [],
        [],
        [],
    )
    route_heading, index, active = (m.attitude, 0, None)
    m.navigation_hold = tuple(m.position[:2])

    def held(work, *args):
        answer, _ = m.plan_while_holding(
            work,
            args,
            m.down,
            SIM_LIMIT,
            WALL_LIMIT,
            time.monotonic(),
            "navigation_loop",
        )
        return answer

    def request(endpoint, payload):
        if "image_base64" in payload:
            Path(payload["observation_id"] + "-input.png").write_bytes(
                base64.b64decode(payload["image_base64"])
            )
        m.event(
            "navigation_request",
            request={k: v for k, v in payload.items() if k != "image_base64"},
        )
        try:
            answer = held(evaluate, endpoint, payload)
        except Exception as exc:
            m.event(
                "navigation_request_failed",
                observation_id=payload["observation_id"],
                request_age_s=time.time() - payload["timestamp"],
                reason=str(exc),
            )
            raise
        m.event(
            "navigation_qwen",
            request={k: v for k, v in payload.items() if k != "image_base64"},
            answer=answer,
        )
        return answer

    for decision in range(1, DECISION_LIMIT + 1):
        if index == len(requirements):
            m.event(
                "navigation_verified", requirements=requirements, verified_count=index
            )
            m.outcome, m.reason = ("mission_completed", None)
            return m.land()
        if active is None:
            active = requirements[index]
            entry, route = (tuple(m.position), [tuple(m.position[:2])])
            heading = angle_error(
                route_heading + math.radians(active["heading_deg"] or 0), 0
            )
            heading_done, crossed, opening, bounds, goal, stalls = (
                False,
                False,
                None,
                None,
                None,
                0,
            )
            region, bound_route_index = (None, 0)
            progress_anchor, best_distance, visibility_misses = (None, None, 0)
            shadow_stalls = 0
            rejected_passages = []
            unbound_passages = []
            progress_positions = [entry[:2]]
            target_id = bind_object(
                request,
                endpoint,
                f"requirement-{index + 1}",
                instruction,
                active,
                memory,
                bindings,
            )
            if target_id is not None:
                bindings[active["target"]] = target_id
            m.event(
                "navigation_requirement_started",
                number=index + 1,
                requirement=active,
                entry_position=entry,
                heading_rad=heading,
            )
        key = f"navigation-{decision:03d}"
        mapping = GeometryMap()
        views, panorama = ([], None)
        if active["until"] != ["heading"]:
            _, _, _, views, panorama = m.scan_panorama(key)
            for view in views:
                held(mapping.observe, view["position"], view["yaw"], view["depth"])
        Path(key + "-map.json").write_text(json.dumps(mapping.snapshot()))
        route.append(tuple(m.position[:2]))
        if not places or all(
            (math.dist(m.position[:2], p["position"]) > 0.65 for p in places)
        ):
            places.append(
                {
                    "id": f"place_{len(places) + 1}",
                    "position": tuple(m.position[:2]),
                    "decision": decision,
                }
            )
        observed = {"status": "not_requested"}
        if active["target"] is not None and "crossed" not in active["until"]:
            task = {
                "command": "Locate " + active["target"],
                "grounding_target": active["target"],
                "completion_condition": "The complete object description, including its relations, is visually supported.",
            }
            compatible = (
                (lambda p: held(bypass_candidate, mapping, p, entry, heading))
                if active["side"]
                else None
            )
            observed = observe_object(
                request,
                endpoint,
                key,
                task,
                panorama,
                views,
                memory,
                decision,
                target_id,
                compatible,
            )
            if target_id is not None and observed.get("status") != "observed":
                retry = observe_object(
                    request,
                    endpoint,
                    key + "-reacquire",
                    task,
                    panorama,
                    views,
                    memory,
                    decision,
                    position_filter=compatible,
                )
                if retry.get("object_id") == target_id:
                    observed = retry
            if observed.get("status") == "observed":
                if target_id is not None and observed["object_id"] != target_id:
                    raise RuntimeError("navigation_object_identity_changed")
                target_id = observed["object_id"]
                bindings[active["target"]] = target_id
            record_now = memory.records.get(observed.get("object_id"), {})
            sample = next(
                (
                    o
                    for o in record_now.get("observations", [])
                    if o["image"] == observed.get("image")
                ),
                None,
            )
            m.event("navigation_object", number=index + 1, sample=sample, **observed)
        record = memory.records.get(target_id)
        if record is not None and "near" in active["until"]:
            if progress_anchor is None:
                progress_anchor = tuple(record["observations"][0]["position_ned_m"])
                best_distance = math.dist(m.position, progress_anchor)
            visibility_misses = (
                0 if observed.get("status") == "observed" else visibility_misses + 1
            )
            if goal is not None and visibility_misses >= 2 and True:
                m.event(
                    "navigation_goal_released",
                    number=index + 1,
                    goal=goal,
                    reason="target_visibility_lost",
                )
                goal = None
        if record is not None and active["side"]:
            measured = held(object_bounds, mapping, record, heading)
            if measured is not None:
                if bounds is None:
                    bounds = measured
                else:
                    for k in ("forward_min", "right_min"):
                        bounds[k] = min(bounds[k], measured[k])
                    for k in ("forward_max", "right_max"):
                        bounds[k] = max(bounds[k], measured[k])
        if opening is not None:
            crossing_route = route[bound_route_index:]
            crossed_now = (
                any(
                    (
                        opening.crossed_between(a, b, CLEARANCE)
                        for a, b in zip(crossing_route, crossing_route[1:])
                    )
                )
                and opening.offsets(m.position[:2])[0] >= 0.55
                and (
                    abs(opening.offsets(m.position[:2])[1])
                    <= opening.width / 2 - CLEARANCE
                )
            )
            if crossed_now and (not crossed):
                crossed = True
                portal = {
                    "id": region["id"] if region else f"opening_{len(portals) + 1}",
                    "target": active["target"] if region else None,
                    **asdict(opening),
                    "verified_crossing": True,
                }
                portals.append(portal)
                m.event("navigation_crossed", number=index + 1, **portal)
                if "crossed" not in active["until"]:
                    opening, goal, crossed = (None, None, False)
        if opening is None and "crossed" in active["until"]:
            checks = []
            candidate, grounded = ground_passage(
                request,
                endpoint,
                key,
                instruction,
                active,
                views,
                m.position,
                heading,
                portals + rejected_passages,
                region,
                detect=lambda *args: held(find_passages, *args),
                mapping=mapping,
                checks=checks,
                validate=lambda *args: held(passage_route, *args),
            )
            m.event("navigation_passage_validation", number=index + 1, checks=checks)
            for check in checks:
                if check["validation"]["status"] == "ready":
                    candidate_gap = Doorway(**check["candidate"])
                    if all(
                        (
                            math.dist(candidate_gap.center, p.center) > 0.8
                            for p in unbound_passages
                        )
                    ):
                        unbound_passages.append(candidate_gap)
            if candidate is not None:
                opening = candidate
                if region is None:
                    region = {"id": f"passage_{len(regions) + 1}", **grounded}
                    regions.append(region)
                else:
                    region.update(grounded)
                bound_route_index = len(route) - 1
                target_id = region["id"]
                progress_anchor = tuple(
                    grounded.get("validation", {}).get("goal", opening.center)
                )
                best_distance = math.dist(m.position[:2], progress_anchor)
                m.event("navigation_passage_grounded", number=index + 1, **region)
        elif (
            opening is None
            and uses_opening(active)
            and (observed.get("status") != "observed")
        ):
            points = np.concatenate(
                [
                    depth_wall_points(v["depth"], v["position"][:2], v["yaw"])
                    for v in views
                ]
            )
            candidate = held(find_opening, points, m.position[:2], heading, 2.4)
            if candidate is not None and all(
                (math.dist(candidate.center, p["center"]) > 0.8 for p in portals)
            ):
                validation = held(
                    passage_route,
                    mapping,
                    tuple(m.position),
                    candidate,
                    active,
                    heading,
                )
                m.event(
                    "navigation_passage_validation",
                    number=index + 1,
                    checks=[{"candidate": asdict(candidate), "validation": validation}],
                )
                if validation["status"] != "ready":
                    candidate = None
            if candidate is not None and all(
                (math.dist(candidate.center, p["center"]) > 0.8 for p in portals)
            ):
                answer = choose(
                    request,
                    endpoint,
                    key + "-opening",
                    {
                        "instruction": instruction,
                        "requirement": active,
                        "opening": asdict(candidate),
                        "question": "Is this measured opening an instruction-compatible route in the requested direction?",
                    },
                    [
                        ("yes", "The observed opening is compatible."),
                        ("uncertain", "Not verified."),
                    ],
                    panorama,
                )
                if answer["choice"] == "yes":
                    opening = candidate
        current_heading = heading_done and abs(angle_error(m.attitude, heading)) < 0.085
        evidence = measured_predicates(
            active,
            m.position,
            entry,
            current_heading,
            observed,
            views,
            route,
            bounds,
            crossed,
            memory,
        )
        if "crossed" in active["until"]:
            evidence.update(target_grounded=region is not None, passage_id=target_id)
            evidence["crossed"] = crossed and region is not None
        planning = {}
        candidates = held(
            movement_candidates,
            mapping,
            tuple(m.position),
            active,
            heading,
            [p["position"] for p in places],
            opening,
            bounds,
            record,
            goal,
            planning,
            unbound_passages,
        )
        if (
            goal is not None
            and "near" in active["until"]
            and (not any((math.dist(c["goal"], goal) < 0.15 for c in candidates)))
        ):
            m.event(
                "navigation_goal_released",
                number=index + 1,
                goal=goal,
                reason="no_target_progress_candidate",
            )
            goal = None
        m.event("navigation_planning", number=index + 1, decision=decision, **planning)
        state = {
            "relation": relation(active),
            "requirement_number": index + 1,
            "verified_requirements": index,
            "position_ned_m": m.position,
            "route_heading_rad": heading,
            "evidence": evidence,
            "target_id": target_id,
            "observation_status": observed["status"],
            "decisions_without_progress": stalls,
            "recent_actions": history[-6:],
            "visited_places": places[-8:],
            "crossed_openings": portals[-4:],
        }
        completion = None
        if completion is not None and completion["choice"] == "complete":
            action, answer = ({"name": "verify", "kind": "verify"}, completion)
        else:
            action, answer = select_action(
                request, endpoint, key, instruction, active, state, candidates, panorama
            )
        m.event(
            "navigation_candidates",
            number=index + 1,
            decision=decision,
            candidates=candidates,
            state=state,
        )
        m.event(
            "navigation_action",
            number=index + 1,
            decision=decision,
            action=action,
            evidence=evidence,
            answer=answer,
        )
        Path("navigation-state.json").write_text(
            json.dumps(
                {
                    "requirements": requirements,
                    "active_index": index,
                    "bindings": bindings,
                    "objects": memory.records,
                    "regions": regions,
                    "places": places,
                    "openings": portals,
                },
                indent=2,
            )
        )
        result = "observed"
        if action["kind"] == "stop":
            return m.abort("navigation_model_stopped")
        if action["kind"] == "rotate":
            detail = rotate(m, action["heading"])
            heading_done = True
            result = "rotation_verified"
            m.event("navigation_rotated", **detail)
        elif action["kind"] == "verify":
            confirmation = (
                {
                    "choice": "verified",
                    "source": "vlm_completion",
                    "judgment": completion,
                }
                if completion is not None and completion["choice"] == "complete"
                else verify_requirement(
                    request, endpoint, key, instruction, active, evidence, panorama
                )
            )
            if confirmation["choice"] == "verified":
                m.event(
                    "navigation_requirement_verified",
                    number=index + 1,
                    requirement=active,
                    evidence=evidence,
                    position_ned_m=m.position,
                    object_id=target_id,
                    confirmation=confirmation,
                )
                route_heading = (
                    opening.heading
                    if "crossed" in active["until"] and opening is not None
                    else heading
                )
                index, active = (index + 1, None)
                result = "requirement_verified"
                Path("navigation-state.json").write_text(
                    json.dumps(
                        {
                            "requirements": requirements,
                            "active_index": index,
                            "mission_completed": index == len(requirements),
                            "bindings": bindings,
                            "objects": memory.records,
                            "regions": regions,
                            "places": places,
                            "openings": portals,
                        },
                        indent=2,
                    )
                )
            else:
                result = "verification_uncertain"
        elif action["kind"] == "move":
            goal = action["goal"]
            next_point = action["path"][1]
            yaw = math.atan2(
                next_point[1] - m.position[1], next_point[0] - m.position[0]
            )
            rotate(m, yaw)
            _, _, depth = m.observe()
            clear = clearance(depth, allow_no_return=True)
            remaining = math.dist(m.position[:2], next_point)
            advance = verified_step(
                clear,
                min(0.65, remaining),
                m.forward_buffer,
                minimum=min(0.04, remaining),
            )
            result = "depth_veto"
            if advance:
                start = tuple(m.position[:2])
                target = (
                    start[0] + advance * math.cos(yaw),
                    start[1] + advance * math.sin(yaw),
                )
                result = m.settle(
                    (*target, m.down, yaw),
                    check_forward=True,
                    position_tolerance=min(0.06, advance / 3),
                    allow_no_return=True,
                )
                m.navigation_hold = (
                    target if result == "reached" else tuple(m.position[:2])
                )
                route.append(tuple(m.position[:2]))
                m.event(
                    "navigation_move",
                    number=index + 1,
                    start=start,
                    target=target,
                    advance_m=advance,
                    clearance_m=clear,
                    result=result,
                )
            else:
                m.event(
                    "navigation_depth_veto",
                    number=index + 1,
                    waypoint=action["waypoint"],
                    position_ned_m=m.position,
                    clearance_m=clear,
                    remaining_m=remaining,
                )
            if result not in ("reached", "depth_veto", "action_timeout"):
                raise RuntimeError("navigation_move_" + result)
            if result != "reached":
                goal = None
        history.append(
            {
                "decision": decision,
                "action": action["name"],
                "result": result,
                "goal": action.get("goal"),
                "waypoint": action.get("waypoint"),
                "position_ned_m": tuple(m.position),
            }
        )
        novel = result == "reached" and all(
            (math.dist(m.position[:2], p) > 0.2 for p in progress_positions)
        )
        if novel:
            progress_positions.append(tuple(m.position[:2]))
        progress, best_distance = objective_progress(
            requirements[index] if active is not None else requirements[index - 1],
            result,
            novel,
            tuple(m.position),
            progress_anchor,
            best_distance,
        )
        shadow_progress = progress
        shadow_stalls = 0 if shadow_progress else shadow_stalls + 1
        stalls = 0 if progress else stalls + 1
        m.event(
            "navigation_progress",
            decision=decision,
            progress=progress,
            stalls=stalls,
            best_distance_m=best_distance,
            anchor=progress_anchor,
            visibility_misses=visibility_misses,
            shadow_full_progress=shadow_progress,
            shadow_full_stalls=shadow_stalls,
        )
        if stalls == 3 and True:
            goal = None
            crossing_route = route[bound_route_index:]
            passage_retained = (
                region is not None
                and opening is not None
                and (
                    max(
                        opening.offsets(m.position[:2])[0],
                        opening.offsets(metric(cell(m.position)))[0],
                    )
                    >= -0.3
                    or any(
                        (
                            opening.crossed_between(a, b, CLEARANCE)
                            for a, b in zip(crossing_route, crossing_route[1:])
                        )
                    )
                )
            )
            if not crossed and (not passage_retained):
                if region is not None:
                    rejected_passages.append({"center": region["center"]})
                    region, progress_anchor, best_distance = (None, None, None)
                opening = None
            m.event(
                "navigation_recovery",
                number=index + 1,
                reason="no_new_position_or_verified_requirement",
                passage_retained=passage_retained,
                passage_id=region["id"] if region else None,
            )
        if stalls > 6:
            return m.abort("navigation_no_progress")
    return m.abort("navigation_decision_budget")
