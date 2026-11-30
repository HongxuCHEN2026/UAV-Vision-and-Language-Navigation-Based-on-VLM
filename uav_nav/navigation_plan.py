"""Declarative navigation requirements, independent of the motion action vocabulary."""

import json
import math
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

NAVIGATION_PLAN_TIMEOUT_S = 180


FIELDS = {"command", "target", "heading_deg", "travel", "side", "until", "distance_m"}
PREDICATES = {"heading", "visible", "crossed", "passed", "near"}


def navigation_prompt(mission, clause=None):
    return (
        "Translate this fixed-altitude drone mission into ordered requirements, not a fixed action route. "
        "Return ONLY a JSON array of 1 to 8 objects, each with EXACTLY these keys: "
        "command (original clause), target (complete object description or complete traversable passage description, null only for a pure turn), "
        "heading_deg (desired route heading change at clause entry, positive right, negative left, "
        "180 for turn back; null if unspecified), travel ('forward' if directed forward, otherwise 'any'), "
        "side ('left' or 'right' for the UAV's side of the TARGET when passing it, otherwise null), "
        "until (nonempty array of required predicates), distance_m (near threshold, otherwise null). "
        "travel is a restriction, not a description of the UAV's motion. Use 'forward' ONLY when "
        "the active clause explicitly requires forward/straight travel. An ordinary approach through "
        "open space uses travel 'any', since the target may be in any direction. "
        "Crossing a named passage without explicit straight/forward travel or a turn setting its direction "
        "also uses travel 'any': 'through' alone does not restrict the search to the current forward direction. "
        "Predicates: heading = verified in-place orientation change; visible = fresh visual identity; "
        "crossed = cross(target): measured passage through the specifically named traversable passage "
        "AND stopping just beyond its plane; passed = bypass(target, side): measured passage "
        "beyond the named obstacle on the required side; near = fresh same-object identity and actual approach "
        "motion with measured surface distance below distance_m. Default approach threshold is 0.5 m. "
        "cross(target) MUST retain the full passage description in target, including relations to nearby objects. "
        "Supported crossing targets are bounded planar passages: doorways, archways, or gaps between obstacles. "
        "A solid object cannot be crossed through; crossing an entire room or an extended corridor is unsupported. "
        "near applies ONLY to approaching a named physical object. Stopping just inside a room or "
        "beyond an opening is already part of crossed; it must NOT add near or a distance_m threshold. "
        "All listed predicates must pass. Preserve every order, direction, number, object attribute "
        "and spatial relation. Copy the full noun phrase into target, including its support description. "
        "Separate a standalone turn from subsequent translation. A turn setting up a crossing belongs "
        "to that crossing: heading_deg sets its direction; until is ['crossed']. A pure rotation uses "
        "until ['heading'], null target, travel 'any', null side/distance_m. "
        "'Continue through openings until finding X' is one requirement with travel 'forward', "
        "until ['visible'], target X: do not guess a crossing count. Crossing an opening alone does "
        "not satisfy it. Finding and approaching are separate when both are requested. "
        "bypass(target, side) applies to any grounded obstacle, such as a cabinet, box, or sofa. "
        "Side is the UAV's route side relative to the target, fixed to the heading at clause entry. "
        "'Fly around the right side of X', 'bypass X on its right', and 'pass to the right of X' "
        "all mean side 'right', until ['passed']. Their left-side forms mean side 'left'. "
        "'Keep X on your right', 'keep X on the right', and 'while keeping it on the right' "
        "all mean side 'left', because the OBJECT stays on the UAV's right. "
        "Their 'keep ... left' forms mean side 'right'. Resolve pronouns using the original mission. "
        "Do not confuse keeping the OBJECT right (side left) with flying around the right side OF X (side right). "
        "Never invent coordinates, objects or actions. Unsupported requirements (vertical flight, "
        "counting rooms, exact translation distances, return to an unrepresented place, or conditions "
        "not expressible by these predicates) must return [] rather than silently dropping them. "
        "Example: Turn left and cross the opening, then approach the crate.\n"
        '[{"command":"Turn left and cross the opening.","target":"the opening","heading_deg":-90,'
        '"travel":"forward","side":null,"until":["crossed"],"distance_m":null},'
        '{"command":"Approach the crate.","target":"the crate","heading_deg":null,'
        '"travel":"any","side":null,"until":["near"],"distance_m":0.5}]\n'
        "Mission context: " + json.dumps(mission) +
        ("\nCompile ONLY this active clause into an array of EXACTLY ONE object. "
         "Other clauses are context for resolving object references, not commands to compile here. "
         "Keep the active command text unchanged: " + json.dumps(clause) if clause is not None else "")
    )


def validate_navigation_plan(steps):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("Unsupported or empty navigation requirements")
    for step in steps:
        if not isinstance(step, dict) or set(step) != FIELDS:
            raise ValueError("Invalid navigation requirement fields")
        command, target = step["command"], step["target"]
        if not isinstance(command, str) or not command.strip() or len(command) > 400:
            raise ValueError("Invalid navigation command")
        if target is not None and (not isinstance(target, str) or not target.strip() or len(target) > 200):
            raise ValueError("Invalid navigation target")
        until = step["until"]
        if (not isinstance(until, list) or not until or any(not isinstance(p, str) for p in until)
                or len(set(until)) != len(until) or not set(until) <= PREDICATES):
            raise ValueError("Unsupported completion predicate")
        if step["travel"] not in ("any", "forward") or step["side"] not in (None, "left", "right"):
            raise ValueError("Invalid route constraint")
        angle = step["heading_deg"]
        if angle is not None and (type(angle) not in (int, float) or not math.isfinite(angle)
                                  or not -180 <= angle <= 180):
            raise ValueError("Invalid relative heading")
        distance = step["distance_m"]
        if "near" in until:
            if type(distance) not in (int, float) or not math.isfinite(distance) or not .4 <= distance <= 2:
                raise ValueError("Unsupported near threshold (0.4 to 2 metres)")
        elif distance is not None:
            raise ValueError("Distance without a near predicate")
        if bool(set(until) & {"visible", "near", "passed", "crossed"}) != (target is not None):
            raise ValueError("Spatial and object predicates require an explicit target")
        if ("passed" in until) != (step["side"] is not None):
            raise ValueError("Passing requires a side constraint")
        if "heading" in until and (until != ["heading"] or angle is None or target is not None
                                   or step["travel"] != "any"):
            raise ValueError("In-place rotation must be a separate requirement")
        if "crossed" in until and until != ["crossed"]:
            raise ValueError("Crossing must be independently verified")
    return steps


def request_navigation_plan(endpoint, instruction):
    payload = {"observation_id": "navigation-requirements", "timestamp": time.time(),
               "input_mode": "navigation_plan", "state": {"mission": instruction}}
    request = Request(endpoint + "/evaluate", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=NAVIGATION_PLAN_TIMEOUT_S + 2) as response:
            answer = json.load(response)
    except HTTPError as exc:
        raise ValueError(f"Navigation planning HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc
    if (not isinstance(answer, dict) or answer.get("observation_id") != payload["observation_id"]
            or answer.get("input_mode") != "navigation_plan"):
        raise ValueError("Navigation plan response mismatch")
    return validate_navigation_plan(answer.get("steps"))
