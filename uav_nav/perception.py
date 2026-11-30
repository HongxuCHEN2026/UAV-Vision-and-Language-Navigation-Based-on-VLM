"""Separate RGB localization, deterministic depth facts and offline decisions.

Saved cell percentiles are proxies, not object ranges or flight authorization.
"""
from copy import deepcopy
import json
import math
import re


def localization_case(axis):
    if axis == "coordinates":
        return {"state": {"question": "Divide the image into 6 equal rows top to bottom and 8 equal columns left to right. Locate the center of the visible red target region. If clipped by the image edge, use the center of the visible portion. Use only the image. Return only compact JSON [row,column], with integer row 1-6 and column 1-8, without spaces. Return null if no red region is visible. No explanation or markdown."}}
    if axis == "cell":
        return {"state": {"question": "Divide the image into 6 equal rows top to bottom and 8 equal columns left to right. Which cell contains the center of the visible red target region? RrCc means row r, column c, both numbered from 1. If clipped by the image edge, use the center of the visible portion. Use only the image. Choose not_visible only if no red region is visible."},
                "choices": [{"name": f"R{r}C{c}"} for r in range(1, 7) for c in range(1, 9)]
                           + [{"name": "not_visible", "description": "No red region is visible."}]}
    if axis not in ("row", "column"):
        raise ValueError("axis must be row or column")
    count, direction = (6, "top to bottom") if axis == "row" else (8, "left to right")
    return {"state": {"question": f"Divide the image into {count} equal {axis}s, numbered 1 to {count} from {direction}. Which {axis} contains the center of the visible red target region? If clipped by the image edge, use the center of the visible portion. Use only the image. Choose not_visible only if no red region is visible."},
            "choices": [{"name": f"{axis}_{i}", "description": f"{axis.capitalize()} {i} of {count}."}
                        for i in range(1, count + 1)] + [{"name": "not_visible", "description": "No red region is visible."}]}


def parse_coordinates(text):
    if not isinstance(text, str) or len(text) > 32:
        raise ValueError("invalid coordinate JSON")
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid coordinate JSON") from exc
    if value is not None and (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int for v in value) or not 1 <= value[0] <= 6 or not 1 <= value[1] <= 8):
        raise ValueError("coordinates must be [row 1-6,column 1-8] or null")
    return value


def cell_axes(choice):
    if choice is None or choice == "not_visible":
        return [choice, choice]
    match = re.fullmatch(r"R([1-6])C([1-8])", choice) if isinstance(choice, str) else None
    if not match:
        raise ValueError("invalid localization cell")
    return ["row_" + match[1], "column_" + match[2]]


def target_facts(row_choice, column_choice, grid, observation_id):
    threshold = 2.5
    if not isinstance(observation_id, str) or not observation_id:
        raise ValueError("observation identity required")
    if not isinstance(grid, list) or len(grid) != 6 or any(not isinstance(row, list) or len(row) != 8 for row in grid):
        raise ValueError("expected 6x8 grid")
    for row in grid:
        for value in row:
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= .08):
                raise ValueError("depth must be valid meters or null")
    for axis, choice in (("row", row_choice), ("column", column_choice)):
        allowed = [c["name"] for c in localization_case(axis)["choices"]]
        if choice is not None and choice not in allowed:
            raise ValueError("invalid localization choice")
    facts = {"observation_id": observation_id, "scope": "offline_cell_proxy_only",
             "depth_basis": "Recorded 6x8 patch 10th percentiles; not exact target range.",
             "target_visible": None, "target_cell_one_based": None, "cell_depth_m": None,
             "range_category": "unknown", "range_threshold_m": threshold,
             "inspection_range_supported": False, "reason": "localization_unavailable"}
    if row_choice is None or column_choice is None:
        return facts
    if row_choice == column_choice == "not_visible":
        facts.update(target_visible=False, range_category="not_visible", reason="no_target_localized")
    elif "not_visible" in (row_choice, column_choice):
        facts["reason"] = "localization_disagreement"
    else:
        row, column = int(row_choice[4:]), int(column_choice[7:])
        value = grid[row - 1][column - 1]
        facts.update(target_visible=True, target_cell_one_based=[row, column], cell_depth_m=value,
                     reason="unknown_cell_depth" if value is None else "selected_cell_depth")
        if value is not None:
            facts.update(range_category="within_2_5m" if value <= threshold else "beyond_2_5m",
                         inspection_range_supported=value <= threshold)
    return facts


def decision_state(state, facts, *, simulation=False):
    # Whitelist navigation inputs: never propagate raw depth, detector labels or image-derived hints.
    keys = ("mission", "pose_ned", "yaw_rad", "front_clearance_m", "recent_actions",
            "scan_steps_at_position", "progress", "goal_offset_body_m")
    result = {k: deepcopy(state[k]) for k in keys if k in state}
    # Observation IDs stay in transport/logs: diagnostic sample names can encode evaluator labels.
    result["target_facts"] = {k: deepcopy(v) for k, v in facts.items() if k != "observation_id"}
    result["instruction"] = (
        "Choose using the supplied target_facts; do not estimate distance yourself. "
        "report_target is allowed only when inspection_range_supported is true. "
        "Far, absent, ambiguous or unknown-depth targets cannot be reported. "
        "Continue exploring: if scan is offered and fewer than 6 scans are complete, select scan; "
        "otherwise choose an offered checked viewpoint toward the target or unexplored space. "
        "Do not keep hovering when a safe useful option exists. If following a goal, use its measured offset "
        "and the offered checked movements. Hold when no safe useful option is available. "
        "Unknown depth never authorizes translation. "
        + ("These coarse facts support only simulated action proposals, not confirmed target reports; "
           "independent geometry, freshness and inspection checks remain necessary." if simulation else
           "These coarse facts support only offline evaluation, "
           "not flight authorization; independent geometry, freshness and inspection checks remain necessary."))
    return result


def guarded_choice(choice, facts, age_seconds):
    """Diagnostic guard only: return a proposal, never issue a navigation command."""
    if not math.isfinite(age_seconds) or not 0 <= age_seconds <= 5:
        return "hold", "pipeline_observation_expired"
    if choice == "report_target" and not facts["inspection_range_supported"]:
        return "hold", "report_not_supported"
    return choice, None
