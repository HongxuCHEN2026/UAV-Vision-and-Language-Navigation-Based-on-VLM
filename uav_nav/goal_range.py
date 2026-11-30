"""Measure the active command's visual goal with aligned onboard RGB-D."""

import base64
import io
import math
import re
import time

from PIL import Image, ImageDraw, ImageFont

from uav_nav.client import evaluate
from uav_nav.panorama import HEADINGS, patch_range


LIMIT_M = .50


def requires_proximity(endpoint, key, task):
    choices = [
        {"name": "proximity", "description": "The command ends with being close to a named physical object."},
        {"name": "other", "description": "The command ends with another outcome, such as crossing, passing or seeing."},
    ]
    state = {**task, "question": "Does this command explicitly require ending near a physical object? "
             "A command to cross an opening AND stop near an object requires proximity. Passing an "
             "object, crossing an opening or finding an object alone does not require proximity."}
    request = {"observation_id": key, "timestamp": time.time(), "input_mode": "state_only",
               "state": state, "choices": choices, "scoring": {"passes": 2}}
    return evaluate(endpoint, request)["choice"] == "proximity"


def encode(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def goal_name(task):
    if "grounding_target" in task:
        return task["grounding_target"]
    matches = re.findall(r"\b(?:stop\s+(?:near|beside|next\s+to)|approach)\s+(.+?)"
                         r"(?:\s+through\s+open\s+space\b|[.!?,;]|$)", task["command"], re.IGNORECASE)
    return matches[-1].strip() if matches else f"the physical landmark named in the active command {task['command']!r}"


def select_goal_view(endpoint, key, task, panorama, waypoint_overlays=True, *, evaluate_fn=None):
    views = {f"view_{number}": number for number in range(1, len(HEADINGS) + 1)}
    choices = [{"name": name, "description": f"The tile labeled VIEW {number}."}
               for name, number in views.items()]
    choices.append({"name": "not_visible", "description": "The goal is not identifiable in any view."})
    question = (f"Which of the six views shows {goal_name(task)} most clearly? "
                "Compare all six tiles equally and choose the view where you can best identify the object "
                "and its visible outline. ")
    if waypoint_overlays:
        question += "Ignore the waypoint marks. "
    state = {**task, "question": question + "Choose not_visible if no view shows it."}
    request = {"observation_id": key, "timestamp": time.time(), "input_mode": "vision",
               "state": state, "choices": choices, "image_base64": base64.b64encode(panorama).decode("ascii")}
    answer = (evaluate_fn or evaluate)(endpoint, request)
    name = answer["choice"]
    return views.get(name), answer["probabilities"][name]


def measure_goal(endpoint, key, task, rgb, depth, *, evaluate_fn=None):
    if rgb.shape[:2] != depth.shape:
        raise ValueError("The goal measurement requires aligned RGB-D")
    frame = Image.fromarray(rgb)
    marked = frame.copy()
    draw = ImageDraw.Draw(marked)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    w, h = frame.size
    marks = {f"r{r+1}c{c+1}": ((2*c+1)*w//10, (2*r+1)*h//10) for r in range(5) for c in range(5)}
    for name, (x, y) in marks.items():
        draw.ellipse((x-3, y-3, x+3, y+3), outline="white", width=1)
        draw.rectangle((x-13, y+5, x+14, y+19), fill="#14231d")
        draw.text((x, y+12), name, anchor="mm", font=font, fill="white")
    choices = [{"name": name, "description": f"Mark {name} at pixel ({x},{y})."}
               for name, (x, y) in marks.items()]
    choices.append({"name": "not_visible", "description": "No marked point falls inside the visible goal object."})
    state = {**task, "question": f"Select one marked point inside the visible outline of {goal_name(task)}. "
             "Prefer a point near the center of the visible object. "
             "If no marked point lies inside the object, choose not_visible."}
    request = {"observation_id": key, "timestamp": time.time(), "input_mode": "vision",
               "state": state, "choices": choices, "image_base64": base64.b64encode(encode(marked)).decode("ascii")}
    answer = (evaluate_fn or evaluate)(endpoint, request)
    name = answer["choice"]
    point = marks.get(name)
    distance = patch_range(depth, *point) if point is not None else None
    if point is not None:
        x, y = point
        ImageDraw.Draw(frame).rectangle((x-8, y-8, x+8, y+8), outline="#fff26a", width=2)
    evidence = {"mark": name, "point_px": point, "range_m": distance,
                "range_status": "valid" if distance is not None else "unknown",
                "localization_score": answer["probabilities"][name]}
    return evidence, encode(frame)


def within_goal_range(evidence):
    value = evidence["range_m"]
    return (evidence["range_status"] == "valid" and value is not None
            and math.isfinite(value) and 0 <= value < LIMIT_M)
