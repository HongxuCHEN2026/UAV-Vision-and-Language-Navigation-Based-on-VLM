"""Qwen prompt and output validation for sequential navigation commands."""

import json


MAX_TASKS = 6
MAX_STEP_CHARS = 200
PLAN_TIMEOUT_S = 90

EXAMPLE = {
    "mission": "Fly through the open arch, then find the blue crate by the shelves and approach it.",
    "steps": [
        {"command": "Fly through the open arch.",
         "completion_condition": "The drone has fully crossed the arch into the next room."},
        {"command": "Find the blue crate by the shelves.",
         "completion_condition": "The blue crate beside the shelves is clearly visible in the camera image."},
        {"command": "Approach the blue crate through open space.",
         "completion_condition": "The crate is visibly close after approaching it."},
    ],
}


def plan_prompt(mission):
    return (
        "Split the mission into one to six short, sequential commands for a drone that flies "
        "horizontally at a fixed altitude. Preserve route order, landmarks, directions and numeric "
        "constraints. Keep a right or left turn with the movement it sets up. Make turn back / "
        "turn around a separate command: rotate in place to face the opposite direction, then stop, "
        "before any subsequent flight. Keep a stop immediately after a turn in that turn's "
        "completion condition, not as an additional command. Use concrete completion conditions "
        "and preserve conditional search: 'continue forward through openings until you find X' "
        "is ONE ongoing search command completed when X is visually identified. Do not expand it "
        "into a guessed number of crossings or a separate unconditional crossing and find. "
        "that can be checked from the onboard image or measured motion. Separate finding a target "
        "from approaching it when the mission asks for both. Do not invent new landmarks, distances "
        "or actions. Return only a JSON array of objects with the keys command and completion_condition.\n"
        f"Example mission: {EXAMPLE['mission']}\n"
        f"Example answer: {json.dumps(EXAMPLE['steps'])}\n"
        f"Mission to split: {json.dumps(mission)}"
    )


def validate_plan(steps):
    fields = {"command", "completion_condition"}
    if (not isinstance(steps, list) or not 1 <= len(steps) <= MAX_TASKS
            or any(not isinstance(step, dict) or step.keys() != fields
                   or any(not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_STEP_CHARS
                          or "\n" in text or "\r" in text for text in step.values()) for step in steps)):
        raise ValueError("Task plan must contain one to six short commands with completion conditions")
    normalized = [{key: value.strip() for key, value in step.items()} for step in steps]
    if len({step["command"].casefold() for step in normalized}) != len(normalized):
        raise ValueError("Task plan repeats a command")
    return normalized
