import json
import math
import urllib.error
import urllib.request
from uav_nav.perception import parse_coordinates
from uav_nav.adapter import ADAPTER, uses_localization_adapter


def validate_coordinate_response(result, observation_id):
    if not isinstance(result, dict):
        raise ValueError("coordinate response must be an object")
    if result.get("observation_id") != observation_id or result.get("input_mode") != "coordinates":
        raise ValueError("coordinate observation/mode mismatch")
    if type(result.get("format_valid")) is not bool or "probabilities" in result or "passes" in result:
        raise ValueError("invalid coordinate response format")
    tokens, latency = result.get("generated_tokens"), result.get("latency_seconds")
    if (type(tokens) is not int or not 0 <= tokens <= 8 or type(latency) not in (int, float)
            or not math.isfinite(latency) or latency < 0 or not isinstance(result.get("raw_text"), str)):
        raise ValueError("invalid coordinate response metadata")
    if result["format_valid"]:
        value = parse_coordinates(result["raw_text"])
        choice = "not_visible" if value is None else f"R{value[0]}C{value[1]}"
        if (result.get("finish_reason") != "stop" or tokens == 0 or result.get("parse_error") is not None
                or parse_coordinates(json.dumps(result.get("coordinates"))) != value or result.get("choice") != choice):
            raise ValueError("coordinate parse/response mismatch")
    elif (result.get("choice") is not None or result.get("coordinates") is not None
          or not isinstance(result.get("parse_error"), str) or not result["parse_error"]):
        raise ValueError("invalid coordinates must remain unknown")
    return result


def evaluate(endpoint, payload):
    request = urllib.request.Request(endpoint + "/evaluate",
        data=json.dumps(payload, allow_nan=False).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"scorer HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc
    if payload.get("input_mode") == "coordinates":
        return validate_coordinate_response(result, payload["observation_id"])
    expected_adapter = ADAPTER['weights_sha256'] if uses_localization_adapter(payload) else None
    if result.get('adapter_sha256') != expected_adapter:
        raise ValueError('response adapter mismatch')
    names = [item["name"] for item in payload["choices"]]
    probabilities = result.get("probabilities", {})
    if result.get("observation_id") != payload["observation_id"]:
        raise ValueError("observation ID mismatch")
    if set(probabilities) != set(names) or result.get("choice") not in names:
        raise ValueError("candidate mismatch")
    if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
           or not 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("invalid probabilities")
    if abs(sum(probabilities.values()) - 1) > 1e-5:
        raise ValueError("probabilities do not sum to one")
    return result
