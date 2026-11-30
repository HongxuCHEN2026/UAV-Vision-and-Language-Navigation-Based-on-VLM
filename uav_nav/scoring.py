import base64
import binascii
import io
import json
import math
import string
import time
from uav_nav.perception import parse_coordinates
from uav_nav.adapter import ADAPTER, uses_localization_adapter, verify_adapter
from uav_nav.task_plan import plan_prompt, validate_plan
from uav_nav.navigation_plan import navigation_prompt, validate_navigation_plan

MAX_CHOICES = 49
LABELS = (string.ascii_uppercase + string.ascii_lowercase)[:MAX_CHOICES]


def validate_request(data, now=None):
    now = time.time() if now is None else now
    if not isinstance(data, dict):
        raise ValueError("request must be an object")
    if not isinstance(data.get("observation_id"), str) or not data["observation_id"]:
        raise ValueError("observation_id is required")
    timestamp = data.get("timestamp")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be Unix seconds")
    if not math.isfinite(timestamp) or not -.5 <= now - timestamp <= 5:
        raise ValueError("stale or future observation")
    mode = data.get("input_mode", "vision")
    if mode in ("task_plan", "navigation_plan"):
        if set(data) != {"observation_id", "timestamp", "input_mode", "state"}:
            raise ValueError("Task planning accepts only a mission")
        state = data["state"]
        mission = state.get("mission") if isinstance(state, dict) else None
        if not isinstance(mission, str) or set(state) != {"mission"} or not mission.strip() or len(mission) > 1500:
            raise ValueError("Task planning requires a nonempty mission of at most 1500 characters")
        return None
    if mode == "coordinates":
        if "choices" in data or "scoring" in data:
            raise ValueError("coordinates must not include choices or scoring orders")
    else:
        choices = data.get("choices")
        if not isinstance(choices, list) or not 2 <= len(choices) <= MAX_CHOICES:
            raise ValueError(f"provide 2 to {MAX_CHOICES} choices")
        names = []
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("choice must be an object")
            name = choice.get("name")
            if not isinstance(name, str) or not name.strip() or len(name) > 80:
                raise ValueError("invalid choice name")
            if not isinstance(choice.get("description", ""), str):
                raise ValueError("description must be text")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("duplicate choices")
        scoring_orders(data)
    if not isinstance(data.get("state"), dict):
        raise ValueError("state must be an object")
    if len(json.dumps(data["state"], allow_nan=False)) > 16000:
        raise ValueError("state too large")
    if mode not in ("vision", "state_only", "coordinates"):
        raise ValueError("invalid input_mode")
    adapted = uses_localization_adapter(data)
    if "check_completion" in data:
        if (data["check_completion"] is not True or mode != "vision" or adapted
                or any(not isinstance(data["state"].get(key), str) or not data["state"][key].strip()
                       for key in ("instruction", "completion_condition"))):
            raise ValueError("Task completion requires base vision, an instruction and a completion condition")
    if mode == "state_only":
        if "image_base64" in data:
            raise ValueError("state_only must not include an image")
        return None
    try:
        raw = base64.b64decode(data["image_base64"], validate=True)
    except (KeyError, ValueError, TypeError, binascii.Error) as exc:
        raise ValueError("valid image_base64 is required") from exc
    if not raw or len(raw) > 1_000_000:
        raise ValueError("image size limit")
    from PIL import Image
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 1_048_576:
            raise ValueError("image pixel limit")
        image = image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid image") from exc
    if adapted and image.size != (224, 184):
        raise ValueError("adapter requires guided native 160x120 RGB (224x184 canvas)")
    return image


def scoring_orders(data):
    """Separate answer-token assignment from the order of lines in the prompt."""
    names = [item["name"] for item in data["choices"]]
    config = data.get("scoring", {})
    if not isinstance(config, dict) or set(config) - {"passes", "label_order", "display_order"}:
        raise ValueError("invalid scoring configuration")
    passes = config.get("passes", 1)
    if type(passes) is not int or passes not in (1, 2, 4):
        raise ValueError("scoring passes must be 1, 2 or 4")
    labels = config.get("label_order", names)
    display = config.get("display_order", labels)
    for order in (labels, display):
        if (not isinstance(order, list) or any(not isinstance(n, str) for n in order)
                or len(order) != len(names) or set(order) != set(names)):
            raise ValueError("scoring orders must be permutations of choice names")
    # Equally spaced cyclic arrangements; fewer than four choices need fewer passes.
    offsets = sorted({i * len(names) // min(passes, len(names))
                      for i in range(min(passes, len(names)))})
    return [(labels[k:] + labels[:k], display[k:] + display[:k]) for k in offsets]


def aggregate_scores(results):
    names = list(results[0]["probabilities"])
    if any(set(r["probabilities"]) != set(names) for r in results):
        raise ValueError("inconsistent ensemble candidates")
    scores = {name: sum(r["probabilities"][name] for r in results) / len(results)
              for name in names}
    choice = max(scores, key=scores.get)
    return scores, choice, sum(r["choice"] == choice for r in results) / len(results)


def normalize_scores(names, label_ids, logprobs):
    values = []
    for token in label_ids:
        if token not in logprobs:
            raise ValueError("missing candidate log probability")
        item = logprobs[token]
        value = float(item.logprob if hasattr(item, "logprob") else item)
        if not math.isfinite(value):
            raise ValueError("nonfinite candidate log probability")
        values.append(value)
    largest = max(values)
    weights = [math.exp(value - largest) for value in values]
    total = sum(weights)
    probabilities = dict(zip(names, (weight / total for weight in weights)))
    return probabilities, sum(math.exp(min(0, value)) for value in values)


def choice_prompt(data, names, display, has_image=True):
    """Keep training and serving at the same answer-token boundary."""
    label_for = dict(zip(names, LABELS))
    descriptions = {item["name"]: item.get("description", "") for item in data["choices"]}
    options = "\n".join(f"{label_for[name]} = {name}: {descriptions[name]}" for name in display)
    return (("Use the camera image and measured state to choose one action. " if has_image
             else "Use the supplied measured state to choose one action. ")
            + "Do not invent unseen objects or assume unknown space is clear.\n"
            + json.dumps(data["state"], allow_nan=False, separators=(",", ":"))
            + "\nAllowed choices:\n" + options + "\nReturn only the single letter label.")


class Scorer:
    def __init__(self, model, adapter=None):
        from vllm import LLM
        self.localization_adapter = None
        if adapter is not None:
            from vllm.lora.request import LoRARequest
            self.localization_adapter = LoRARequest(ADAPTER['name'], 1, str(verify_adapter(adapter)))
        self.llm = LLM(
            model=model, dtype="bfloat16", max_model_len=4096,
            gpu_memory_utilization=.4, max_num_seqs=1, max_logprobs=MAX_CHOICES, enforce_eager=True,
            trust_remote_code=False, enable_prefix_caching=False,
            mm_processor_kwargs={"max_pixels": 262144},
            limit_mm_per_prompt={"image": 1, "video": 0},
            mm_encoder_attn_backend="TORCH_SDPA",
            **({"enable_lora": True, "max_loras": 1, "max_lora_rank": ADAPTER['rank']}
               if self.localization_adapter is not None else {}),
        )
        self.tokenizer = self.llm.get_tokenizer()

    def evaluate(self, data, image):
        if data.get("input_mode") == "navigation_plan":
            return self.navigation_plan(data)
        if data.get("input_mode") == "task_plan":
            return self.task_plan(data)
        if data.get("input_mode") == "coordinates":
            return self.localize_coordinates(data, image)
        started = time.monotonic()
        results = []
        for names, display in scoring_orders(data):
            # Do not start another pass after the original observation expires.
            if results and time.time() >= data["timestamp"] + 5:
                raise TimeoutError("ensemble observation expired")
            results.append(self.score_once(data, image, names, display))
        probabilities, choice, agreement = aggregate_scores(results)
        completion = {}
        generated_tokens = sum(r["generated_tokens"] for r in results)
        if data.get("check_completion"):
            if time.time() >= data["timestamp"] + 5:
                raise TimeoutError("completion observation expired")
            judgement = self.score_completion(data, image)
            scores = judgement["probabilities"]
            completion = {"task_completed": scores["completed"] > scores["in_progress"],
                          "completion_probabilities": scores}
            generated_tokens += judgement["generated_tokens"]
        return {"observation_id": data["observation_id"], "timestamp": data["timestamp"],
                "choice": choice, "probabilities": probabilities,
                "label_mass": sum(r["label_mass"] for r in results) / len(results),
                "latency_seconds": time.monotonic() - started,
                "generated_tokens": generated_tokens,
                "calibrated": False, "pass_count": len(results),
                "adapter_sha256": results[0].get("adapter_sha256"),
                "agreement": agreement, "passes": results, **completion}

    def task_plan(self, data):
        from vllm import SamplingParams

        started = time.monotonic()
        messages = [{"role": "user", "content": plan_prompt(data["state"]["mission"])}]
        output = self.llm.chat(messages, sampling_params=SamplingParams(temperature=0, max_tokens=512),
                               chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)[0].outputs[0]
        if output.finish_reason != "stop":
            raise ValueError("Task plan generation did not finish")
        steps = validate_plan(json.loads(output.text))
        return {"observation_id": data["observation_id"], "input_mode": data["input_mode"], "steps": steps,
                "latency_seconds": time.monotonic() - started}

    def navigation_plan(self, data):
        from vllm import SamplingParams

        started = time.monotonic()
        clauses = self.task_plan({**data, "input_mode":"task_plan"})["steps"]
        steps, generations = [], []
        for clause in clauses:
            prompt = navigation_prompt(data["state"]["mission"], clause["command"])
            output = self.llm.chat([{"role":"user","content":prompt}],
                                  sampling_params=SamplingParams(temperature=0,max_tokens=384),
                                  chat_template_kwargs={"enable_thinking":False},use_tqdm=False)[0].outputs[0]
            generations.append({"clause":clause,"raw_text":output.text,"finish_reason":output.finish_reason})
            try:
                if output.finish_reason != "stop":
                    raise ValueError("Navigation requirement generation did not finish")
                part = validate_navigation_plan(json.loads(output.text))
                if len(part) != 1 or part[0]["command"] != clause["command"]:
                    raise ValueError("Navigation compilation changed or duplicated the active clause")
                steps.extend(part)
            except (ValueError, TypeError) as exc:
                print(json.dumps({"event":"navigation_plan_rejected","generations":generations,"error":str(exc)}),flush=True)
                raise
        return {"observation_id":data["observation_id"],"input_mode":"navigation_plan",
                "steps":validate_navigation_plan(steps),"clauses":clauses,
                "latency_seconds":time.monotonic()-started}

    def score_completion(self, data, image):
        choices = [
            {"name": "in_progress", "description": "The condition is unmet or the evidence is uncertain."},
            {"name": "completed", "description": "The image or measured motion clearly verifies the condition."},
        ]
        state = {key: value for key, value in data["state"].items() if key != "question"}
        state["question"] = (
            "Judge only the current command and its completion condition using this frame and measured motion. "
            "A visible doorway does not establish that the drone crossed it. Seeing a distant object is enough "
            "for a find command when it is clearly identifiable, but does not establish that the drone "
            "approached it. Choose in_progress if the available evidence is ambiguous."
        )
        names = [choice["name"] for choice in choices]
        return self.score_once({"state": state, "choices": choices}, image, names, names)

    def localize_coordinates(self, data, image):
        from vllm import SamplingParams
        started = time.monotonic()
        messages = [{"role": "user", "content": [{"type": "image_pil", "image_pil": image},
                    {"type": "text", "text": json.dumps(data["state"], allow_nan=False, separators=(",", ":"))}]}]
        output = self.llm.chat(messages, sampling_params=SamplingParams(temperature=0, max_tokens=8),
                               chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)[0].outputs[0]
        result = {"observation_id": data["observation_id"], "timestamp": data["timestamp"],
                  "input_mode": "coordinates", "raw_text": output.text, "finish_reason": output.finish_reason,
                  "generated_tokens": len(output.token_ids), "coordinates": None, "choice": None,
                  "format_valid": False, "parse_error": None}
        try:
            if output.finish_reason != "stop":
                raise ValueError("coordinate generation did not finish")
            coordinates = parse_coordinates(output.text)
            result.update(coordinates=coordinates, choice="not_visible" if coordinates is None
                          else f"R{coordinates[0]}C{coordinates[1]}", format_valid=True)
        except ValueError as exc:
            result["parse_error"] = str(exc)
        result["latency_seconds"] = time.monotonic() - started
        return result

    def score_once(self, data, image, names, display):
        from vllm import SamplingParams
        started = time.monotonic()
        adapted = uses_localization_adapter(data)
        adapter = self.localization_adapter if adapted else None
        if adapted and adapter is None:
            raise ValueError("localization adapter is not loaded")
        labels = LABELS[:len(names)]
        ids = [self.tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(value) != 1 for value in ids) or len({value[0] for value in ids}) != len(ids):
            raise ValueError("labels must be distinct single tokens")
        ids = [value[0] for value in ids]
        prompt = choice_prompt(data, names, display, image is not None)
        content = [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content":
                     ([{"type": "image_pil", "image_pil": image}] if image is not None else []) + content}]
        template_messages = [{"role": "user", "content":
                              ([{"type": "image"}] if image is not None else []) + content}]
        rendered = self.tokenizer.apply_chat_template(
            template_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix = self.tokenizer.encode(rendered, add_special_tokens=False)
        for label, token in zip(labels, ids):
            if self.tokenizer.encode(rendered + label, add_special_tokens=False) != prefix + [token]:
                raise ValueError("label token boundary changed")
        output = self.llm.chat(messages, sampling_params=SamplingParams(
            temperature=0, max_tokens=1, logprobs=len(ids), logprob_token_ids=ids),
            lora_request=adapter,
            chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)[0].outputs[0]
        probabilities, mass = normalize_scores(names, ids, output.logprobs[0])
        return {"choice": max(probabilities, key=probabilities.get), "probabilities": probabilities,
                "label_mass": mass, "latency_seconds": time.monotonic() - started,
                "generated_tokens": len(output.token_ids),
                "adapter_sha256": ADAPTER['weights_sha256'] if adapted else None,
                "label_order": names, "display_order": display}
