"""One GPU worker, no pending inference queue, bounded client response time."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import io
from pathlib import Path
import threading
import time

from uav_nav.scoring import MAX_CHOICES, Scorer, validate_request
from uav_nav.perception import localization_case
from uav_nav.adapter import ADAPTER
from uav_nav.image_layout import coordinate_figure, format_case
from uav_nav.task_plan import PLAN_TIMEOUT_S
from uav_nav.navigation_plan import NAVIGATION_PLAN_TIMEOUT_S


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/models/qwen")
    parser.add_argument("--port", type=int, default=18044)
    parser.add_argument("--localization-adapter")
    args = parser.parse_args()
    scorer = Scorer(args.model, adapter=args.localization_adapter)
    # Compile inference-only kernels before advertising readiness or enforcing flight deadlines.
    from PIL import Image
    warmup_image = Image.new("RGB", (160, 120), "red")
    for count in (2, 8):
        scorer.evaluate({"observation_id": "warmup", "timestamp": time.time(),
                         "state": {"question": "Choose the red color."},
                         "choices": [{"name": color} for color in
                                     ("red", "blue", "green", "gray", "white", "black", "yellow", "purple")[:count]]},
                        warmup_image)
    scorer.evaluate({"observation_id": "cell-warmup", "timestamp": time.time(),
                     **localization_case("cell")}, warmup_image)
    scorer.evaluate({"observation_id": "coordinates-warmup", "timestamp": time.time(),
                     "input_mode": "coordinates", **localization_case("coordinates")}, warmup_image)
    scorer.evaluate({"observation_id": "state-warmup", "timestamp": time.time(),
                     "input_mode": "state_only", "state": {"target_distance": 5.3},
                     "choices": [{"name": "near"}, {"name": "far"}]}, None)
    if args.localization_adapter:
        raw = io.BytesIO(); warmup_image.save(raw, format='PNG')
        guided = Image.open(io.BytesIO(coordinate_figure(raw.getvalue(), True))).convert('RGB')
        for axis in ('row', 'column'):
            scorer.evaluate({'observation_id':'adapter-warmup-'+axis, 'timestamp':time.time(),
                             'localization_model':'lora', **format_case(localization_case(axis),False)}, guided)
    pool = ThreadPoolExecutor(max_workers=1)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            raw = json.dumps(data, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.send_json(200 if self.path == "/health" else 404,
                           {"ready": True, "busy": lock.locked(), "model": args.model,
                            "localization_adapter_sha256": ADAPTER['weights_sha256'] if args.localization_adapter else None,
                            "input_modes": ["vision", "state_only", "coordinates", "task_plan", "navigation_plan"],
                            "task_completion": True, "max_choices": MAX_CHOICES})

        def do_POST(self):
            if self.path != "/evaluate":
                return self.send_json(404, {"error": "unknown endpoint"})
            self.connection.settimeout(5)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ValueError("invalid body size")
                data = json.loads(self.rfile.read(length))
                image = validate_request(data)
            except (ValueError, TypeError, OSError) as exc:
                return self.send_json(400, {"error": str(exc)})
            if not lock.acquire(blocking=False):
                return self.send_json(503, {"error": "inference busy"})
            future = pool.submit(scorer.evaluate, data, image)
            future.add_done_callback(lambda _: lock.release())
            try:
                budget = {"task_plan":PLAN_TIMEOUT_S,"navigation_plan":NAVIGATION_PLAN_TIMEOUT_S}.get(data.get("input_mode"),5.)
                remaining = min(budget, data["timestamp"] + budget - time.time())
                if remaining <= 0:
                    raise TimeoutError()
                result = future.result(timeout=remaining)
                self.send_json(200, result)
            except TimeoutError:
                # The engine is still busy until its work ends; never queue another request.
                self.send_json(504, {"error": "inference deadline exceeded"})
            except Exception as exc:
                self.send_json(500, {"error": type(exc).__name__ + ": " + str(exc)})

    print("UAV_VLM_READY", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
