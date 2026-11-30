"""Exercise HTTP deadlines and admission control with a blocked fake GPU worker."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import json
import sys
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from uav_nav import server
from test_core import fixture


class ServerTests(unittest.TestCase):
    def test_timed_out_worker_stays_busy_until_it_finishes(self):
        entered = threading.Event()
        release = threading.Event()
        listening = threading.Event()
        instances = []

        class FakeScorer:
            def __init__(self, model, adapter=None):
                pass

            def evaluate(self, data, image):
                if data["observation_id"] == "blocked":
                    entered.set()
                    release.wait(10)
                return {"observation_id": data["observation_id"]}

        def create_server(address, handler):
            # The production bind address must never expose this test on the LAN.
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            instances.append(httpd)
            listening.set()
            return httpd

        def post(name, coordinates=False):
            payload = {**fixture(), "timestamp": time.time(), "observation_id": name}
            if coordinates:
                payload.pop("choices")
                payload["input_mode"] = "coordinates"
            request = urllib.request.Request(endpoint + "/evaluate", data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=7) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as exc:
                return exc.code, json.load(exc)

        with patch.object(server, "Scorer", FakeScorer), \
             patch.object(server, "ThreadingHTTPServer", create_server), \
             patch.object(sys, "argv", ["test-server", "--port", "0"]):
            runner = threading.Thread(target=server.main, daemon=True)
            runner.start()
            try:
                self.assertTrue(listening.wait(3))
                endpoint = f"http://127.0.0.1:{instances[0].server_port}"
                with ThreadPoolExecutor(max_workers=1) as clients:
                    start = time.monotonic()
                    blocked = clients.submit(post, "blocked")
                    if not entered.wait(2):
                        if blocked.done():
                            blocked.result()
                        self.fail("HTTP request did not reach the worker")
                    self.assertEqual(post("concurrent")[0], 503)
                    self.assertEqual(post("concurrent-coordinates", coordinates=True)[0], 503)
                    self.assertEqual(blocked.result(timeout=7)[0], 504)
                    self.assertLess(time.monotonic() - start, 6.5)
                    # A client timeout must not admit a second GPU request.
                    self.assertEqual(post("still-busy")[0], 503)
                    release.set()
                    until = time.monotonic() + 2
                    while True:
                        with urllib.request.urlopen(endpoint + "/health", timeout=2) as response:
                            busy = json.load(response)["busy"]
                        if not busy or time.monotonic() >= until:
                            break
                        time.sleep(.02)
                    self.assertFalse(busy)
                    status, result = post("recovered")
                    self.assertEqual(status, 200)
                    self.assertEqual(result["observation_id"], "recovered")
            finally:
                release.set()
                if instances:
                    instances[0].shutdown()
                    instances[0].server_close()
                runner.join(timeout=3)
                self.assertFalse(runner.is_alive())


if __name__ == "__main__":
    unittest.main()
