import base64
import io
import unittest
from unittest.mock import patch
from PIL import Image
from uav_nav.scoring import normalize_scores, validate_request
from uav_nav.client import evaluate


def fixture():
    image = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(image, format="PNG")
    return {
        "observation_id": "frame-1",
        "timestamp": 100.0,
        "image_base64": base64.b64encode(image.getvalue()).decode(),
        "state": {},
        "choices": [{"name": "red"}, {"name": "blue"}],
    }


class CoreTests(unittest.TestCase):

    def test_complete_distribution_and_stability(self):
        p, mass = normalize_scores(["a", "b"], [1, 2], {1: -1000, 2: -1001})
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertGreater(p["a"], p["b"])
        self.assertEqual(mass, 0)
        for bad in ({1: -0.1}, {1: -0.1, 2: float("nan")}):
            with self.assertRaises(ValueError):
                normalize_scores(["a", "b"], [1, 2], bad)

    def test_images_timestamps_choices(self):
        self.assertEqual(validate_request(fixture(), now=101).size, (32, 32))
        for changes in (
            {"timestamp": 90},
            {"timestamp": float("nan")},
            {"image_base64": "bad"},
            {"choices": [{"name": "a"}] * 2},
            {"state": {"depth": float("inf")}},
            {"timestamp": True},
        ):
            with self.assertRaises(ValueError):
                validate_request({**fixture(), **changes}, now=101)

    def test_http_response_must_match_observation_and_choices(self):
        import json

        payload = fixture()
        bad = {
            "observation_id": "wrong",
            "choice": "red",
            "probabilities": {"red": 0.5, "blue": 0.5},
        }

        class Response(io.BytesIO):
            pass

        with patch(
            "urllib.request.urlopen", return_value=Response(json.dumps(bad).encode())
        ):
            with self.assertRaises(ValueError):
                evaluate("http://local", payload)


if __name__ == "__main__":
    unittest.main()
