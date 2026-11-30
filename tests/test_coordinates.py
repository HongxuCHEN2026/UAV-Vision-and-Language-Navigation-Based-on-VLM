import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from uav_nav.client import validate_coordinate_response
from uav_nav.perception import cell_axes, localization_case, parse_coordinates, target_facts
from uav_nav.scoring import Scorer, validate_request
from test_core import fixture


def coordinate_request():
    data = {**fixture(), **localization_case("coordinates"), "input_mode": "coordinates"}
    data.pop("choices")
    return data


class CoordinateTests(unittest.TestCase):
    def test_parser_requires_complete_json_and_valid_integer_coordinates(self):
        for text, expected in (("[1,1]", [1,1]), ("[6,8]", [6,8]), (" [4, 3]\n", [4,3]), ("null", None)):
            self.assertEqual(parse_coordinates(text), expected)
        for bad in (None, "", "[]", "[4]", "[4,3,1]", "[0,1]", "[7,1]", "[1,9]", "[true,3]",
                    "[4.0,3]", "[NaN,3]", "{}", '"null"', "```[4,3]```", "[4,3] explanation", "[4,3", " "*33):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_coordinates(bad)

    def test_coordinate_requests_require_image_and_forbid_choices(self):
        data = coordinate_request()
        self.assertEqual(validate_request(data, now=101).size, (32,32))
        for change in ({"choices": []}, {"scoring": {}}, {"timestamp": 90}, {"image_base64": ""}):
            with self.assertRaises(ValueError):
                validate_request({**data, **change}, now=101)
        data.pop("image_base64")
        with self.assertRaises(ValueError):
            validate_request(data, now=101)

    def test_generation_uses_bounded_tokens_and_retains_invalid_output_as_unknown(self):
        scorer = Scorer.__new__(Scorer)
        scorer.llm = Mock()
        for raw, finish, valid, choice in (("[4,3]", "stop", True, "R4C3"), ("null", "stop", True, "not_visible"),
                                           ("[4,3]", "length", False, None), ("[true,3]", "stop", False, None)):
            scorer.llm.chat.return_value = [SimpleNamespace(outputs=[SimpleNamespace(
                text=raw, finish_reason=finish, token_ids=[1,2,3,4,5])])]
            with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=lambda **kw: kw)}):
                response = scorer.evaluate(coordinate_request(), Image.new("RGB", (32,32)))
            self.assertEqual(response["raw_text"], raw)
            self.assertEqual(response["format_valid"], valid)
            self.assertEqual(response["choice"], choice)
            self.assertNotIn("probabilities", response)
            validate_coordinate_response(response, "frame-1")
            params = scorer.llm.chat.call_args.kwargs["sampling_params"]
            self.assertEqual(params, {"temperature": 0, "max_tokens": 8})
            self.assertFalse(scorer.llm.chat.call_args.kwargs["chat_template_kwargs"]["enable_thinking"])
            prompt = scorer.llm.chat.call_args.args[0][0]["content"][1]["text"]
            self.assertNotIn("Allowed choices", prompt)
            if not valid:
                facts = target_facts(*cell_axes(choice), [[1.4]*8 for _ in range(6)], "obs")
                self.assertEqual(facts["range_category"], "unknown")
                self.assertFalse(facts["inspection_range_supported"])

    def test_client_rejects_forged_parse_and_truncation_metadata(self):
        with self.assertRaises(ValueError):
            validate_coordinate_response([], "obs")
        result = {"observation_id": "obs", "input_mode": "coordinates", "raw_text": "[4,3]",
                  "coordinates": [4,3], "choice": "R4C3", "format_valid": True,
                  "parse_error": None, "finish_reason": "stop", "generated_tokens": 5, "latency_seconds": .3}
        for bad in ({"choice": "R1C1"}, {"coordinates": [True,3]}, {"coordinates": [4.0,3]},
                    {"finish_reason": "length"}, {"probabilities": {}}, {"generated_tokens": 9},
                    {"observation_id": "wrong"}, {"format_valid": False}, {"latency_seconds": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_coordinate_response({**result, **bad}, "obs")


if __name__ == "__main__":
    unittest.main()
