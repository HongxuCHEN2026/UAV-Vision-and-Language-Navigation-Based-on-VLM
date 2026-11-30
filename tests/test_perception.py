from copy import deepcopy
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from uav_nav.perception import cell_axes, decision_state, guarded_choice, localization_case, target_facts
from uav_nav.scoring import Scorer, validate_request
from test_core import fixture


class PerceptionTests(unittest.TestCase):
    def test_combined_localization_covers_whole_grid_and_rejects_bad_cells(self):
        choices = localization_case("cell")["choices"]
        self.assertEqual(len(choices), 49)
        self.assertEqual(len({c["name"] for c in choices}), 49)
        for row in range(1, 7):
            for col in range(1, 9):
                self.assertIn({"name": f"R{row}C{col}"}, choices)
                self.assertEqual(cell_axes(f"R{row}C{col}"), [f"row_{row}", f"column_{col}"])
        self.assertEqual(cell_axes("not_visible"), ["not_visible", "not_visible"])
        self.assertEqual(cell_axes(None), [None, None])
        for bad in ("R0C1", "R7C2", "R4C9", "R04C3", "r4c3", "R4C3\n", 1, []):
            with self.assertRaises(ValueError):
                cell_axes(bad)

    def test_all_49_scores_use_distinct_letters_and_complete_distribution(self):
        from uav_nav.scoring import LABELS
        data = {**fixture(), **localization_case("cell")}
        validate_request(data, now=101)
        with self.assertRaises(ValueError):
            validate_request({**data, "choices": data["choices"] + [{"name": "extra"}]}, now=101)
        scorer = Scorer.__new__(Scorer)
        scorer.tokenizer = Mock()
        scorer.tokenizer.encode.side_effect = lambda text, **kw: [ord(c) for c in text]
        scorer.tokenizer.apply_chat_template.return_value = "prompt:"
        scorer.llm = Mock()
        scorer.llm.chat.return_value = [SimpleNamespace(outputs=[SimpleNamespace(
            logprobs=[{ord(label): -.1 if label == "w" else -10 for label in LABELS}], token_ids=[ord("w")])])]
        names = [c["name"] for c in data["choices"]]
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=lambda **kw: kw)}):
            result = scorer.score_once(data, Image.new("RGB", (32,32)), names, names)
        self.assertEqual(result["choice"], "not_visible")
        self.assertEqual(set(result["probabilities"]), set(names))
        params = scorer.llm.chat.call_args.kwargs["sampling_params"]
        self.assertEqual(params["logprob_token_ids"], [ord(c) for c in LABELS])
        self.assertEqual(params["logprobs"], 49)
        self.assertEqual(params["max_tokens"], 1)
        self.assertEqual(LABELS[:26], "ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    def test_code_uses_predicted_cell_not_other_near_depth(self):
        grid = [[1.4] * 8 for _ in range(6)]
        grid[3][2] = 5.3
        original = deepcopy(grid)
        facts = target_facts("row_4", "column_3", grid, "obs")
        self.assertEqual(facts["target_cell_one_based"], [4, 3])
        self.assertEqual(facts["cell_depth_m"], 5.3)
        self.assertEqual(facts["range_category"], "beyond_2_5m")
        self.assertFalse(facts["inspection_range_supported"])
        self.assertEqual(grid, original)
        for value, supported in ((2.5, True), (2.6, False), (None, False)):
            grid[3][2] = value
            f = target_facts("row_4", "column_3", grid, "obs")
            self.assertEqual(f["inspection_range_supported"], supported)
        self.assertEqual(f["range_category"], "unknown")

    def test_absence_disagreement_and_failed_localization_do_not_report(self):
        grid = [[1.4] * 8 for _ in range(6)]
        for row, col, category in (("not_visible", "not_visible", "not_visible"),
                                   ("row_4", "not_visible", "unknown"),
                                   ("not_visible", "column_3", "unknown"),
                                   (None, "column_3", "unknown")):
            facts = target_facts(row, col, grid, "obs")
            self.assertEqual(facts["range_category"], category)
            self.assertIsNone(facts["cell_depth_m"])
            self.assertEqual(guarded_choice("report_target", facts, 1), ("hold", "report_not_supported"))

    def test_malformed_depth_or_model_outputs_are_rejected(self):
        for value in (True, "5.3", float("inf"), float("nan"), 0, -.1):
            with self.assertRaises(ValueError):
                target_facts("row_4", "column_3", [[value]*8 for _ in range(6)], "obs")
        for row, col in (("row_0", "column_3"), ("row_4", "column_9"), ("row_04", "column_3")):
            with self.assertRaises(ValueError):
                target_facts(row, col, [[1.4]*8 for _ in range(6)], "obs")
        with self.assertRaises(ValueError):
            target_facts("row_4", "column_3", [[1.4]*8], "obs")

    def test_action_state_excludes_visual_and_evaluator_fields(self):
        state = {"mission": "Find red", "pose_ned": [0,0,-1.5], "scan_steps_at_position": 6,
                 "image_aligned_depth_m": "SECRET_DEPTH", "detector": "SECRET_DETECTOR",
                 "labels": "SECRET_LABEL", "instruction": "SECRET_OLD_PROMPT"}
        facts = target_facts("row_4", "column_3", [[5.3]*8 for _ in range(6)], "SECRET_FAR_LABEL")
        result = decision_state(state, facts)
        self.assertNotIn("SECRET", json.dumps(result))
        self.assertNotIn("observation_id", result["target_facts"])
        result["pose_ned"][0] = 9
        self.assertEqual(state["pose_ned"][0], 0)
        for axis in ("row", "column"):
            self.assertEqual(list(localization_case(axis)["state"]), ["question"])

    def test_pipeline_age_is_not_reset_for_action(self):
        facts = target_facts("row_4", "column_3", [[1.4]*8 for _ in range(6)], "obs")
        self.assertEqual(guarded_choice("report_target", facts, 4.99), ("report_target", None))
        for age in (5.01, -1, math.inf, math.nan):
            self.assertEqual(guarded_choice("viewpoint_1", facts, age), ("hold", "pipeline_observation_expired"))

    def test_state_only_is_explicit_and_never_accepts_image(self):
        data = fixture()
        del data["image_base64"]
        with self.assertRaises(ValueError):
            validate_request(data, now=101)
        data["input_mode"] = "state_only"
        self.assertIsNone(validate_request(data, now=101))
        for bad in ({**fixture(), "input_mode": "state_only"}, {**data, "input_mode": "other"},
                    {**data, "timestamp": 90}, {**data, "state": {"depth": math.nan}}):
            with self.assertRaises(ValueError):
                validate_request(bad, now=101)

    def test_scorer_sends_text_only_without_changing_vision_format(self):
        scorer = Scorer.__new__(Scorer)
        scorer.tokenizer = Mock()
        scorer.tokenizer.encode.side_effect = lambda text, **kw: [ord(c) for c in text]
        scorer.tokenizer.apply_chat_template.return_value = "prompt:"
        scorer.llm = Mock()
        scorer.llm.chat.return_value = [SimpleNamespace(outputs=[SimpleNamespace(
            logprobs=[{65: -.1, 66: -2}], token_ids=[65])])]
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=lambda **kw: kw)}):
            for image in (None, Image.new("RGB", (32,32))):
                result = scorer.score_once(fixture(), image, ["red", "blue"], ["red", "blue"])
                content = scorer.llm.chat.call_args.args[0][0]["content"]
                template = scorer.tokenizer.apply_chat_template.call_args.args[0][0]["content"]
                self.assertEqual([c["type"] for c in content], ["text"] if image is None else ["image_pil", "text"])
                self.assertEqual([c["type"] for c in template], ["text"] if image is None else ["image", "text"])
                self.assertEqual(result["choice"], "red")
                self.assertEqual(set(result["probabilities"]), {"red", "blue"})
                self.assertFalse(scorer.llm.chat.call_args.kwargs["chat_template_kwargs"]["enable_thinking"])


if __name__ == "__main__":
    unittest.main()
