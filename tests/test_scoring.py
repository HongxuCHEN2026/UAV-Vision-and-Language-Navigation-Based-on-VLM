import json
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from uav_nav.scoring import Scorer, aggregate_scores, scoring_orders, validate_request
from uav_nav.task_plan import EXAMPLE
from test_core import fixture


class ScoringTests(unittest.TestCase):
    def test_label_assignment_and_line_order_are_independent(self):
        data = fixture()
        data['scoring'] = {'label_order': ['blue', 'red'], 'display_order': ['red', 'blue']}
        self.assertEqual(scoring_orders(data), [(['blue', 'red'], ['red', 'blue'])])
        data['scoring']['passes'] = 4
        self.assertEqual(len(scoring_orders(data)), 2)
        for bad in ({'passes': True}, {'passes': 8}, {'passes': 1.0},
                    {'label_order': ['red', 'red']}, {'display_order': [[], 'red']},
                    {'unexpected': 1}, []):
            with self.assertRaises(ValueError):
                validate_request({**fixture(), 'scoring': bad}, now=101)

    def test_ensemble_aligns_actions_not_letter_positions(self):
        results = [{'probabilities': {'hold': .9, 'scan': .1}, 'choice': 'hold'},
                   {'probabilities': {'scan': .95, 'hold': .05}, 'choice': 'scan'},
                   {'probabilities': {'scan': .95, 'hold': .05}, 'choice': 'scan'}]
        scores, choice, agreement = aggregate_scores(results)
        self.assertEqual(choice, 'scan')
        self.assertAlmostEqual(scores['scan'], 2 / 3)
        self.assertAlmostEqual(agreement, 2 / 3)
        self.assertAlmostEqual(sum(scores.values()), 1)

    def test_expired_ensemble_does_not_start_more_gpu_work(self):
        scorer = Scorer.__new__(Scorer)
        scorer.score_once = Mock(return_value={'probabilities': {'red': .8, 'blue': .2},
            'choice': 'red', 'label_mass': .9, 'generated_tokens': 1})
        data = {**fixture(), 'scoring': {'passes': 2}}
        with patch('uav_nav.scoring.time.time', return_value=106):
            with self.assertRaises(TimeoutError):
                scorer.evaluate(data, None)
        self.assertEqual(scorer.score_once.call_count, 1)
        data['timestamp'] = time.time()
        result = scorer.evaluate(data, None)
        self.assertEqual(result['pass_count'], 2)
        self.assertEqual(result['generated_tokens'], 2)
        self.assertEqual(result['choice'], 'red')

    def test_task_plan_uses_example_and_rejects_invalid_output(self):
        request = {"observation_id": "plan", "timestamp": 100., "input_mode": "task_plan",
                   "state": {"mission": "Cross the doorway and find the red box."}}
        self.assertIsNone(validate_request(request, now=101))
        with self.assertRaises(ValueError):
            validate_request({**request, "image_base64": "unexpected"}, now=101)
        scorer = Scorer.__new__(Scorer)
        output = SimpleNamespace(text=json.dumps(EXAMPLE["steps"]), finish_reason="stop")
        scorer.llm = SimpleNamespace(chat=Mock(return_value=[SimpleNamespace(outputs=[output])]))
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=Mock())}):
            self.assertEqual(scorer.evaluate(request, None)["steps"], EXAMPLE["steps"])
            prompt = scorer.llm.chat.call_args.args[0][0]["content"]
            self.assertIn(EXAMPLE["mission"], prompt)
            self.assertIn(request["state"]["mission"], prompt)
            output.text = json.dumps(EXAMPLE["steps"][:1] * 2)
            with self.assertRaisesRegex(ValueError, "repeats"):
                scorer.evaluate(request, None)

    def test_completion_scores_are_separate_from_waypoint_scores(self):
        data = {**fixture(), "timestamp": time.time(), "check_completion": True}
        data["state"].update(instruction="Find the crate.", completion_condition="The crate is clearly visible.")
        image = validate_request(data)
        scorer = Scorer.__new__(Scorer)
        scorer.score_once = Mock(side_effect=[
            {"choice": "red", "probabilities": {"red": .8, "blue": .2}, "label_mass": .9, "generated_tokens": 1},
            {"probabilities": {"in_progress": .5, "completed": .5}, "generated_tokens": 1},
        ])
        result = scorer.evaluate(data, image)
        self.assertEqual(result["probabilities"], {"red": .8, "blue": .2})
        self.assertIs(result["task_completed"], False)
        prompt, frame, labels, _ = scorer.score_once.call_args.args
        self.assertIs(frame, image)
        self.assertEqual(labels, ["in_progress", "completed"])
        self.assertEqual(prompt["state"]["instruction"], "Find the crate.")
