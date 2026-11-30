"""Exercise stall recovery through the real executor, with synthetic sensor gaps."""
from contextlib import chdir
from dataclasses import asdict
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from uav_nav.doorway import Doorway
from uav_nav.geometry_nav import GeometryMap, cell
from uav_nav.navigation_loop import execute


class CrossingRecoveryTests(unittest.TestCase):
    def flight(self, gate_x, persistent_gap=False):
        gate = Doorway((gate_x, 0.), 0., 1.8)
        task = dict(command='Cross the archway', target='the archway', heading_deg=0,
                    travel='forward', side=None, until=['crossed'], distance_m=None)

        class Flight:
            position = (0., 0., -1.5)
            down, attitude, forward_buffer = -1.5, 0., .4
            navigation_requirements = [task]

            def __init__(self):
                self.events, self.pause = [], 0

            def event(self, name, **data):
                self.events.append(dict(event=name, **data))

            def plan_while_holding(self, work, args, *rest):
                return work(*args), None

            def scan_panorama(self, key):
                if self.position[0] >= 1.29:
                    self.pause += 1
                self.attitude = .2  # A heading correction remains an eligible action.
                return None, None, None, [dict(position=self.position, yaw=self.attitude,
                                               depth=np.full((20, 20), 4.))], b'image'

            def observe(self):
                return 0., None, np.full((20, 20), 4.)

            def settle(self, target, **kwargs):
                self.position, self.attitude = target[:3], target[3]
                return 'reached'

            def abort(self, reason):
                return reason

            def land(self):
                return 'landed'

        flight = Flight()

        def mapping():
            result = GeometryMap()
            result.free = {(n, e) for n in range(-20, 51) for e in range(-25, 26)}

            def observe(*args):
                if flight.pause and (flight.pause <= 2 or persistent_gap):
                    start = cell(flight.position)
                    result.free.discard((start[0], start[1] + 5))
            result.observe = observe
            return result

        def ground(*args, **kwargs):
            if args[8]:  # A rejected passage cannot silently be rebound in this test.
                return None, None
            kwargs['checks'].append(dict(candidate=asdict(gate), validation={'status': 'ready'}))
            return gate, dict(target=task['target'], **asdict(gate), grounding={'choice': 'match'},
                              validation={'goal': (gate_x + .7, 0.)})

        def policy(endpoint, payload):
            names = [c['name'] for c in payload['choices']]
            if flight.pause in (1, 2) or persistent_gap and flight.pause:
                return {'choice': 'observe' if 'observe' in names else 'rotate'}
            if flight.pause == 3:
                return {'choice': 'rotate'}
            return {'choice': next((n for n in names if n.startswith('move_')), 'observe' if 'observe' in names else 'rotate')}

        with TemporaryDirectory() as tmp, chdir(tmp), \
             patch.dict(os.environ, HOUSE_INSTRUCTION='Cross the archway',
                        HOUSE_QWEN_ENDPOINT='local', HOUSE_NAV_ABLATION='full'), \
             patch('uav_nav.navigation_loop.GeometryMap', side_effect=mapping), \
             patch('uav_nav.navigation_loop.ground_passage', side_effect=ground), \
             patch('uav_nav.navigation_loop.evaluate', side_effect=policy):
            outcome = execute(flight, lambda *args, **kwargs: 4.)
        return flight, outcome

    def test_temporary_gaps_and_rotation_preserve_crossing_before_and_after_plane(self):
        for gate_x in (1.1, 1.5):
            with self.subTest(gate_x=gate_x):
                flight, outcome = self.flight(gate_x)
                self.assertEqual(outcome, 'landed')
                recovery = [e for e in flight.events if e['event'] == 'navigation_recovery']
                self.assertEqual(len(recovery), 1)
                self.assertTrue(recovery[0]['passage_retained'])
                self.assertEqual(sum(e['event'] == 'navigation_passage_grounded' for e in flight.events), 1)
                self.assertEqual(sum(e['event'] == 'navigation_crossed' for e in flight.events), 1)
                self.assertGreaterEqual(flight.position[0], gate_x + .55)

    def test_retaining_passage_does_not_override_unknown_clearance_or_abort_budget(self):
        flight, outcome = self.flight(1.1, persistent_gap=True)
        self.assertEqual(outcome, 'navigation_no_progress')
        progress = [e for e in flight.events if e['event'] == 'navigation_progress']
        self.assertEqual(progress[-1]['stalls'], 7)
        recovery = next(e for e in flight.events if e['event'] == 'navigation_recovery')
        self.assertTrue(recovery['passage_retained'])
        self.assertAlmostEqual(flight.position[0], 1.3)
        self.assertFalse(any(e['event'] == 'navigation_crossed' for e in flight.events))
