import math
import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from uav_nav.geometry_nav import GeometryMap, cell
from uav_nav.grounding import ObjectMemory
from uav_nav.doorway import Doorway
from uav_nav.mission_nav import (Progress, RECOVERY_LIMIT, bypass_allowed, bypass_candidate, bypass_verified,
                                 classify_tasks, crossing_goal, execute, exploration, forward_viewpoints, landmark_phrase, mission_limits, object_bounds, surface_distance, toward)


class MissionTests(unittest.TestCase):
    def test_occluded_target_guides_progress_but_completion_requires_fresh_identity(self):
        mapping=GeometryMap()
        mapping.observe=lambda *args:None
        memory=ObjectMemory()
        memory.remember("Find the box",[5.,0.,-1.5],"first.png",{},1,0.)
        class Flight:
            position,attitude,down,forward_buffer,sim=(0.,0.,-1.5),0.,-1.5,.4,0.
            mission_tasks=[{"kind":"find","command":"Find the box","landmark":"box"},
                           {"kind":"approach","command":"Approach the box","landmark":"box"}]
            def __init__(self): self.events=[]
            def event(self,event,**details): self.events.append({"event":event,**details})
            def plan_while_holding(self,work,args,*rest): return work(*args),None
            def scan_panorama(self,key):
                self.sim+=1
                n=cell(self.position)[0]
                mapping.free={(i,j) for i in range(n-30,n+31) for j in range(-30,31)}
                mapping.occupied={(i,j) for i in range(49,52) for j in range(-2,3)}
                mapping.free-=mapping.occupied
                return None,None,None,[{"position":self.position,"yaw":self.attitude,"depth":np.full((20,20),np.inf)}],b"image"
            def settle(self,target,**kwargs):
                self.position,self.attitude=target[:3],target[3]
                return "reached"
            def observe(self): return self.sim,None,np.full((20,20),4.)
            def land(self): return "landed"
            def abort(self,reason): raise AssertionError(reason)
        flight=Flight()
        def perception(*args,**kwargs):
            if flight.sim==1 or flight.position[0]>=4.2:
                return {"status":"observed","object_id":"object_001","view":1,
                        "evidence":{"range_m":.4,"point_px":[10,10]}}
            return {"status":"not_visible"}
        def select(*args):
            candidates=args[6]
            return (candidates[0],{"choice":candidates[0]["name"]}) if candidates else (None,None)
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ",HOUSE_QWEN_ENDPOINT="local",HOUSE_INSTRUCTION="Find then approach the box"), \
                patch("uav_nav.mission_nav.GeometryMap",return_value=mapping), \
                patch("uav_nav.mission_nav.ObjectMemory",return_value=memory), \
                patch("uav_nav.mission_nav.observe_object",side_effect=perception), \
                patch("uav_nav.mission_nav.select_destination",side_effect=select):
            self.assertEqual(execute(flight,lambda depth,**kwargs:4.),"landed")
        progress=[e for e in flight.events if e["event"]=="mission_approach_progress"]
        self.assertTrue(progress)
        self.assertFalse(progress[0]["fresh_identity"])
        self.assertFalse([e for e in flight.events if e["event"]=="mission_recovery"])
        verified=[e for e in flight.events if e["event"]=="mission_step_verified"]
        self.assertEqual(len(verified),2)
        self.assertGreaterEqual(verified[-1]["evidence"]["position_ned_m"][0],4.2)

    def test_conditional_search_crosses_variable_openings_and_only_finishes_on_target(self):
        class Flight:
            position,attitude,down,forward_buffer,sim=(0.,0.,-1.5),0.,-1.5,.4,0.
            mission_tasks=[{"kind":"search_forward","command":"Continue forward through openings until finding the box.","landmark":"the box"}]
            def __init__(self): self.events=[]
            def event(self,event,**details): self.events.append({"event":event,**details})
            def plan_while_holding(self,work,args,*rest): return work(*args),None
            def scan_panorama(self,key):
                self.sim+=1
                return None,None,None,[{"position":self.position,"yaw":self.attitude,"depth":np.full((20,20),np.inf)}],b"image"
            def settle(self,target,**kwargs):
                self.position,self.attitude=target[:3],target[3]
                return "reached"
            def observe(self): return self.sim,None,np.full((20,20),4.)
            def land(self): return "landed"
            def abort(self,reason): raise AssertionError(reason)
        flight=Flight()
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-20,110) for e in range(-20,21)}
        mapping.observe=lambda *args:None
        def detector(points,origin,heading,lateral):
            return next((Doorway((x,0.),0.,2.) for x in (2.8,5.8) if .3<x-origin[0]<2.2),None)
        def perception(*args,**kwargs):
            return ({"status":"observed","object_id":"object_001"} if flight.position[0]>=6.6 else {"status":"not_visible"})
        def choose(*args,**kwargs):
            return {"choice":"cross" if args[2].endswith("-search-opening") else "viewpoint_1"}
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ",HOUSE_QWEN_ENDPOINT="local",HOUSE_INSTRUCTION="Search forward until finding the box"), \
                patch("uav_nav.mission_nav.GeometryMap",return_value=mapping), \
                patch("uav_nav.mission_nav.find_opening",side_effect=detector), \
                patch("uav_nav.mission_nav.observe_object",side_effect=perception), \
                patch("uav_nav.mission_nav.choose",side_effect=choose):
            self.assertEqual(execute(flight,lambda depth,**kwargs:4.),"landed")
        self.assertEqual(len([e for e in flight.events if e["event"]=="mission_search_crossed"]),2)
        self.assertFalse([e for e in flight.events if e["event"]=="mission_recovery"])
        verified=[e for e in flight.events if e["event"]=="mission_step_verified"]
        self.assertEqual(len(verified),1)
        self.assertEqual(len(verified[0]["evidence"]["crossed_openings"]),2)
        self.assertGreaterEqual(verified[0]["evidence"]["position_ned_m"][0],6.6)

    def test_forward_search_respects_heading_and_does_not_offer_unknown_space(self):
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-40,41) for e in range(-40,41)}
        allowed=mapping.safe_cells()
        choices=forward_viewpoints(mapping,(0,0),[],allowed,math.pi)
        self.assertTrue(choices)
        for choice in choices:
            self.assertLess(choice["goal_ned_m"][0],-.49)
            self.assertIn(cell(choice["goal_ned_m"]),allowed)
        self.assertFalse(forward_viewpoints(mapping,(0,0),[],set(),0.))
        self.assertEqual(mission_limits([{"kind":"cross"}]),(1500,1800,44))
        self.assertEqual(mission_limits([{"kind":"search_forward"}]),(3600,4500,100))

    def test_order_and_completion_require_measured_evidence(self):
        state = Progress([{"kind":"cross"}, {"kind":"approach"}])
        state.enter((0,0,-1.5), 0)
        with self.assertRaises(ValueError): state.complete({"crossed":True})
        self.assertEqual(state.index, 0)
        state.complete({"crossed":True, "clear_of_plane":True})
        self.assertFalse(state.done)
        state.enter((2,0,-1.5), 0)
        with self.assertRaises(ValueError):
            state.complete({"fresh_identity":True,"range_below_half_metre":True})
        state.complete({"fresh_identity":True,"range_below_half_metre":True,"approach_motion":True})
        self.assertTrue(state.done)

    def test_recovery_does_not_skip_or_complete_a_step_and_is_bounded(self):
        state = Progress([{"kind":"find"}, {"kind":"approach"}])
        state.enter((0,0,-1.5), 0)
        for _ in range(RECOVERY_LIMIT): self.assertTrue(state.recover("occluded", (0,0,-1.5)))
        self.assertFalse(state.recover("occluded", (0,0,-1.5)))
        self.assertEqual(state.index, 0)
        self.assertEqual(state.tasks[1]["status"], "pending")

    def test_bypass_needs_correct_side_and_the_far_boundary(self):
        b = {"forward_min":2., "forward_max":2.5, "right_min":-.5, "right_max":.5, "heading":0.}
        route = [(0,0), (1,1.2), (3.1,1.2)]
        self.assertTrue(bypass_verified(route,b,"right"))
        self.assertFalse(bypass_verified(route,b,"left"))
        self.assertFalse(bypass_verified([(0,0),(3.1,0)],b,"right"))
        self.assertFalse(bypass_verified(route[:-1]+[(2.6,1.2)],b,"right"))
        self.assertFalse(bypass_allowed((2.2,-1.2),b,"right"))

    def test_bounds_and_constrained_planner_use_observations(self):
        mapping = GeometryMap()
        mapping.free = {(n,e) for n in range(-10,61) for e in range(-30,31)}
        mapping.occupied = {(n,e) for n in range(20,26) for e in range(-5,6)}
        mapping.free -= mapping.occupied
        record = {"observations":[{"position_ned_m":[2.,0.,-1.5]}]}
        bounds = object_bounds(mapping,record,0.)
        self.assertGreater(bounds["forward_max"], 2.5)
        self.assertTrue(bypass_candidate(mapping,(2.,0.,-1.5),(0.,0.,-1.5),0.))
        self.assertFalse(bypass_candidate(mapping,(2.,0.,-1.5),(3.,0.,-1.5),0.))
        self.assertFalse(bypass_candidate(mapping,(5.,0.,-1.5),(0.,0.,-1.5),0.))
        allowed = {p for p in mapping.free if bypass_allowed((p[0]*.1,p[1]*.1),bounds,"right")}
        plan = toward(mapping,(0,0), (3.5,1.4),allowed)
        self.assertEqual(plan["status"],"ready")
        self.assertTrue(bypass_verified(plan["path"],bounds,"right"))
        self.assertTrue(all(cell(p) in allowed for p in plan["path"]))
        self.assertEqual(mapping.plan((0,0),(3.5,1.4),set())["status"],"start_unverified")
        self.assertTrue(exploration(mapping,(0,0),[],allowed))
        self.assertFalse(exploration(mapping,(0,0),[],set()))

    def test_unknown_instruction_primitive_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_tasks(lambda *args:{"choice":"unsupported"},"local","Ascend 2m",[{"command":"Ascend 2m"}])

    def test_right_turn_survives_classification_and_sets_relative_heading(self):
        command = "Turn right and fly through the wall opening into the next room."
        tasks = classify_tasks(lambda *args:{"choice":"cross_right"},"local",command,[{"command":command}])
        self.assertEqual(tasks[0]["kind"], "cross")
        self.assertEqual(tasks[0]["direction"], "right")
        active = Progress(tasks).enter((0,0,-1.5), 1.6)
        self.assertAlmostEqual(active["crossing_heading"], 1.6+math.pi/2)
        with self.assertRaisesRegex(ValueError, "lost its explicit turn"):
            classify_tasks(lambda *args:{"choice":"cross"},"local",command,[{"command":command}])

    def test_turn_back_classification_needs_no_landmark_and_preserves_action(self):
        for command in ("Turn back.", "Turn around to face the opposite direction.",
                        "Turn 180 degrees in place to face the opposite direction."):
            with self.subTest(command=command):
                calls = []
                def request(*args):
                    calls.append(args)
                    return {"choice":"turn_back"}
                tasks = classify_tasks(request,"local",command,[{"command":command}])
                self.assertEqual(len(calls),1)
                self.assertNotIn("landmark",tasks[0])
                state = Progress(tasks)
                active = state.enter((0,0,-1.5),3.)
                self.assertAlmostEqual(active["target_heading"],3.-math.pi)
                with self.assertRaises(ValueError): state.complete({"opposite_heading":True})
                state.complete({"opposite_heading":True,"position_held":True})
                self.assertTrue(state.done)
                if "180" not in command:
                    with self.assertRaisesRegex(ValueError,"lost its explicit turn back"):
                        classify_tasks(lambda *args:{"choice":"cross"},"local",command,[{"command":command}])

    def test_stop_must_not_be_misclassified_as_another_turn_back(self):
        command = "Stop all movement and hover at the current position."
        with self.assertRaisesRegex(ValueError,"no explicit heading reversal"):
            classify_tasks(lambda *args:{"choice":"turn_back"},"local",command,[{"command":command}])

    def test_turn_back_must_not_drop_an_extra_translation(self):
        command = "Reverse direction and fly back along the current path."
        with self.assertRaisesRegex(ValueError,"combines heading reversal with translation"):
            classify_tasks(lambda *args:{"choice":"turn_back"},"local",command,[{"command":command}])

    def test_turn_back_verifies_pose_and_rejects_timeout_or_drift(self):
        for failure in (None,"yaw","horizontal","altitude","timeout"):
            with self.subTest(failure=failure):
                class Flight:
                    position, attitude, down, sim = (1.,2.,-1.5), 3., -1.5, 0.
                    mission_tasks = [{"kind":"turn_back","command":"Turn back."}]
                    def __init__(self): self.events, self.targets = [], []
                    def event(self, kind, **details): self.events.append({"event":kind,**details})
                    def settle(self, target):
                        self.targets.append(target)
                        self.position = (target[0]+(.2 if failure=="horizontal" else 0),
                                         target[1],target[2]+(.2 if failure=="altitude" else 0))
                        # Equivalent wrapped telemetry headings must also verify.
                        self.attitude = target[3]+2*math.pi+(.2 if failure=="yaw" else 0)
                        return "action_timeout" if failure=="timeout" else "reached"
                    def land(self): return "landed"
                flight = Flight()
                with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ",HOUSE_QWEN_ENDPOINT="local",HOUSE_INSTRUCTION="Turn back."):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError,"mission_turn_back_"):
                            execute(flight,None)
                    else:
                        self.assertEqual(execute(flight,None),"landed")
                self.assertEqual(len(flight.targets),1 if failure=="timeout" else 6)
                for i,target in enumerate(flight.targets,1):
                    self.assertEqual(target[:3],(1.,2.,-1.5))
                    expected=3.+i*math.pi/6
                    self.assertAlmostEqual(target[3],math.atan2(math.sin(expected),math.cos(expected)))
                verified = [e for e in flight.events if e["event"]=="mission_step_verified"]
                self.assertEqual(len(verified),0 if failure else 1)

    def test_crossing_uses_clear_stop_when_center_destination_is_blocked(self):
        mapping = GeometryMap()
        mapping.free = {(n,e) for n in range(-20,41) for e in range(-30,31)}
        opening = Doorway((1.,0.),0.,2.)
        allowed = mapping.safe_cells() - {(17,0)}
        goal = crossing_goal(mapping,(1.4,0.),opening,allowed)
        self.assertNotEqual(cell(goal),(17,0))
        self.assertGreaterEqual(opening.offsets(goal)[0],.65)
        self.assertLessEqual(abs(opening.offsets(goal)[1]),.55)
        self.assertEqual(mapping.plan((1.4,0.),goal,allowed)["status"],"ready")
        # Never replace the destination with a cell beyond the verified safe region.
        before = {p for p in allowed if p[0] <= 14}
        goal = crossing_goal(mapping,(1.4,0.),opening,before)
        self.assertNotEqual(mapping.plan((1.4,0.),goal,before)["status"],"ready")

    def test_landmark_extraction_keeps_attributes_without_motion(self):
        answers = iter([{"choice":"phrase_2"}])
        task={"command":"Fly around the right side of the blue cabinet until past it."}
        self.assertEqual(landmark_phrase(lambda *args:next(answers),"local",task,"x"),"the blue cabinet")
        with self.assertRaises(ValueError):
            landmark_phrase(lambda *args:{"choice":"uncertain"},"local",task,"x")

    def test_oblique_axial_depth_cannot_claim_half_metre_proximity(self):
        view={"depth":np.ones((240,320))}
        observed={"view":1,"evidence":{"range_m":.45,"point_px":[300,180]}}
        self.assertGreater(surface_distance(observed,[view]),.5)
        observed["evidence"]["point_px"]=[160,120]
        self.assertLess(surface_distance(observed,[view]),.5)

    def test_runtime_crossing_recovers_after_depth_veto_before_completing(self):
        for direction in ("ahead", "right"):
            with self.subTest(direction=direction):
                self.run_crossing(direction)

    def test_turn_back_allows_recrossing_previous_opening_in_reverse(self):
        self.run_crossing("ahead",reverse=True)

    def run_crossing(self, direction, reverse=False):
        class Flight:
            position, attitude, down, forward_buffer, sim = (0.,0.,-1.5), 0., -1.5, .4, 0.
            mission_tasks = [{"kind":"cross", "command":"Cross the opening"}]
            def __init__(self): self.events, self.checks = [], 0
            def event(self, kind, **details): self.events.append({"event":kind, **details})
            def plan_while_holding(self, work, args, *rest): return work(*args), None
            def scan_panorama(self, key):
                self.sim += 1
                return None,None,None,[{"position":self.position,"yaw":self.attitude,
                                         "depth":np.full((20,20),np.inf)}],b"panorama"
            def settle(self, target, **kwargs):
                self.position, self.attitude = target[:3], target[3]
                return "reached"
            def observe(self):
                self.checks += 1
                return self.sim,None,np.full((20,20),0. if self.checks == 1 else 4.)
            def land(self): return "landed"
            def abort(self, reason): raise AssertionError(reason)
        flight = Flight()
        flight.mission_tasks = [{"kind":"cross", "direction":direction, "command":"Cross the opening"}]
        if reverse:
            flight.mission_tasks += [{"kind":"turn_back","command":"Turn back."},
                                     {"kind":"cross","command":"Cross back through the opening."}]
        heading = math.pi/2 if direction == "right" else 0.
        opening = Doorway((math.cos(heading),math.sin(heading)),heading,2.)
        mapping = GeometryMap()
        mapping.free = {(n,e) for n in range(-30,41) for e in range(-30,41)}
        mapping.observe = lambda *args: None
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict("os.environ",HOUSE_QWEN_ENDPOINT="local",HOUSE_INSTRUCTION="Cross the opening"), \
                patch("uav_nav.mission_nav.GeometryMap",return_value=mapping), \
                patch("uav_nav.mission_nav.find_opening",side_effect=[opening,Doorway(opening.center,heading+math.pi,2.)]) as detector, \
                patch("uav_nav.mission_nav.choose",return_value={"choice":"yes"}):
            self.assertEqual(execute(flight,lambda depth,**kwargs:float(depth[0,0])),"landed")
        self.assertAlmostEqual(detector.call_args.args[2], heading+(math.pi if reverse else 0))
        if reverse:
            self.assertLess(opening.offsets(flight.position[:2])[0], -.55)
        else:
            self.assertGreater(opening.offsets(flight.position[:2])[0], .55)
        self.assertEqual(flight.outcome,"mission_completed")
        recovery = [e for e in flight.events if e["event"]=="mission_recovery"]
        self.assertEqual(len(recovery),1)
        self.assertEqual(recovery[0]["task_number"],1)
        verified = [e for e in flight.events if e["event"]=="mission_step_verified"]
        self.assertEqual(len(verified),3 if reverse else 1)
        self.assertGreater(verified[0]["evidence"]["signed_distance_m"],.55)


if __name__ == "__main__": unittest.main()
