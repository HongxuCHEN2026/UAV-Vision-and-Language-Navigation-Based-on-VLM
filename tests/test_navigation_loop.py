from contextlib import chdir
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from uav_nav.doorway import Doorway
from uav_nav.geometry_nav import GeometryMap
from uav_nav.grounding import ObjectMemory
from uav_nav.mission_nav import bypass_allowed
from uav_nav.navigation_loop import bind_object, centered_crossing_goal, execute, measured_predicates, movement_candidates, rotate, select_action, verify_requirement
from uav_nav.navigation_plan import navigation_prompt, validate_navigation_plan
from uav_nav.scoring import Scorer, validate_request


def requirement(**changes):
    return {"command":"Find the blue box on the tall stand.", "target":"blue box on the tall stand",
            "heading_deg":None,"travel":"forward","side":None,"until":["visible"],"distance_m":None,**changes}


class NavigationLoopTests(unittest.TestCase):
    def test_metric_verification_uses_measurements_and_visual_verification_cannot_override_missing_motion(self):
        task=requirement(target=None,heading_deg=-45,travel="any",until=["heading"])
        request=Mock(return_value={"choice":"uncertain"})
        self.assertEqual(verify_requirement(request,"local","step1","Turn left",task,{"heading":True},b"image")["choice"],"verified")
        request.assert_not_called()
        self.assertEqual(verify_requirement(request,"local","step1","Turn left",task,{"heading":False},b"image")["choice"],"uncertain")
        request.assert_not_called()
        task=requirement(until=["near"],distance_m=.5)
        self.assertEqual(verify_requirement(request,"local","step2","Approach blue",task,{"near":True},b"image")["choice"],"uncertain")
        request.assert_called_once()
        request.reset_mock()
        request.return_value={"choice":"verified"}
        self.assertEqual(verify_requirement(request,"local","step2","Approach blue",task,{"near":False},b"image")["choice"],"uncertain")
        request.assert_not_called()

    def test_shortened_target_reference_binds_existing_identity_without_claiming_visibility(self):
        memory=ObjectMemory()
        record=memory.remember("the blue box on the tall stand",[3.,0.,-1.5],"box.png",{},1,0.)
        task=requirement(target="the blue box",until=["near"],distance_m=.5)
        request=Mock(return_value={"choice":record["id"]})
        self.assertEqual(bind_object(request,"local","step2","Find the blue box then approach it",task,memory,{}),record["id"])
        self.assertIn("does not assert",request.call_args.args[1]["state"]["question"])
        request.return_value={"choice":"uncertain"}
        with self.assertRaisesRegex(RuntimeError,"reference_uncertain"):
            bind_object(request,"local","step2","Approach it",task,memory,{})
        request.return_value={"choice":"new_object"}
        self.assertIsNone(bind_object(request,"local","step2","Find another box",task,memory,{}))

    def test_contract_rejects_unverifiable_or_missing_constraints(self):
        validate_navigation_plan([requirement()])
        for change in ({"until":[]}, {"until":["invented"]}, {"until":["passed"]},
                       {"heading_deg":float("nan")}, {"heading_deg":True}, {"target":None},
                       {"until":["crossed"],"target":None}, {"side":"left"}, {"distance_m":.5},
                       {"until":["near"],"distance_m":.1}, {"until":["heading","visible"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_navigation_plan([requirement(**change)])
        with self.assertRaises(ValueError):
            validate_navigation_plan([])

    def test_navigation_generation_uses_separate_prompt_and_strict_validation(self):
        data={"observation_id":"nav","timestamp":100.,"input_mode":"navigation_plan",
              "state":{"mission":"Keep searching forward until you see the blue box on the tall stand."}}
        self.assertIsNone(validate_request(data,now=101))
        with self.assertRaises(ValueError):
            validate_request({**data,"choices":[]},now=101)
        output=SimpleNamespace(text=json.dumps([requirement()]),finish_reason="stop")
        scorer=Scorer.__new__(Scorer)
        scorer.task_plan=Mock(return_value={"steps":[{"command":requirement()["command"],"completion_condition":"Visible"}]})
        scorer.llm=SimpleNamespace(chat=Mock(return_value=[SimpleNamespace(outputs=[output])]))
        with patch.dict(sys.modules,{"vllm":SimpleNamespace(SamplingParams=Mock())}):
            result=scorer.evaluate(data,None)
            self.assertEqual(result["input_mode"],"navigation_plan")
            self.assertEqual(result["steps"],[requirement()])
            output.text='[]'
            with self.assertRaises(ValueError): scorer.evaluate(data,None)
        prompt=navigation_prompt(data["state"]["mission"])
        self.assertIn("do not guess a crossing count",prompt)
        self.assertIn("complete object description",prompt)

    def test_rotation_is_parameterized_and_holds_position(self):
        class Flight:
            position=(0.,0.,-1.5)
            down=-1.5
            attitude=0.
            def __init__(self): self.targets=[]
            def settle(self,target):
                self.targets.append(target)
                self.position,self.attitude=target[:3],target[3]
                return "reached"
        for degrees in (-135,-45,30,90,180):
            flight=Flight()
            rotate(flight,math.radians(degrees))
            self.assertAlmostEqual(flight.attitude,math.radians(degrees))
            self.assertEqual(len(flight.targets),math.ceil(abs(degrees)/30))
            self.assertTrue(all(t[:3]==(0.,0.,-1.5) for t in flight.targets))
        flight=Flight()
        def drift(target):
            flight.position=(.2,0.,-1.5)
            return "reached"
        flight.settle=drift
        with self.assertRaisesRegex(RuntimeError,"unverified"): rotate(flight,1.)

    def test_passing_uses_constrained_translation_not_rotation(self):
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-20,71) for e in range(-40,41)}
        bounds={"forward_min":2.,"forward_max":3.,"right_min":-.5,"right_max":.5,"heading":0.}
        for target,side in (("bookshelf","left"),("large box beside the sofa","right"),("sofa","left")):
            task=requirement(target=target,until=["passed"],side=side)
            actions=movement_candidates(mapping,(0.,0.,-1.5),task,0.,[],None,bounds,None)
            self.assertTrue(actions)
            self.assertTrue(all(a["kind"]=="move" for a in actions))
            for action in actions:
                for start,end in zip(action["path"],action["path"][1:]):
                    for t in np.linspace(0,1,100):
                        p=tuple(a+(b-a)*t for a,b in zip(start,end))
                        self.assertTrue(bypass_allowed(p,bounds,side))
            evidence=measured_predicates(task,(0.,0.,-1.5),(0.,0.,-1.5),True,{},[],
                                         [(0.,0.),(0.,0.)],bounds,False,ObjectMemory())
            self.assertFalse(evidence["passed"])

    def test_completion_cannot_be_selected_without_measured_evidence(self):
        def request(endpoint,payload):
            self.assertNotIn("verify",[c["name"] for c in payload["choices"]])
            return {"choice":"verify"}
        with self.assertRaisesRegex(ValueError,"Unknown or stale"):
            select_action(request,"local","test","find blue",requirement(),
                          {"evidence":{"heading":False,"visible":False},"route_heading_rad":0.},[],b"image")

    def test_satisfied_heading_requests_verification_without_model_delay(self):
        task=requirement(target=None,heading_deg=180,until=["heading"],travel="any")
        request=Mock(return_value={"choice":"observe"})
        action,answer=select_action(request,"local","test","Turn back then find a box",task,
                                   {"evidence":{"heading":True,"visible":False},"route_heading_rad":math.pi},[],b"image")
        self.assertEqual(action["kind"],"verify")
        self.assertEqual(answer["source"],"measured_predicate_gate")
        request.assert_not_called()

    def test_unrelated_opening_cannot_block_a_side_pass(self):
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-20,71) for e in range(-40,41)}
        bounds={"forward_min":2.,"forward_max":3.,"right_min":-.5,"right_max":.5,"heading":0.}
        task=requirement(target="bookshelf",until=["passed"],side="right")
        opening=Doorway((2.5,-1.),0.,1.2)
        actions=movement_candidates(mapping,(0.,0.,-1.5),task,0.,[],opening,bounds,None)
        self.assertTrue(any(a["waypoint"][0]>3.45 and a["waypoint"][1]>.95 for a in actions))
        self.assertFalse(any("opening" in a["description"] for a in actions))

    def test_intermediate_waypoint_does_not_replace_intended_goal(self):
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-20,31) for e in range(-25,26)}
        actions=movement_candidates(mapping,(0.,0.,-1.5),requirement(),0.,[],None,None,None,(6.,0.))
        action=actions[0]
        self.assertEqual(action["goal"],(6.,0.))
        self.assertLess(action["waypoint"][0],3.)
        self.assertEqual(action["waypoint"],action["path"][-1])
        self.assertIn("intermediate",action["description"])

    def test_repeated_scans_do_not_displace_the_commanded_hover_point(self):
        class Flight:
            position=(.04,0.,-1.5)
            navigation_hold=(0.,0.)
            down,attitude=-1.5,0.
            def settle(self,target):
                self.position=(target[0]+.04,target[1],target[2])
                self.attitude=target[3]
                return "reached"
        flight=Flight()
        for angle in (1.,2.,3.,0.,1.):rotate(flight,angle)
        self.assertAlmostEqual(flight.position[0],.04)
        self.assertEqual(flight.navigation_hold,(0.,0.))

    def test_pure_turn_uses_live_attitude_without_intervening_panorama_sweeps(self):
        class Flight:
            position=(0.,0.,-1.5)
            down,attitude=-1.5,0.
            navigation_requirements=[requirement(target=None,heading_deg=180,until=["heading"],travel="any")]
            scan_panorama=Mock(side_effect=AssertionError("Pure turns must not sweep the camera"))
            def __init__(self):self.events=[]
            def event(self,name,**data):self.events.append({"event":name,**data})
            def plan_while_holding(self,work,args,*rest):return work(*args),None
            def settle(self,target,**kwargs):
                self.position,self.attitude=target[:3],target[3]
                return "reached"
            def land(self):return "landed"
            def abort(self,reason):raise AssertionError(reason)
        def policy(endpoint,payload):
            self.assertEqual(payload['input_mode'],'state_only')
            return {'choice':'rotate'}
        flight=Flight()
        with TemporaryDirectory() as tmp,chdir(tmp), \
             patch.dict(os.environ,HOUSE_INSTRUCTION="Turn back",HOUSE_QWEN_ENDPOINT="local"), \
             patch("uav_nav.navigation_loop.evaluate",side_effect=policy):
            self.assertEqual(execute(flight,lambda *a,**k:4.),"landed")
        self.assertEqual([e['number'] for e in flight.events if e['event']=='navigation_requirement_verified'],[1])
        self.assertAlmostEqual(flight.attitude,math.pi)
        flight.scan_panorama.assert_not_called()

    def test_biased_opening_midpoint_does_not_target_the_jamb(self):
        mapping=GeometryMap()
        mapping.free={(n,e) for n in range(-20,41) for e in range(-30,31)}
        mapping.occupied={(10,e) for e in range(-30,31) if abs(e)>=9}
        mapping.free-=mapping.occupied
        opening=Doorway((1.,-.3),0.,2.4)
        goal=centered_crossing_goal(mapping,(0.,0.),opening,mapping.safe_cells())
        self.assertLess(abs(goal[1]),.15)
        self.assertGreater(goal[0],1.5)

    def test_redundant_observation_is_bounded_but_stop_remains_available(self):
        request=Mock(return_value={"choice":"stop"})
        state={"evidence":{"visible":False},"decisions_without_progress":2}
        move={"name":"move_1","kind":"move","description":"Safe forward viewpoint"}
        select_action(request,"local","test","Find a box",requirement(),state,[move],b"image")
        self.assertEqual([c["name"] for c in request.call_args.args[1]["choices"]],["stop","move_1"])
        select_action(request,"local","test","Find a box",requirement(),state,[],b"image")
        self.assertIn("observe",[c["name"] for c in request.call_args.args[1]["choices"]])

    def test_depth_veto_excludes_same_local_destination_but_allows_new_viewpoint(self):
        request=Mock(return_value={"choice":"move_2"})
        state={"evidence":{"visible":False},"position_ned_m":(0.,0.,-1.5),
               "recent_actions":[{"result":"depth_veto","waypoint":(.2,0.),
                                   "position_ned_m":(.02,0.,-1.5)}]}
        moves=[{"name":"move_1","kind":"move","waypoint":(.25,0.),"description":"Blocked approach"},
               {"name":"move_2","kind":"move","waypoint":(0.,.5),"description":"Different viewpoint"}]
        action,_=select_action(request,"local","test","Find a box",requirement(),state,moves,b"image")
        self.assertEqual(action["name"],"move_2")
        self.assertNotIn("move_1",[c["name"] for c in request.call_args.args[1]["choices"]])
        self.assertIn("stop",[c["name"] for c in request.call_args.args[1]["choices"]])
        state["position_ned_m"]=(0.,.5,-1.5)
        select_action(request,"local","test","Find a box",requirement(),state,moves,b"image")
        self.assertIn("move_1",[c["name"] for c in request.call_args.args[1]["choices"]])

    def test_near_requires_fresh_identity_and_real_progress(self):
        memory=ObjectMemory()
        record=memory.remember("box",[3.,0.,-1.5],"box.png",{},1,0.)
        observed={"status":"observed","object_id":record["id"],"view":1,
                  "evidence":{"range_m":.3,"point_px":[10,10]}}
        views=[{"depth":np.ones((20,20))}]
        task=requirement(until=["near"],distance_m=.5)
        for position,observation,expected in (((0.,0.,-1.5),observed,False),
                                             ((2.5,0.,-1.5),{"status":"not_visible"},False),
                                             ((2.5,0.,-1.5),observed,True)):
            evidence=measured_predicates(task,position,(0.,0.,-1.5),False,observation,views,[],None,False,memory)
            self.assertEqual(evidence["near"],expected)

    def test_same_loop_handles_variable_opening_counts(self):
        for count, blocked in ((0,False),(1,False),(3,False),(1,True),(1,"loop"),(1,"drift")):
            mapping=GeometryMap()
            mapping.free={(n,e) for n in range(-20,181) for e in range(-25,26)}
            mapping.observe=lambda *args:None
            memory=ObjectMemory()
            target_x=3.*count+1.8
            class Flight:
                position=(0.,0.,-1.5)
                down,attitude,forward_buffer,sim=-1.5,0.,.4,0.
                navigation_requirements=[requirement(travel="any" if blocked=="loop" else "forward")]
                def __init__(self): self.events=[]
                def event(self,name,**data): self.events.append({"event":name,**data})
                def plan_while_holding(self,work,args,*rest): return work(*args),None
                def scan_panorama(self,key):
                    self.sim+=1
                    if blocked=="drift":self.position=(self.position[0]+.05,0.,self.down)
                    return None,None,None,[{"position":self.position,"yaw":self.attitude,
                                            "depth":np.full((20,20),4.)}],b"image"
                def settle(self,target,**kwargs):
                    self.position,self.attitude=target[:3],target[3]
                    return "reached"
                def observe(self): return self.sim,None,np.full((20,20),4.)
                def abort(self,reason): raise AssertionError(reason)
                def land(self): return "landed"
            flight=Flight()
            def detector(points,origin,heading,lateral):
                return next((Doorway((x,0.),0.,2.) for x in (3.*i for i in range(1,count+1))
                             if .3<x-origin[0]<2.2),None)
            def perception(*args,**kwargs):
                if flight.position[0]<target_x: return {"status":"not_visible"}
                r=memory.remember("box",[target_x+1,0.,-1.5],"box.png",{},1,flight.sim)
                return {"status":"observed","object_id":r["id"]}
            def policy(endpoint,payload):
                names=[c["name"] for c in payload["choices"]]
                preferred=next((n for n in ("verify","verified","yes","rotate") if n in names),
                               next((n for n in names if n.startswith("move_")),"observe"))
                return {"choice":preferred}
            def candidates(*args):
                if blocked=="drift":return []
                if blocked!="loop":return movement_candidates(*args)
                point=(.65 if flight.position[0]<.3 else 0.,0.)
                return [{"name":"move_1","kind":"move","goal":point,"waypoint":point,
                         "path":[flight.position[:2],point],"description":"Reachable alternate viewpoint"}]
            with TemporaryDirectory() as tmp,chdir(tmp), \
                 patch.dict(os.environ,HOUSE_INSTRUCTION="Search forward until blue is found",HOUSE_QWEN_ENDPOINT="local"), \
                 patch("uav_nav.navigation_loop.GeometryMap",return_value=mapping), \
                 patch("uav_nav.navigation_loop.ObjectMemory",return_value=memory), \
                 patch("uav_nav.navigation_loop.find_opening",side_effect=detector), \
                 patch("uav_nav.navigation_loop.movement_candidates",side_effect=candidates), \
                 patch("uav_nav.navigation_loop.observe_object",side_effect=perception), \
                 patch("uav_nav.navigation_loop.evaluate",side_effect=policy):
                if blocked:
                    with self.assertRaisesRegex(AssertionError,"navigation_no_progress"):
                        execute(flight,lambda *a,**k:4. if blocked=="loop" else 0.)
                    self.assertFalse([e for e in flight.events if e["event"]=="navigation_verified"])
                    if blocked=="loop":
                        self.assertTrue([e for e in flight.events if e["event"]=="navigation_recovery"])
                        self.assertLess(len([e for e in flight.events if e["event"]=="navigation_move"]),12)
                    else:
                        self.assertFalse([e for e in flight.events if e["event"]=="navigation_move"])
                    continue
                self.assertEqual(execute(flight,lambda *a,**k:4.),"landed")
                self.assertTrue(json.loads(Path("navigation-state.json").read_text())["mission_completed"])
            crossings=[e for e in flight.events if e["event"]=="navigation_crossed"]
            self.assertEqual(len(crossings),count)
            self.assertGreaterEqual(flight.position[0],target_x)


if __name__ == "__main__":
    unittest.main()
