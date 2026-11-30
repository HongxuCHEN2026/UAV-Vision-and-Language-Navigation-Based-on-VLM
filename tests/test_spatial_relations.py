from contextlib import chdir
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from uav_nav.doorway import Doorway, find_passages
from uav_nav.navigation_loop import execute, verify_requirement
from uav_nav.navigation_plan import navigation_prompt, validate_navigation_plan
from uav_nav.spatial_relations import ground_passage, relation


def crossing(target="the archway beside the cabinet"):
    return dict(command="Cross "+str(target),target=target,heading_deg=None,travel="forward",
                side=None,until=["crossed"],distance_m=None)


class SpatialRelationTests(unittest.TestCase):
    def test_named_cross_and_bypass_contract_preserves_target_and_side(self):
        for target in ("the archway","the gap between the cabinets","the doorway on the left"):
            task=crossing(target)
            self.assertEqual(validate_navigation_plan([task]),[task])
            self.assertEqual(relation(task),"cross")
        task={**crossing("the sofa"),"until":["passed"],"side":"right"}
        self.assertEqual(relation(validate_navigation_plan([task])[0]),"bypass")
        for task in (crossing(None),{**task,"side":None}):
            with self.assertRaises(ValueError):validate_navigation_plan([task])
        prompt=navigation_prompt("Cross the archway")
        self.assertIn("MUST retain the full passage description",prompt)
        self.assertIn("entire room",prompt)

    def test_multiple_gaps_between_furniture_boundaries_are_candidates(self):
        across=np.r_[np.linspace(-3.,-2.,50),np.linspace(-.5,.5,60),np.linspace(2.,3.,50)]
        points=np.column_stack((np.ones_like(across),across))
        candidates=find_passages(points,(0.,0.),0.)
        self.assertTrue(any(p.center[1]<-.8 for p in candidates))
        self.assertTrue(any(p.center[1]>.8 for p in candidates))
        solid=np.column_stack((np.ones(120),np.linspace(-3.,3.,120)))
        self.assertEqual(find_passages(solid,(0.,0.),0.),[])

    def test_visual_target_binding_can_reject_nearer_gap_and_select_another(self):
        candidates=[Doorway((1.,-.8),0.,1.4),Doorway((1.,.8),0.,1.4)]
        views=[dict(rgb=np.zeros((240,320,3),dtype=np.uint8),depth=np.full((240,320),4.),
                    position=(0.,0.,-1.5),yaw=y,frame_sim_s=1.) for y in (-.7,.7)]
        request=Mock(side_effect=[{"choice":"different"},{"choice":"match"}])
        from uav_nav.geometry_nav import GeometryMap
        mapping=GeometryMap();mapping.free={(n,e) for n in range(-20,51) for e in range(-35,36)}
        with TemporaryDirectory() as tmp,chdir(tmp):
            passage,record=ground_passage(request,"local","test","Cross the right gap",crossing("the right gap"),
                views,(0.,0.,-1.5),0.,[],detect=lambda *a:candidates,mapping=mapping,
                validate=lambda *args: {'status':'ready'})
            self.assertEqual(passage,candidates[1])
            self.assertEqual(record["target"],"the right gap")
            self.assertTrue(Path(record["image"]).exists())
            self.assertTrue(all("image_base64" in call.args[1] for call in request.call_args_list))
            request.side_effect=None;request.return_value={"choice":"unsupported"}
            with self.assertRaisesRegex(RuntimeError,"cross_target_unsupported"):
                ground_passage(request,"local","solid","Cross the crate",crossing("the crate"),
                    views,(0.,0.,-1.5),0.,[],detect=lambda *a:candidates,mapping=mapping,
                    validate=lambda *args: {'status':'ready'})

    def test_crossing_requires_grounded_identity_as_well_as_motion(self):
        request=Mock(side_effect=AssertionError("Crossing motion must not be guessed from a new image"))
        for evidence,expected in (({"crossed":True},"uncertain"),
                                  ({"crossed":False,"target_grounded":True},"uncertain"),
                                  ({"crossed":True,"target_grounded":True},"verified")):
            self.assertEqual(verify_requirement(request,"local","test","Cross the arch",crossing(),evidence,b"image")["choice"],expected)

    def test_executor_crosses_bound_passage_without_surface_object_localization(self):
        from uav_nav.geometry_nav import GeometryMap
        mapping=GeometryMap();mapping.free={(n,e) for n in range(-20,51) for e in range(-25,26)}
        mapping.observe=lambda *a:None
        gate=Doorway((1.,0.),0.,2.)
        class Flight:
            position=(0.,0.,-1.5)
            down,attitude,forward_buffer,sim=-1.5,0.,.4,0.
            navigation_requirements=[crossing()]
            def __init__(self):self.events=[]
            def event(self,name,**data):self.events.append({"event":name,**data})
            def plan_while_holding(self,work,args,*rest):return work(*args),None
            def scan_panorama(self,key):
                self.sim+=1
                return None,None,None,[dict(position=self.position,yaw=self.attitude,depth=np.full((20,20),4.))],b"image"
            def observe(self):return self.sim,None,np.full((20,20),4.)
            def settle(self,target,**kwargs):self.position,self.attitude=target[:3],target[3];return "reached"
            def abort(self,reason):raise AssertionError(reason)
            def land(self):return "landed"
        flight=Flight()
        def policy(endpoint,payload):return {"choice":next(c['name'] for c in payload['choices'] if c['name'].startswith('move_'))}
        record={"target":crossing()["target"],"center":gate.center,"grounding":{"choice":"match"}}
        with TemporaryDirectory() as tmp,chdir(tmp),patch.dict(os.environ,HOUSE_INSTRUCTION="Cross the archway",HOUSE_QWEN_ENDPOINT="local"), \
             patch('uav_nav.navigation_loop.GeometryMap',return_value=mapping), \
             patch('uav_nav.navigation_loop.ground_passage',return_value=(gate,record)), \
             patch('uav_nav.navigation_loop.observe_object',side_effect=AssertionError("Empty passage is not a solid target")), \
             patch('uav_nav.navigation_loop.evaluate',side_effect=policy):
            self.assertEqual(execute(flight,lambda *a,**k:4.),"landed")
            state=json.loads(Path('navigation-state.json').read_text())
            self.assertTrue(state['mission_completed'])
            self.assertEqual(state['regions'][0]['target'],crossing()['target'])
        self.assertGreaterEqual(flight.position[0],1.55)
        names=[e['event'] for e in flight.events]
        self.assertLess(names.index('navigation_passage_grounded'),names.index('navigation_crossed'))
