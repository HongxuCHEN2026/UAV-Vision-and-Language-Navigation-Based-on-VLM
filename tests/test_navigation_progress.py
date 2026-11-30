import unittest
from uav_nav.geometry_nav import GeometryMap
from uav_nav.doorway import Doorway
from uav_nav.spatial_relations import passage_route
from uav_nav.navigation_progress import approach_candidates, objective_progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.mapping=GeometryMap()
        self.mapping.free={(n,e) for n in range(-30,61) for e in range(-40,41)}
        self.requirement={'travel':'forward','heading_deg':0,'until':['crossed']}

    def test_cross_requires_reachable_exit_and_instruction_direction(self):
        gate=Doorway((1.,0.),0.,1.8)
        route=passage_route(self.mapping,(0.,0.,-1.5),gate,self.requirement,0.)
        self.assertEqual(route['status'],'ready')
        self.assertGreaterEqual(gate.offsets(route['goal'])[0],.65)
        side=Doorway((.95,-1.77),0.,1.8)
        self.assertEqual(passage_route(self.mapping,(0.,0.,-1.5),side,self.requirement,0.)['status'],'direction_incompatible')
        # A real gap followed by a nearby wall is not a usable crossing.
        self.mapping.occupied={(13,e) for e in range(-40,41)}
        self.mapping.free-=self.mapping.occupied
        self.assertNotEqual(passage_route(self.mapping,(0.,0.,-1.5),gate,self.requirement,0.)['status'],'ready')

    def test_unknown_exit_is_not_free_space(self):
        self.mapping.free={p for p in self.mapping.free if p[0]<15}
        self.assertEqual(passage_route(self.mapping,(0.,0.,-1.5),Doorway((1.,0.),0.,1.8),self.requirement,0.)['status'],
                         'exit_route_unverified')

    def test_rotations_do_not_reset_cross_or_approach_progress(self):
        for until in ('crossed','near'):
            for _ in range(39):
                progress,best=objective_progress({'until':[until]},'rotation_verified',False,(0,0,-1.5),(2,0),2.)
                self.assertFalse(progress);self.assertEqual(best,2.)
        self.assertTrue(objective_progress({'until':['heading']},'rotation_verified',False,(0,0,-1.5),None,None)[0])
        self.assertFalse(objective_progress({'until':['near']},'reached',True,(0,1,-1.5),(2,0),2.)[0])
        self.assertTrue(objective_progress({'until':['near']},'reached',True,(.4,0,-1.5),(2,0),2.)[0])

    def test_approach_prefers_progress_and_keeps_bounded_detours(self):
        record={'observations':[{'position_ned_m':(4.,0.,-1.5)}]}
        def move(name,end,via=None):
            return {'name':name,'goal':end,'waypoint':end,'path':[(0,0)]+([via] if via else [])+[end]}
        good=move('target',(2.,0.));away=move('exploration',(-2.,2.));detour=move('detour',(0.,.6))
        choices=approach_candidates([away,good,detour],(0,0,-1.5),record,self.mapping,[])
        self.assertEqual([c['name'] for c in choices],['target'])
        choices=approach_candidates([away,detour],(0,0,-1.5),record,self.mapping,[])
        self.assertEqual([c['name'] for c in choices],['detour'])
        self.assertEqual(approach_candidates([detour],(0,0,-1.5),record,self.mapping,[(0,.6)]),[])
        # A good endpoint does not excuse an arbitrarily long outward excursion.
        self.assertEqual(approach_candidates([move('long',(2,0),(-3,0))],(0,0,-1.5),record,self.mapping,[]),[])
