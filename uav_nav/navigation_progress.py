"""Objective-relative movement eligibility and progress, independent of object names."""
import math

from .geometry_nav import cell
from .occupancy import raster


def approach_candidates(candidates, position, record, mapping, visited, diagnostics=None, filter_candidates=True):
    anchor = record['observations'][0]['position_ned_m']
    start_range = math.dist(position, anchor)
    accepted = []
    annotated = []
    for candidate in candidates:
        path = candidate['path']
        ranges = [math.dist((*p,position[2]),anchor) for p in path]
        gain = start_range-ranges[-1]
        ray = raster(cell(path[-1]),cell(anchor))[:-3]
        visible = bool(ray) and all(p in mapping.free for p in ray)
        # A bounded detour can go around an occluder, but cannot become open-ended exploration.
        bounded = max(ranges) <= start_range+.8
        novel = all(math.dist(path[-1],p) > .35 for p in visited)
        candidate = {**candidate,'target_gain_m':round(gain,3),
                     'target_range_m':round(ranges[-1],3),'predicted_line_of_sight':visible}
        annotated.append(candidate)
        if diagnostics is not None:
            diagnostics.append({'name':candidate['name'],'waypoint':candidate['waypoint'],'target_gain_m':gain,
                                'bounded':bounded,'novel':novel,'predicted_line_of_sight':visible})
        if bounded and (gain >= .1 or novel and ranges[-1] <= start_range+.65):
            accepted.append(candidate)
    improving = [c for c in accepted if c['target_gain_m'] >= .1]
    pool = improving or accepted
    pool.sort(key=lambda c:(not c['predicted_line_of_sight'],-c['target_gain_m'],
                           sum(math.dist(a,b) for a,b in zip(c['path'],c['path'][1:]))))
    full = pool[:8] if improving else pool[:2]
    offered = full if filter_candidates else annotated[:8]
    if diagnostics is not None:
        for detail in diagnostics:
            detail['full_offered'] = any(c['name'] == detail['name'] for c in full)
            detail['offered'] = any(c['name'] == detail['name'] for c in offered)
    return offered




def objective_progress(requirement, result, novel, position, anchor, best_distance):
    if result == 'requirement_verified':
        return True, best_distance
    if requirement['until'] == ['heading']:
        return result == 'rotation_verified', best_distance
    if result != 'reached':
        return False, best_distance
    if anchor is not None and set(requirement['until']) & {'near','crossed'}:
        distance = math.dist(position[:len(anchor)],anchor)
        if best_distance is not None and distance < best_distance-.10:
            return True, distance
        return False, best_distance
    return novel, best_distance
