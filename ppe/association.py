"""Decide which helmet / no_helmet / vest / no_vest box belongs to which person in ONE frame.

Method (box-overlap rule), in plain words
-----------------------------------------
1. Every person box gets a head region (top part of the box) and a torso region (middle part).
   The fractions are in config.yaml.
2. For every PPE box and person we measure the overlap: how much of the PPE box lies inside that
   person's matching region (helmet / no_helmet use the head region, vest / no_vest the torso).
   Pairs below association.min_overlap are not allowed.
3. A pair gets a score = overlap + closeness. Closeness says how near the PPE box centre is to the
   region centre (in person widths). This is what separates two workers standing behind each other:
   a helmet can lie inside BOTH head regions, but it is closer to one of them.
4. The assignment is one-to-one and global (Hungarian algorithm, scipy). A greedy match can steal a
   good pair for its first PPE box and leave a worse one for the next; Hungarian picks the set of
   pairs with the best total score. A PPE box belongs to at most one person.
5. A person has one head: if a helmet AND a no_helmet land on the same head, the higher score wins
   and the other box becomes an orphan (counted as a "conflict").

Status: ok (helmet / vest matched), violation (no_helmet / no_vest matched), unknown (nothing matched).
"unknown" is NOT a violation: the detector may just have missed the item. What the violation logic does
with it is decided by association.unknown_policy.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import Detection, PersonStatus, box_area, intersection

GROUPS = (   # (positive class, negative class, region key, attribute prefix)
    ("helmet", "no_helmet", "head_region", "helmet"),
    ("vest", "no_vest", "torso_region", "vest"),
)


@dataclass
class AssociationResult:
    persons: List[PersonStatus]
    orphans: List[Detection]
    stats: Dict[str, int] = field(default_factory=dict)


def region_box(person_box, frac):
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    return (x1, y1 + frac[0] * h, x2, y1 + frac[1] * h)


def region_score(ppe_box, region, person_width, min_overlap) -> float:
    """0 means 'not allowed'. Otherwise overlap + closeness (both between 0 and 1)."""
    area = box_area(ppe_box)
    if area <= 0:
        return 0.0
    overlap = intersection(ppe_box, region) / area
    if overlap <= 0 or overlap < min_overlap:
        return 0.0
    pcx, pcy = (ppe_box[0] + ppe_box[2]) / 2, (ppe_box[1] + ppe_box[3]) / 2
    rcx, rcy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
    closeness = max(0.0, 1.0 - np.hypot(pcx - rcx, pcy - rcy) / max(person_width, 1e-6))
    return overlap + closeness


def _assign(persons, ppe_dets, regions, min_overlap):
    """Hungarian assignment for one PPE class. Returns {person_index: (ppe_index, score)}."""
    if not persons or not ppe_dets:
        return {}
    score = np.zeros((len(persons), len(ppe_dets)))
    for i, p in enumerate(persons):
        for j, d in enumerate(ppe_dets):
            score[i, j] = region_score(d.xyxy, regions[i], p.xyxy[2] - p.xyxy[0], min_overlap)
    rows, cols = linear_sum_assignment(-score)
    return {int(r): (int(c), float(score[r, c])) for r, c in zip(rows, cols) if score[r, c] > 0}


def associate(detections: List[Detection], cfg: dict) -> AssociationResult:
    a = cfg["association"]
    persons = [d for d in detections if d.name == "person"]
    result = [PersonStatus(person=p) for p in persons]
    orphans: List[Detection] = []
    matched = conflicts = 0

    for pos, neg, region_key, attr in GROUPS:
        regions = [region_box(p.xyxy, a[region_key]) for p in persons]
        found = {}                                  # person index -> [(score, Detection, status)]
        for cls_name, status in ((pos, "ok"), (neg, "violation")):
            dets = [d for d in detections if d.name == cls_name]
            assigned = _assign(persons, dets, regions, a["min_overlap"])
            for pi, (dj, sc) in assigned.items():
                found.setdefault(pi, []).append((sc, dets[dj], status))
            used = {dj for dj, _ in assigned.values()}
            orphans += [d for j, d in enumerate(dets) if j not in used]
        for pi, options in found.items():
            options.sort(key=lambda o: (-o[0], -o[1].conf))
            _, det, status = options[0]
            if len(options) > 1:
                conflicts += 1
                orphans += [o[1] for o in options[1:]]
            setattr(result[pi], attr + "_status", status)
            setattr(result[pi], attr + "_det", det)
            matched += 1

    stats = {"persons": len(persons), "matched": matched, "orphans": len(orphans), "conflicts": conflicts}
    return AssociationResult(result, orphans, stats)
