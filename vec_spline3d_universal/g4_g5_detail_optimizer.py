"""Consolidate material boundaries and retain distinct shading indications in 3D."""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from .cole_line_taxonomy import _validate_training_only_views
from .g2_wireframe_optimizer import (
    COS, G1, G2, G3, _Index, _Track, _anchor, _blend, _coverage, _degree,
    _endpoints, _nid, _refresh_carriers,
)
from .g3_sculptural_optimizer import _refit_sculptural
from .multimodal_data import MultiModalSceneBundle
from .schema import CurveNetwork3D
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator

G4 = "G4_MATERIAL_ALBEDO"
G5 = "G5_SHADING_MICRODETAIL"


def _absorb(net, tracks, weights, grade, p):
    material = grade == G4
    radius, angle, fraction = (3.2, 24, .72) if material else (2.8, 26, .75)
    eligible = {i: tr for i, tr in tracks.items() if not material or tr.c.ribbon.cole_grade != G5}
    index = _Index(eligible)
    absorbed = 0
    for i in sorted(eligible, key=lambda j: (-eligible[j].s[-1], j)):
        source = eligible[i]
        if source.c.ribbon.cole_grade != grade or _anchor(source.c):
            continue
        nearby = index.nearby(source.x[::4], (radius + 3)*p)
        longer = [j for j in nearby if j in tracks and tracks[j].s[-1] > source.s[-1]]
        for j in sorted(longer, key=lambda j: (-tracks[j].s[-1], j)):
            target = tracks[j]
            if _coverage(source, target, p, radius, angle).mean() < fraction:
                continue
            if material and target.c.ribbon.cole_grade == G4 and not _anchor(target.c):
                _blend(target.c, source.c, weights[j], weights[i])
                weights[j] += weights[i]
            del net.curves[i], tracks[i]
            absorbed += 1
            break
    return absorbed


def _join_material(net, tracks, weights, p):
    joined = 0
    changed = set()
    for _ in range(4):
        material = {i: tr for i, tr in tracks.items() if tr.c.ribbon.cole_grade == G4 and not _anchor(tr.c)}
        if len(material) < 2:
            break
        ids, ends, tangents = _endpoints(material)
        owners = np.repeat(list(net.curves), 2)
        all_ends = np.vstack([c.control_points[[0, -1]] for c in net.curves.values()])
        neighbors = cKDTree(all_ends).query_ball_point(ends, 2.2*p)
        pairs = cKDTree(ends).query_pairs(2.4*p, output_type="ndarray")
        used = set()
        for a, b in sorted(pairs, key=lambda pair: (np.linalg.norm(ends[pair[0]]-ends[pair[1]]), *pair)):
            i, j = ids[a], ids[b]
            if i == j or i in used or j in used or -tangents[a] @ tangents[b] < COS[34]:
                continue
            left, right = tracks[i], tracks[j]
            ca, cb = left.c, right.c
            if ca.ribbon.view_mode != cb.ribbon.view_mode:
                continue
            if any(np.linalg.norm(tr.x[0]-tr.x[-1]) <= 1e-8*p for tr in (left, right)):
                continue
            if (_degree(net, ca, a%2) > 2 or _degree(net, cb, b%2) > 2
                    or set(owners[neighbors[a] + neighbors[b]]) - {i, j}):
                continue
            path = [left.x if a%2 else left.x[::-1], right.x[::-1] if b%2 else right.x]
            ca.start_node_id, ca.end_node_id = _nid(ca, 1-a%2), _nid(cb, 1-b%2)
            _blend(ca, cb, weights[i], weights[j])
            weights[i] += weights[j]
            _refit_sculptural(ca, cb, path, a%2, b%2, p, level=3, sigma_p=1.2)
            tracks[i] = _Track(ca, p)
            del net.curves[j], tracks[j]
            used.update((i, j))
            changed.add(i)
            joined += 1
        if not used:
            break
        net.rebuild_node_incidence()
    _refresh_carriers(net, changed)
    return joined


@torch.no_grad()
def optimize_g4_g5_detail_tiers(
    net: CurveNetwork3D, bundle: MultiModalSceneBundle, evaluator: GPUViewFieldEvaluator,
    device: torch.device, *, detail_evaluator: GPUViewFieldEvaluator | None = None,
) -> dict[str, Any]:
    _validate_training_only_views(bundle, evaluator)
    if detail_evaluator is not None:
        _validate_training_only_views(bundle, detail_evaluator)
    p = max(float(bundle.median_pixel_scale), 1e-6)
    tracks = {i: _Track(c, p) for i, c in net.curves.items()
              if c.ribbon and c.ribbon.cole_grade in (G1, G2, G3, G4, G5)}
    before = Counter(tr.c.ribbon.cole_grade for tr in tracks.values())
    weights = {i: tr.s[-1] for i, tr in tracks.items()}
    absorbed = _absorb(net, tracks, weights, G4, p)
    net.rebuild_node_incidence()
    joined = _join_material(net, tracks, weights, p)
    duplicates = _absorb(net, tracks, weights, G5, p)
    roles = Counter()
    for tr in tracks.values():
        rib = tr.c.ribbon
        length = tr.s[-1] / p
        if rib.cole_grade == G4:
            semantic = _anchor(tr.c) or length >= 8.5 or rib.chroma_contrast >= .115 or rib.cole_salience >= .58
            rib.detail_subrole = "SEMANTIC_ALBEDO" if semantic else "TEXTURE_INDICATION"
        elif rib.cole_grade == G5:
            if rib.photometric_stationarity < .42 or (
                rib.photometric_stationarity < .58 and rib.luma_contrast >= .095 and rib.chroma_contrast < .060
            ):
                rib.detail_subrole = "SPECULAR_GLINT"
            elif length >= 6.5:
                rib.detail_subrole = "SHADOW_TERMINATOR"
            else:
                rib.detail_subrole = "MICRO_TEXTURE_SHADING"
        else:
            rib.detail_subrole = ""
        roles[rib.detail_subrole] += 1
    net.rebuild_node_incidence()
    return dict(before_g4_curves=before[G4], after_g4_curves=before[G4]-absorbed-joined,
                g4_reduction_pct=100*(absorbed+joined)/max(before[G4], 1),
                absorbed_parallel_g4=absorbed, chained_g4_arcs=joined,
                g4_semantic_albedo_count=roles["SEMANTIC_ALBEDO"],
                g4_texture_indication_count=roles["TEXTURE_INDICATION"],
                before_g5_curves=before[G5], after_g5_curves=before[G5]-duplicates,
                g5_reduction_pct=100*duplicates/max(before[G5], 1), absorbed_duplicate_g5=duplicates,
                g5_specular_glint_count=roles["SPECULAR_GLINT"],
                g5_shadow_terminator_count=roles["SHADOW_TERMINATOR"],
                g5_micro_texture_count=roles["MICRO_TEXTURE_SHADING"])
