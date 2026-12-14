"""Consolidate sculptural ridge and valley strokes using training-view evidence."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .cole_line_taxonomy import _validate_training_only_views
from .g2_wireframe_optimizer import (
    G1, G2, G3, _Index, _Track, _anchor, _blend, _chain, _coverage, _degree,
    _evidence, _lengths, _refresh_carriers, _unit,
)
from .multimodal_data import MultiModalSceneBundle
from .progressive_level_consolidator import (
    LEVEL_SPECS, _bilateral_corner_preserving_fairing, fit_parsimonious_macro_primitive,
)
from .schema import CurveNetwork3D
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


def _refit_sculptural(left, right, path, left_end, right_end, p, *, level=2, sigma_p=1.6):
    pts = np.vstack(path)
    s = _lengths(pts)
    # Transfer normals along the oriented stroke, including the new bridge.
    distances, normals = [], []
    for curve, segment, reverse, start in (
        (left, path[0], not left_end, 0.0),
        (right, path[-1], right_end, s[-len(path[-1])]),
    ):
        cn = curve.ribbon.control_normals
        if len(cn):
            distances.extend(np.linspace(start, start + _lengths(segment)[-1], len(cn)))
            normals.extend(cn[::-1] if reverse else cn)
    pts = _bilateral_corner_preserving_fairing(pts, p_scale=p, sigma_p=sigma_p)
    fitted = fit_parsimonious_macro_primitive(
        pts, left.curve_id, p, left.width_px, left.opacity, left.role, left.supporting_views,
        left.ribbon, LEVEL_SPECS[level], pin_start=True, pin_end=True,
    )
    left.primitive_type, left.degree = fitted.primitive_type, fitted.degree
    left.control_points, left.knots = fitted.control_points, fitted.knots
    left.ribbon.control_normals = fitted.ribbon.control_normals
    if normals:
        oriented = np.array(normals)
        for k in range(1, len(oriented)):
            if oriented[k] @ oriented[k-1] < 0:
                oriented[k] *= -1
        positions = _lengths(left.control_points)
        positions *= s[-1] / max(positions[-1], 1e-15)
        interpolated = _unit(np.column_stack([np.interp(positions, distances, v) for v in oriented.T]))
        valid = np.linalg.norm(interpolated, axis=1) > 0
        left.ribbon.control_normals[valid] = interpolated[valid]
    left.ribbon.cole_category = "RIDGE_VALLEY_SUGGESTIVE" if level == 2 else "MATERIAL_ALBEDO_EDGE"


@torch.no_grad()
def optimize_g3_sculptural_curves(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
    *,
    detail_evaluator: GPUViewFieldEvaluator | None = None,
) -> dict[str, Any]:
    """Absorb duplicate ridges, join smooth continuations and regrade isolated ticks."""
    _validate_training_only_views(bundle, evaluator)
    if detail_evaluator is not None:
        _validate_training_only_views(bundle, detail_evaluator)
    ev = detail_evaluator or evaluator
    p = max(float(bundle.median_pixel_scale), 1e-6)
    tracks, fixed = {}, {}
    for i, c in net.curves.items():
        if c.ribbon and c.ribbon.cole_grade in (G1, G2, G3):
            tier = tracks if c.ribbon.cole_grade == G3 else fixed
            tier[i] = _Track(c, p)
    before = len(tracks)
    all_tracks = {**tracks, **fixed}
    weights = {i: tr.s[-1] for i, tr in tracks.items()}
    index = _Index(all_tracks)
    absorbed = 0
    for i in sorted(tracks, key=lambda j: -weights[j]):
        tr = tracks[i]
        if _anchor(tr.c):
            continue
        candidates = index.nearby(tr.x[::4], 6.8*p)
        longer = [j for j in candidates if j in all_tracks and all_tracks[j].s[-1] > tr.s[-1]]
        for j in sorted(longer, key=lambda j: (-all_tracks[j].s[-1], j)):
            target = all_tracks[j]
            if _coverage(tr, target, p, 3.8, 26).mean() >= .70:
                if j in tracks and not _anchor(target.c):
                    _blend(target.c, tr.c, weights[j], weights[i])
                    weights[j] += weights[i]
                del tracks[i], all_tracks[i], net.curves[i]
                absorbed += 1
                break

    changed = set()
    counters = dict(chains_joined=0, bridged_gaps=0, t_passthrough_merges=0)
    net.rebuild_node_incidence()
    _chain(net, tracks, ev, p, counters, changed, weights, fixed, sculptural_refit=_refit_sculptural)
    _refresh_carriers(net, changed)
    net.rebuild_node_incidence()

    all_tracks = {**tracks, **fixed}
    index = _Index(all_tracks)
    ticks = []
    for i, tr in tracks.items():
        c = tr.c
        if (_anchor(c) or c.ribbon.view_mode == "HORIZON_CONTOUR" or tr.s[-1] >= 6.0*p
                or any(_degree(net, c, e) > 1 for e in (0, 1))):
            continue
        ends = tr.x[[0, -1]]
        nearby = index.nearby(ends, 3.7*p) - {i}
        if not any(np.min(np.linalg.norm(all_tracks[j].project(ends)[0] - ends, axis=1)) <= 2.4*p
                   for j in nearby):
            ticks.append(i)
    demoted = 0
    regraded_to_g4 = 0
    if ticks:
        samples = [np.linspace(0, len(tracks[i].x)-1, 7).round().astype(int) for i in ticks]
        support, _ = _evidence(ev, [tracks[i].x[k] for i, k in zip(ticks, samples)],
                               [tracks[i].t[k] for i, k in zip(ticks, samples)], p)
        for i, strength in zip(ticks, np.median(support.reshape(-1, 7), axis=1)):
            tr = tracks[i]
            rib = tr.c.ribbon
            shallow_tick = tr.s[-1] < 5.2*p and float(rib.planar_dihedral_deg) < 23.0
            if strength >= .36 and shallow_tick and (
                float(rib.albedo_contrast) >= .085 and float(rib.photometric_stationarity) >= .30
            ):
                rib.cole_grade = "G4_MATERIAL_ALBEDO"
                rib.cole_category = "MATERIAL_ALBEDO_EDGE"
                rib.cole_salience = round(min(float(rib.cole_salience), .54), 4)
                regraded_to_g4 += 1
            elif strength < .36 or shallow_tick:
                rib.cole_grade = "G5_SHADING_MICRODETAIL"
                rib.cole_category = "SHADING_DETAIL_LINE"
                rib.cole_salience = round(min(float(rib.cole_salience), .28), 4)
                demoted += 1
            else:
                continue
            del tracks[i]
    lengths = [tr.s[-1]/p for tr in tracks.values()]
    median, p90 = np.percentile(lengths, [50, 90]) if lengths else (0., 0.)
    return dict(before_g3_curves=before, after_g3_curves=len(tracks),
                reduction_pct=100*(before-len(tracks))/max(before, 1), absorbed_parallel_g3=absorbed,
                chained_g3_arcs=counters["chains_joined"], bridged_g3_gaps=counters["bridged_gaps"],
                demoted_g3_ticks_to_g5=demoted, regraded_g3_ticks_to_g4=int(regraded_to_g4),
                median_g3_stroke_len_p=float(median),
                p90_g3_stroke_len_p=float(p90))
