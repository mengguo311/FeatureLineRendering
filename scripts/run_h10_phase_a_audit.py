"""Run training-only Stage 6, replay Cole from disk, and check H9 geometry survival."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_canonical_shape_experiment import _load_cached_training_rgb_edges, _load_scene_and_base_network
from scripts.run_three_directions_experiment import _restore_annotated_network
from vec_spline3d_universal.canonical_contract import is_certified_structural_anchor, validate_canonical_integrity
from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes
from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories
from vec_spline3d_universal.fragment_purifier import _extract_planar_apertures_from_guides
from vec_spline3d_universal.g1_boundary_optimizer import optimize_g1_outer_boundaries
from vec_spline3d_universal.g2_wireframe_optimizer import optimize_g2_structural_wireframe
from vec_spline3d_universal.g3_sculptural_optimizer import optimize_g3_sculptural_curves
from vec_spline3d_universal.g4_g5_detail_optimizer import optimize_g4_g5_detail_tiers
from vec_spline3d_universal.horizon_decoupling import decouple_static_vs_horizon_curves
from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, drawable_backbone, prune_network_to_g1_g2_backbone,
)
from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
from vec_spline3d_universal.schema import COLE_GRADES, CurveNetwork3D, _atomic_output, resolve_safe_path
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


def survival(original, graded):
    ids = [i for i, c in original.curves.items() if is_certified_structural_anchor(c)]
    intact = 0
    for i in ids:
        a, b = original.curves[i], graded.curves.get(i)
        if (b and b.role == a.role and b.metadata == a.metadata and b.source_parent_ids == a.source_parent_ids
                and np.array_equal(b.knots, a.knots) and np.array_equal(b.control_points, a.control_points)):
            intact += 1
    return [intact, len(ids)]


def measure(net, scale):
    result = validate_canonical_integrity(net)
    result["g1_g2_anchors"] = sum(is_certified_structural_anchor(c) and c.ribbon.cole_grade in COLE_GRADES[:2]
                                  for c in net.curves.values())
    result["ring_carriers"] = len({c.carrier_id for c in net.curves.values() if c.role == "CANONICAL_COAXIAL_ARC"})
    result["closed_frames"] = len(_extract_planar_apertures_from_guides(net, scale))
    result["degree_3_canonical_t"] = sum(n.degree == 3 and n.kind == "JUNCTION_T"
                                         and all(is_certified_structural_anchor(net.curves[i]) for i, _ in n.incident)
                                         for n in net.nodes.values())
    return result


def compare_apertures(original, graded, p):
    """One-to-one spatial check of legacy sash frames against complete new loops."""
    def centers(net):
        frames = _extract_planar_apertures_from_guides(net, p)
        return np.array([f["n_w"]*f["w"] + .5*(f["u0"]+f["u1"])*f["e_u"]
                         + .5*(f["v0"]+f["v1"])*f["e_v"] for f in frames]).reshape(-1, 3)

    a, b = centers(original), centers(graded)
    distances = np.linalg.norm(a[:, None]-b[None, :], axis=2)/p
    rows, cols = linear_sum_assignment(np.minimum(distances, 4.))
    return {"legacy_frames": len(a), "closed_frames": len(b),
            "legacy_centers_matched_within_4p": int((distances[rows, cols] <= 4.).sum())}


def audit(scene, cache, device, *, destination=None):
    if Path(scene).name != scene or scene in ("", ".", ".."):
        raise ValueError("Expected one scene key.")
    root = ROOT / "outputs"
    dest = resolve_safe_path(destination or root / "h10_audit" / "phase_a" / scene)
    bundle, package, _ = _load_scene_and_base_network(scene, device, training_only=True)
    if bundle.eval_views:
        raise ValueError("Expected an empty evaluation split")
    p = bundle.median_pixel_scale
    for v in bundle.train_views:
        if not any((base / scene / f"{v.view_name}.npz").is_file()
                   for base in (cache, root / "cache_training_rgb_edges")):
            raise FileNotFoundError(f"Missing training edge cache for {v.view_name}")
    rgb = _load_cached_training_rgb_edges(cache, scene, bundle)
    ev = GPUViewFieldEvaluator(bundle.train_views, device=device)
    detail = GPUViewFieldEvaluator(rgb, device=device)
    source = _restore_annotated_network(package, bundle, ev, device)
    print(scene, "loaded", len(source.curves), flush=True)
    stage, stats = optimize_canonical_standard_shapes(
        source, bundle, ev, purified_shapes=True, generalized_shapes=destination is not None, detail_evaluator=detail, pre_g1_save_dir=dest / "pre_g1")
    stage.save_package(dest / "stage6", include_derived=False)
    print(scene, stats["canonical_audit"], flush=True)
    graded = CurveNetwork3D.load_package(dest / "pre_g1")
    SurfaceRibbonEstimator(bundle=bundle, evaluator=ev, device=device).annotate_network_ribbons(graded)
    decouple_static_vs_horizon_curves(graded, bundle, ev, device)
    classify_cole_line_categories(graded, bundle, ev, device, detail_evaluator=detail)
    optimize_g1_outer_boundaries(graded, bundle, ev, device)
    for optimize in (optimize_g2_structural_wireframe, optimize_g3_sculptural_curves, optimize_g4_g5_detail_tiers):
        optimize(graded, bundle, ev, device, detail_evaluator=detail)
    graded.save_package(dest / "cole", include_derived=False)
    return verify(scene, dest, package, p)


def verify(scene, dest, package, p):
    """Re-read all three stages so persistence is part of the comparison."""
    root = ROOT / "outputs"
    pre = CurveNetwork3D.load_package(dest / "pre_g1")
    stage = CurveNetwork3D.load_package(dest / "stage6")
    stats = stage.metadata["canonical_shape_optimization"]
    graded = CurveNetwork3D.load_package(dest / "cole")
    pruned, _ = prune_network_to_g1_g2_backbone(graded, p_med=p)
    drawable = drawable_backbone(pruned, SimpleNamespace(p_med=p, net=pruned, core_net_tree=None),
                                 ImageSpaceLineConfig())
    archive = root / f"personalized_npr_stage6_purified_{scene}"
    baseline = archive / "stage6_network_pre_g1"
    if not baseline.is_dir():
        baseline = archive / "stage6_network"
    old_pre = CurveNetwork3D.load_package(baseline)
    old_stats = CurveNetwork3D.load_package(archive / "stage6_network").metadata["canonical_shape_optimization"]
    old = CurveNetwork3D.load_package(root / f"cole_2008_graded_{scene}" / "graded_network")
    report = {
        "source": str(package.relative_to(ROOT)), "p_med": float(p), "training": stats["canonical_audit"],
        "before": {"package": baseline.name, "pre": measure(old_pre, p), "cole": measure(old, p),
                   "same_id_geometry": survival(old_pre, old), "fit": old_stats["guide_installation"],
                   "planar": old_stats["planar_rectangles_and_grids"]},
        "after": {"pre": measure(pre, p), "cole": measure(graded, p), "same_id_geometry": survival(pre, graded),
                  "stage6_survival": survival(pre, stage), "drawable_survival": survival(pre, drawable),
                  "fit": stats["guide_installation"], "planar": stats["planar_rectangles_and_grids"]},
    }
    before, after = report["before"], report["after"]
    after["frame_comparison"] = compare_apertures(old_pre, graded, p)
    # Old curves have neither fit modes nor displacement certificates.
    for tier in ("pre", "cole"):
        for key in ("deformed_count", "preserved_count", "deformed_ratio", "max_disp_p", "p95_disp_p"):
            before[tier].pop(key)
    before["backbone_survival"] = [before["cole"]["g1_g2_anchors"], before["pre"]["canonical_curves"]]
    for tier in (before, after):
        fit = tier["fit"]
        n = fit["installed_guides"]
        tier["fitted_rate"] = fit["observation_deformed_guides"]/n if n else None
    for c in pre.curves.values():
        if not is_certified_structural_anchor(c):
            continue
        for data in (stage, graded, drawable):
            other = data.curves[c.curve_id]
            if (other.canonical_fit_mode != "observation_fitted" or c.width_px != other.width_px
                    or c.opacity != other.opacity or other.canonical_subtype != c.canonical_subtype
                    or c.carrier_id != other.carrier_id
                    or not np.array_equal(c.ribbon.control_normals, other.ribbon.control_normals)):
                raise RuntimeError(f"Appearance or provenance changed for anchor {c.curve_id}")
    for tier in ("pre", "cole"):
        m = after[tier]
        if m["stale_family_ids"] or m["max_disp_p"] > 1. or m["p95_disp_p"] > .65:
            raise RuntimeError(f"Invalid family or fit certificate in {tier}")
    with _atomic_output(dest / "audit.json") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).encode())
    print(scene, report["after"], flush=True)
    for key in ("same_id_geometry", "stage6_survival", "drawable_survival"):
        actual, expected = report["after"][key]
        if actual != expected:
            raise RuntimeError(f"{key} lost {expected-actual} anchors")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--training-edge-cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cache = resolve_safe_path(args.training_edge_cache)
    reports = {name: audit(name, cache, torch.device(args.device)) for name in args.scenes}
    with _atomic_output(ROOT / "outputs" / "h10_audit" / "phase_a" / "summary.json") as tmp:
        tmp.write(json.dumps(reports, indent=2, allow_nan=False).encode())
