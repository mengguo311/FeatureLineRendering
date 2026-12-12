"""Fixed-configuration audit on previously unseen botanical reconstructions."""

import argparse
import cv2
import numpy as np
from brep_unified.schema_and_io import ROOT
from brep_unified.scene_loader import (
    RAW_BOTANICAL_SOURCES,
    load_scene_bundle,
    render_gaussian_cloud_gpu as render,
)
from brep_unified.botanical_zeroshot import (
    prepare_zeroshot_plant_bundle,
    run_zeroshot_botanical_full_pipeline,
)
from brep_unified.botanical_wind_audit import STYLES
from brep_unified.stem.geometry import limbs
from run_botanical_iter1_lines import anatomy
from run_opt_iter1_line_assets import optical
from run_unified_iter2_fusion import dump, quality, png
from iter2_evidence import (
    optical_targets,
    optical_camera,
    zoom_metrics,
    subset,
    target_boundary,
    gap_mask,
)

OUT = ROOT / "outputs/botanical/generalization"
SOURCES = dict(RAW_BOTANICAL_SOURCES, garden=None)
SHOW = dict(golden_pothos=None, green_pepper=STYLES[0], ruby_leaf=STYLES[1], lucky_bamboo=STYLES[2])


def audit(b, graph, stem, lines, cloud, stats, d):
    from generalization_figures import organ_panels

    view = b.eval_views[0]
    edge, _ = optical(lines.curves, b.eval_views)
    row = dict(
        source=str(b.source_ply),
        reference=b.reference_source,
        gaussians=len(b.cloud.means),
        train=[v.view_name for v in b.train_views],
        eval=[v.view_name for v in b.eval_views],
        stem_limbs=len(list(limbs(stem.model()))),
        stem_samples=len(stem.surface_ids),
        min_radius=float(stem.edge_radius.min()),
        anatomy=anatomy(lines, graph),
        edge=edge,
        clamping=stats,
        quality=[quality(render(cloud, v)[0], v.rgb) for v in b.eval_views],
        optical={},
    )
    organ_panels(view, lines, d)
    row["unrestricted_optical"] = optical_crops(b, graph, cloud, None)
    row["optical"] = optical_crops(b, graph, cloud, d, crown_up=stem.source_to_canonical_rotation[2])
    dump(d / "static.json", row)


def optical_crops(b, graph, cloud, d, crown_up=None):
    measured = {}
    for v in b.eval_views:
        try:
            targets = optical_targets(b.cloud, graph, v, crown_up=crown_up)
        except ValueError:
            continue
        for tag, spec in targets.items():
            if tag in measured:
                continue
            cam = optical_camera(v, *spec["center"])
            raw, alpha, depth = render(b.cloud, cam, return_depth=True)
            pair = [(raw, alpha), render(cloud, cam)]
            trim = target_boundary(
                subset(b.cloud, graph.entities[spec["entity"]].gaussian_indices), cam, depth
            )
            if not trim.any():
                continue
            scores = zoom_metrics(pair, True, trim)
            for label, (rgb, al), score in zip(("raw", "v07"), pair, scores):
                if d is not None:
                    png(d / f"{tag}_{label}.png", rgb)
                score["gaps"] = int(gap_mask(alpha, al).sum())
            delta = pair[1][1] - alpha
            if d is not None:
                png(
                    d / f"{tag}_delta.png",
                    1
                    - np.clip(abs(delta[..., None]) / 0.25, 0, 1)
                    * np.where(delta[..., None] < 0, [0.95, 0.4, 0.4], [0.1, 0.6, 0.95]),
                )
            measured[tag] = dict(spec, raw=scores[0], v07=scores[1])
        if len(measured) == 2:
            break
    return measured


def run(scene):
    path = SOURCES[scene]
    b = prepare_zeroshot_plant_bundle(path, scene) if path else load_scene_bundle(scene, 32, 5)
    print(scene, "bundle ready", len(b.stem_graph.edge_nodes), flush=True)
    run_zeroshot_botanical_full_pipeline(b, OUT, showcase=SHOW, on_static=audit)


def verify_generalization_release():
    """Check scene provenance, reload constraints and temporal aggregation in the release."""
    from hashlib import sha256
    from PIL import Image
    import json

    from brep_unified.schema_and_io import load_gaussian_ply
    from brep_unified.unified_clamping import load_anchor_bundle
    from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud
    from generalization_figures import artifact_paths
    from botanical_iter3_evidence import summarize

    rows = json.loads((OUT / "BOTANICAL_GENERALIZATION_REPORT.json").read_text())
    if set(rows) != set(SOURCES):
        raise ValueError("Incomplete botanical generalization roster")
    for name, r in rows.items():
        lines, ply, anchors = artifact_paths(OUT, name)
        for path in (lines, ply, anchors):
            if sha256(path.read_bytes()).hexdigest() != r["sha256"][path.name]:
                raise ValueError(f"Changed generalization artifact {path}")
        counts = audit_botanical_dual_axis_cloud(load_gaussian_ply(ply), load_anchor_bundle(anchors))
        if counts != r["clamping"]["violations"] or any(counts.values()):
            raise ValueError(f"Reloaded botanical constraint mismatch for {name}")
        if (
            set(r["train"]) & set(r["eval"])
            or len(r["eval"]) != 5
            or len(r["clamping"]["loss"]) != 80
            or r["cycles"]
            or r["min_radius"] <= 0
        ):
            raise ValueError(f"Invalid camera, refinement or topology record for {name}")
        anatomy = r["anatomy"]
        if (
            anatomy["petiole_junction_max_gap"] > 1e-9
            or anatomy["lateral_to_midrib_max_gap"] > 1e-9
            or anatomy["vein_margin_overshoot_pct"] != 0
        ):
            raise ValueError(f"Organ junction or containment error for {name}")
        if set(r["optical"]) != {"blade", "bark"} or any(
            crop["v07"]["gaps"] for crop in r["optical"].values()
        ):
            raise ValueError(f"Missing optical crop or transparent core gap for {name}")
        coupled = r["wind"]["coupled"]
        if (
            coupled["wind_frame_boundary_violations"]
            or coupled["petiole_stem_detachment_max"] > 1e-9
            or coupled["line_to_leaf_detachment_max"] >= 1e-6
            or coupled["basal_support_drift_max"] > 1e-9
            or coupled["fork_collar_gap_max"] > 1e-9
        ):
            raise ValueError(f"Coupled wind invariant failed for {name}")
        if summarize(r["frames"]) != r["wind"]:
            raise ValueError(f"Temporal summary mismatch for {name}")
    with Image.open(OUT / "gen_unseen_wind_and_npr_showcase.gif") as im:
        if im.n_frames != 24 or im.info["loop"] != 0:
            raise ValueError("Incomplete wind showcase")
    return dict(models=len(rows), physics_frames_per_rig=16, temporal_pairs_per_model=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SOURCES)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not args.report_only:
        for name in [args.scene] if args.scene else SOURCES:
            run(name)
    if not args.scene:
        from generalization_figures import report

        report(OUT, SOURCES, SHOW)
