"""Six-species dual-axis clamping, held-out evaluation and reloaded pose audits."""

import argparse
import numpy as np
from plyfile import PlyData
from brep_unified.botanical_clamping import (
    build_botanical_dual_axis_clamped_cloud,
    refine_botanical_clamped_cloud_gpu,
    audit_botanical_dual_axis_cloud,
)
from brep_unified.botanical_line_assets import load_botanical_line_assets
from brep_unified.schema_and_io import ROOT, load_gaussian_ply, save_gaussian_ply
from brep_unified.unified_clamping import save_anchor_bundle, load_anchor_bundle, audit
from run_botanical_iter1_lines import SPECIES, inputs, asset_path
from run_unified_iter2_fusion import dump

OUT = ROOT / "outputs/botanical/iter2"
CACHE = ROOT / ".cache/botanical/iter2"


def paths(scene):
    return (
        OUT / "clamped_plys" / f"{scene}_botanical_v07_fixed.ply",
        OUT / "anchors" / f"{scene}_botanical_v07_anchors.npz",
    )


def train(scene):
    b, graph, _ = inputs(scene)
    lines = load_botanical_line_assets(asset_path(scene))
    c, anchors, stats = build_botanical_dual_axis_clamped_cloud(b.cloud, graph, lines, b.train_views)
    print(scene, "refining", flush=True)
    c, loss = refine_botanical_clamped_cloud_gpu(c, anchors, b.train_views)
    ply, anchor = paths(scene)
    a = anchors.anchors
    frozen = np.setdiff1d(np.arange(len(b.cloud.means)), a.indices[a.clamped | a.halo])
    source = b.source_ply
    rows = PlyData.read(source)["vertex"].data
    folded = "filter_3D" in rows.dtype.names
    if folded:
        source = save_gaussian_ply(CACHE / f"{scene}_stock.ply", b.cloud)
        rows = PlyData.read(source)["vertex"].data
    save_gaussian_ply(
        ply,
        c,
        frozen_source=source,
        frozen_rows=frozen,
        opacity_only_rows=a.indices[a.halo & ~a.clamped],
    )
    save_anchor_bundle(anchor, anchors)
    result = PlyData.read(ply)["vertex"].data
    identical = np.ones(len(rows), bool)
    for k in result.dtype.names:
        identical &= rows[k].view("u4") == result[k][: len(rows)].view("u4")
    assert identical[frozen].all()
    c, anchors = load_gaussian_ply(ply), load_anchor_bundle(anchor)
    violations = audit_botanical_dual_axis_cloud(c, anchors)
    assert not any(violations.values()) and audit(c, anchors) == 0
    sheet_ids = anchors.additional_constraints[0][0]
    leaves = np.isin(a.entity_id, [r["entity_id"] for r in lines.leaf_records])
    fringe = a.indices[leaves & a.halo]
    assert np.all(c.opacities[fringe] <= 0.14)
    stats.update(
        folded_input_filter=folded,
        identical_source_rows=int(identical.sum()),
        identical_source_pct=100 * float(identical.mean()),
        leaf_margin_bound_rows=int((leaves & a.curve_anchored_mask).sum()),
        center_bound_rows=int((leaves & a.edge_centerline).sum()),
        margin_rows=int(
            np.count_nonzero(
                leaves & a.curve_anchored_mask & (a.sigma_perp_raw > a.kappa_row * a.d_perp)
            )
        ),
        sheet_bound_rows=len(sheet_ids),
        stem_clamped=int((a.clamped & a.radial_mask).sum()),
        leaf_fringe=len(fringe),
        frozen_pct=100 * len(frozen) / len(rows),
        frozen=len(frozen),
        source_rows=len(rows),
        train=[v.view_name for v in b.train_views],
        violations=violations,
        loss=loss,
        raw_path=str(source),
    )
    dump(CACHE / f"{scene}_train.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("train", "evaluate", "report"))
    parser.add_argument("scenes", nargs="*")
    args = parser.parse_args()
    if set(args.scenes) - set(SPECIES):
        parser.error("Expected botanical roster members")
    CACHE.mkdir(parents=True, exist_ok=True)
    for phase in [args.phase] if args.phase else ["train", "evaluate", "report"]:
        if phase == "report":
            from botanical_iter2_evidence import report

            report()
            continue
        for scene in args.scenes or SPECIES:
            print(phase, scene, flush=True)
            if phase == "train":
                train(scene)
            else:
                from botanical_iter2_evidence import evaluate

                evaluate(scene)


if __name__ == "__main__":
    main()
