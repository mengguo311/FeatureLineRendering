"""Train role-differentiated SH3 Gaussians and evaluate the reloaded PLYs."""

import argparse
import json
import numpy as np
from plyfile import PlyData
from brep_unified import BRepConfig, perceive_brep_entities, save_brep_graph
from brep_unified.line_asset_refiner import load_line_assets
from brep_unified.scene_loader import load_scene_bundle
from brep_unified.schema_and_io import ROOT, save_gaussian_ply, load_gaussian_ply
from brep_unified.unified_clamping import (
    ClampConfig,
    build_clamped_edge_anchored_cloud,
    refine_clamped_cloud_gpu,
    spread,
    certify_ply_constraints,
    save_anchor_bundle,
    load_anchor_bundle,
    row_kappa,
)
from run_unified_iter2_fusion import dump

SCENES = "scan24 drums chair scan65 ficus brassica cotton_rose rubber_tree".split()
OUT = ROOT / "outputs/line_opt/iter3"
CACHE = ROOT / ".cache/line_opt_iter3"
CFG = ClampConfig(steps=80, role_differentiated=True)


def paths(scene):
    return (
        OUT / "clamped_plys" / f"{scene}_v06_brep_fixed.ply",
        OUT / "anchors" / f"{scene}_v06_anchors.npz",
        CACHE / f"{scene}.graph.npz",
    )


def build(scene):
    b = load_scene_bundle(scene, 3, 0, original_train_rgb=True)
    curves, junctions, _ = load_line_assets(OUT.parent / "iter1/assets" / f"{scene}_v06_lines.npz")
    g = perceive_brep_entities(
        b.cloud, curves, b.v05_network, b.train_views, BRepConfig(), b.stem_graph, junctions_3d=junctions
    )
    _, anchor, graph = paths(scene)
    save_brep_graph(graph, g)
    c, a, m = build_clamped_edge_anchored_cloud(b.cloud, g, CFG)
    save_anchor_bundle(anchor, a)
    # Internal pretraining checkpoint retains unpacked parameters without another PLY quantization.
    np.savez(CACHE / f"{scene}.initial.npz", **vars(c))
    dump(
        CACHE / f"{scene}.build.json",
        dict(clamping=m, perception_train=[v.view_name for v in b.train_views]),
    )


def train(scene):
    from brep_unified.schema_and_io import GaussianCloud

    b = load_scene_bundle(scene, 10000, 0, original_train_rgb=True)
    ply, anchor, _ = paths(scene)
    a = load_anchor_bundle(anchor)
    with np.load(CACHE / f"{scene}.initial.npz", allow_pickle=False) as data:
        c = GaussianCloud(**dict(data))
    c, loss = refine_clamped_cloud_gpu(
        c,
        a,
        b.train_views,
        CFG,
        has_silhouette=bool(b.train_views[0].bg_val and (b.train_views[0].alpha < 0.5).any()),
    )
    certify_ply_constraints(c, a)
    rows = a.anchors
    frozen = np.setdiff1d(np.arange(len(b.cloud.means)), rows.indices[rows.clamped | rows.halo])
    source = b.source_ply
    source_rows = PlyData.read(source)["vertex"].data
    filtered = "filter_3D" in source_rows.dtype.names
    if filtered:
        # Fold upstream scale/opacity filtering into the stock SH3 representation once.
        source = save_gaussian_ply(CACHE / f"{scene}.stock.ply", b.cloud)
        source_rows = PlyData.read(source)["vertex"].data
    save_gaussian_ply(
        ply,
        c,
        frozen_source=source,
        frozen_rows=frozen,
        opacity_only_rows=rows.indices[rows.halo & ~rows.clamped],
    )
    saved = PlyData.read(ply)["vertex"].data
    assert all(
        np.array_equal(saved[k][frozen].view("u4"), source_rows[k][frozen].view("u4"))
        for k in saved.dtype.names
    )
    c = load_gaussian_ply(ply)
    counts = strict_counts(c, a)
    assert not any(counts.values())
    record = json.loads((CACHE / f"{scene}.build.json").read_text())
    record.update(
        train=[v.view_name for v in b.train_views],
        source_ply=str(b.source_ply),
        folded_input_filter=filtered,
        loss=loss,
        frozen=int(len(frozen)),
        source_rows=len(source_rows),
        frozen_pct=100 * len(frozen) / len(source_rows),
        violations=counts,
        rim=int((rows.clamped & rows.open_rim).sum()),
        stem=int((rows.clamped & rows.radial_mask).sum()),
        crease=int((rows.clamped & ~rows.radial_mask & ~rows.open_rim).sum()),
    )
    dump(CACHE / f"{scene}.train.json", record)


def strict_counts(c, a):
    rows = a.anchors
    counts = {}
    for name, mask in (("curve", rows.curve_anchored_mask), ("stem", rows.radial_mask)):
        sigma = spread(c, rows.indices[mask], rows.inward_normal_3d[mask])
        cap = row_kappa(a, mask) * rows.d_perp[mask]
        valid = np.isfinite(sigma) & np.isfinite(cap) & (sigma <= cap)
        counts[name] = int(np.count_nonzero(~valid))
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["build", "train", "evaluate", "report"])
    p.add_argument("scenes", nargs="*")
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True)
    for phase in [args.phase] if args.phase else ["build", "train", "evaluate", "report"]:
        if phase == "report":
            from iter3_evidence import report

            report()
            continue
        for scene in args.scenes or SCENES:
            print(scene, phase, flush=True)
            if phase == "evaluate":
                from iter3_evidence import evaluate

                evaluate(scene)
            else:
                dict(build=build, train=train)[phase](scene)


if __name__ == "__main__":
    main()
