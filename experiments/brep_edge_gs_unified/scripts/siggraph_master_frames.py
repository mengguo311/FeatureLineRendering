"""Transport refined split kernels through M3, audit the posed supports, render on CUDA."""

from dataclasses import replace
import sys
import numpy as np
import cv2
from PIL import Image
from run_siggraph_noncircular_eval import (
    OUT,
    rank1,
    rank2,
    bc,
    blender,
    synthetic_cameras,
    load_gaussian_ply,
    render_gaussian_cloud_gpu,
    disjoint,
    read,
)
from brep_unified import botanical_npr as npr
from brep_unified.botanical_zeroshot import _orbit_views, growth_axis

PANELS = ["ficus", "cotton_rose", "golden_pothos", "rubber_tree"]
TICKS = [i for i in range(144) if i % 2 == 0 or i % 3 == 0]


def view_for(scene):
    if scene == "ficus":
        key = "test_r_24"
        v = blender(key, synthetic_cameras(scene, "test")[key], "test")
    else:
        raw = load_gaussian_ply(rank1.OUT / scene / "source.ply")
        v = _orbit_views(raw, growth_axis(raw), [(19, 14)], "heldout", 800)[0]
    disjoint(read(OUT / scene / "train.json"), [v])
    return v


def render(cloud, view, background=None):
    return Image.fromarray(
        np.uint8(render_gaussian_cloud_gpu(cloud, view, background)[0] * 255 + 0.5)
    )


def magnify(view, center):
    x, y = rank1.screen(center[None], view)[0]
    return replace(
        view,
        width=400,
        height=400,
        fx=16 * view.fx,
        fy=16 * view.fy,
        cx=199.5 + 16 * (view.cx - x),
        cy=199.5 + 16 * (view.cy - y),
    )


def select(lines, v):
    def area(r):
        p = lines.curves[r["margin_curve_id"]].points_3d
        return abs(cv2.contourArea(rank1.screen(p, v).astype("f")))

    return max(range(len(lines.leaf_records)), key=lambda k: area(lines.leaf_records[k]))


def transport(rig, pose, rest, parents, peak):
    # All children use their own rest offset and the derivative at their parent.
    source = parents
    jet = pose.jacobian[source]
    c = bc.subset(rest, slice(None))
    offset = c.means - rig.cloud.means[source]
    offset[rig.tree.weld_ids] = 0
    c.means[:] = pose.cloud.means[source] + bc._mv(jet, offset)
    ids = np.arange(len(source))
    bc._store(c, ids, jet @ bc._factor(rest, ids))
    stem = pose.bundle.stem_anchors
    idx = stem.ids
    # Keep the newly reprojected posed tube factors, with trained appearance.
    for name in ("scales", "quats_wxyz", "cov6", "surfel_normals"):
        getattr(c, name)[idx] = getattr(pose.cloud, name)[idx]
    atlas = bc.blade_charts(
        pose.cloud,
        pose.graph,
        pose.bundle,
        pose.lines,
        rest=(rig.cloud, rig.lines),
        jacobian=pose.jacobian,
    )
    charts = [rank1.append_children(ch, parents, len(rig.cloud.means)) for ch in atlas]
    stats, rows, ratios = bc.audit_boundaries(c, charts, stem, return_failures=True)
    if stats["exterior_centers"]:
        for ch in charts:
            ids, inside, *_ = bc.measure_blade(c, ch)
            c.opacities[ids[~inside]] = 1e-12
    # Mahalanobis radius scales inversely with uniform scale. A small
    # inward guard also covers the normalized transported sheet plane.
    c.scales[rows] *= 0.995 * ratios[:, None]
    bc.refresh(c, rows)
    if peak:
        c, stats, _, _ = bc.reload_certificate(peak, c, charts, stem)
    elif len(rows) or stats["exterior_centers"]:
        stats = bc.audit_boundaries(c, charts, stem)
    if (
        stats["exterior_centers"]
        or stats["stem_tube_positive_clearance"]["violations"]
        or any(
            stats["all_active"][k]["violations"]
            for k in ["whole_margin_2d", "whole_margin_3d", "sheet_thinness"]
        )
    ):
        raise ValueError("Posed certificate failed")
    surface = rig.tree.surface
    tears = rank2.contact.strain(surface, c.means)[surface.groups["permanent"]]
    return (
        c,
        charts,
        dict(
            audit=stats,
            max_tear=tears.max(),
            over3=int((tears > 3).sum()),
            **rank2.contact.attachment_gaps(rig.tree, c.means),
        ),
    )


def worker(scene, start, stride):
    d = OUT / scene
    folder = d / "frames"
    folder.mkdir(exist_ok=True)
    rig = rank2.wind.build_botanical_wind_rig(*rank2.assets(scene), mechanics="M3")
    rest = load_gaussian_ply(d / ("interior.ply" if scene == "ficus" else "refined.ply"))
    with np.load(rank1.OUT / scene / "rest/parents.npz", allow_pickle=False) as f:
        parents = f["parents"]
    v = view_for(scene)
    k = select(rig.lines, v)
    peak = max(rank2.PHASES, key=lambda p: rig.air.sample(rig.air.center[None], p)[0][0])
    for tick in ([-1] if not start else []) + TICKS[start::stride]:
        name = "peak" if tick < 0 else f"{tick:03}"
        phase = peak if tick < 0 else tick * np.pi / 72
        pose = rank2.wind.step_botanical_aeroelastic_wind(rig, phase, diagnostics=False)
        c, charts, report = transport(
            rig, pose, rest, parents, d / "peak.ply" if tick < 0 else None
        )
        report.update(phase=phase, leaf=k, view=v.view_name)
        render(c, v).save(folder / f"{name}.png")
        if scene in PANELS[:2]:
            ch = charts[k]
            target = pose.lines.leaf_records[k]["apex_3d"]
            tip = ch.rim[np.argmin(rank2.norm(ch.rim - target))]
            report["tip"] = rank1.screen(tip[None], v)[0]
            render(bc.subset(c, ch.ids), magnify(v, tip)).save(folder / f"{name}_tip.png")
        if scene == "rubber_tree" or (scene == "ficus" and tick < 0):
            for style in [
                "gongbi_botanical_ink",
                (
                    "herbarium_scientific_plate"
                    if scene == "rubber_tree"
                    else "sumi_e_botanical_minimal"
                ),
            ]:
                art = npr.stylize_botanical_cloud_npr(
                    c, pose.graph, pose.bundle, pose.lines, style, view=v
                )
                render(art, v, npr.BOTANICAL_NPR_PRESETS[style].background).save(
                    folder / f"{name}_{style}.png"
                )
        rank2.dump(folder / f"{name}.json", report)
        print(scene, name, report["max_tear"], flush=True)
        if scene not in PANELS:
            break


if __name__ == "__main__":
    worker(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
