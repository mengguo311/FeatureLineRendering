"""Sub-pixel EWA & CUDA RaDe-GS rendering, held-out view evaluation, and comparison plate generation."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from .horizon_decoupling import SurfaceCoupledHorizonRenderer
from .multimodal_data import MultiModalView
from .radegs_backend import GaussianRasterizer, RaDeGeometryBuffer
from .schema import CurveNetwork3D, resolve_safe_path
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator
from .stage4_carrier_ba import _make_raster_settings

EDGE_TOLERANCE_PX = 2.5
CHAMFER_CAP_PX = 15.0
DEFAULT_EWA_FLOOR = 0.12**2  # Exact 0.0144 sub-pixel floor from line-kernel-edge-growth-v05
DEFAULT_LIBJOINT_PATH = Path(
    "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_8build_joint_gs_v01/build/libjoint.so"
)
RegionMasks = Mapping[str, Mapping[str, np.ndarray]]
_EWA_LIB: ctypes.CDLL | None = None


def v05_hash_colors(ids: np.ndarray) -> np.ndarray:
    """Exact deterministic group color mapping from line-kernel-edge-growth-v05/common.py (UNKNOWN < 0 -> 0.68 gray)."""
    z = np.asarray(ids, dtype=np.int64)
    h = (z * 2654435761) % 4294967296
    c = np.stack([0.12 + 0.72 * ((h >> s) & 255) / 255.0 for s in (0, 8, 16)], axis=1)
    c[z < 0] = 0.68
    return c.astype(np.float64)


def _get_ewa_lib() -> ctypes.CDLL | None:
    global _EWA_LIB
    if _EWA_LIB is not None:
        return _EWA_LIB
    if not DEFAULT_LIBJOINT_PATH.is_file():
        return None
    safe_so = resolve_safe_path(DEFAULT_LIBJOINT_PATH)
    lib = ctypes.CDLL(str(safe_so))
    lib.ewa.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 10
    lib.ewa.restype = None
    _EWA_LIB = lib
    return _EWA_LIB


def render_ewa_subpixel(
    gs_bank: dict[str, np.ndarray],
    view: MultiModalView,
    bg_val: float = 1.0,
    floor: float = DEFAULT_EWA_FLOOR,
) -> np.ndarray:
    """Exact pinned EWA sub-pixel renderer (floor=0.0144) matching origin/line-kernel-edge-growth-v05."""
    h, w = int(view.height), int(view.width)
    means = np.asarray(gs_bank["means"], dtype=np.float64)
    if len(means) == 0:
        return np.full((h, w, 3), bg_val, dtype=np.float32)

    lib = _get_ewa_lib()
    assert lib is not None, "libjoint.so not available"

    cov = np.asarray(gs_bank["covariance"], dtype=np.float64)
    if cov.ndim == 2 and cov.shape[1] == 6:
        c3 = np.zeros((len(cov), 3, 3), dtype=np.float64)
        c3[:, 0, 0] = cov[:, 0]
        c3[:, 0, 1] = c3[:, 1, 0] = cov[:, 1]
        c3[:, 0, 2] = c3[:, 2, 0] = cov[:, 2]
        c3[:, 1, 1] = cov[:, 3]
        c3[:, 1, 2] = c3[:, 2, 1] = cov[:, 4]
        c3[:, 2, 2] = cov[:, 5]
        cov = c3

    E = np.asarray(view.w2c, dtype=np.float64)
    R = E[:3, :3]
    p = means @ R.T + E[:3, 3]
    z = p[:, 2]
    J = np.zeros((len(z), 2, 3), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([view.fx * p[:, 0] / z + view.cx, view.fy * p[:, 1] / z + view.cy], axis=1)
        tx = np.clip(p[:, 0] / z, -1.3 * w / (2.0 * view.fx), 1.3 * w / (2.0 * view.fx))
        ty = np.clip(p[:, 1] / z, -1.3 * h / (2.0 * view.fy), 1.3 * h / (2.0 * view.fy))
        J[:, 0, 0] = view.fx / z
        J[:, 1, 1] = view.fy / z
        J[:, 0, 2] = -view.fx * tx / z
        J[:, 1, 2] = -view.fy * ty / z
    A = J @ R
    S = A @ cov @ A.transpose(0, 2, 1)
    S[:, 0, 0] += floor
    S[:, 1, 1] += floor

    valid = (z > 0.2) & np.isfinite(z) & np.isfinite(uv).all(1) & np.isfinite(S).all((1, 2))
    n_val = int(valid.sum())
    if n_val == 0:
        return np.full((h, w, 3), bg_val, dtype=np.float32)

    opac = np.asarray(gs_bank["opacity"], dtype=np.float64).reshape(-1)
    cols = np.asarray(gs_bank["colors"], dtype=np.float64)
    bg = np.array([bg_val, bg_val, bg_val], dtype=np.float64)
    rgb_out = np.empty((h, w, 3), dtype=np.float64)
    al_out = np.empty((h, w), dtype=np.float64)
    md_out = np.empty((h, w), dtype=np.float64)
    ex_out = np.empty((h, w), dtype=np.float64)

    arr = [
        np.ascontiguousarray(x, dtype=np.float64)
        for x in (uv[valid], z[valid], S[valid], opac[valid], cols[valid], bg, rgb_out, al_out, md_out, ex_out)
    ]
    lib.ewa(n_val, h, w, *[x.ctypes.data for x in arr])
    return np.clip(arr[6], 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def render_gaussian_bank(
    gs_bank: dict[str, np.ndarray],
    view: MultiModalView,
    device: torch.device,
    bg_val: float = 1.0,
    prefer_subpixel_ewa: bool = True,
) -> np.ndarray:
    if len(gs_bank["means"]) == 0:
        return np.full((view.height, view.width, 3), bg_val, dtype=np.float32)

    if prefer_subpixel_ewa and _get_ewa_lib() is not None:
        return render_ewa_subpixel(gs_bank, view, bg_val=bg_val, floor=DEFAULT_EWA_FLOOR)

    settings = _make_raster_settings(view, device=device, bg_val=bg_val)
    means = torch.tensor(gs_bank["means"], dtype=torch.float32, device=device).contiguous()
    cov = gs_bank["covariance"]
    if cov.ndim == 3:
        cov = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    cov_t = torch.tensor(cov, dtype=torch.float32, device=device).contiguous()
    opac = torch.tensor(gs_bank["opacity"].reshape(-1, 1), dtype=torch.float32, device=device).contiguous()
    cols = torch.tensor(gs_bank["colors"], dtype=torch.float32, device=device).contiguous()
    means2d = torch.zeros_like(means)

    rast_out = GaussianRasterizer(settings)(
        means3D=means,
        means2D=means2d,
        opacities=opac,
        colors_precomp=cols,
        cov3D_precomp=cov_t,
    )
    img_t = rast_out[0]
    torch.cuda.synchronize(device)
    img = img_t.permute(1, 2, 0).cpu().numpy()
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def draw_vector_junctions_overlay(
    base_rgb: np.ndarray,
    net: CurveNetwork3D,
    view: MultiModalView,
    horizon_renderer: SurfaceCoupledHorizonRenderer | None = None,
    geom_buffer: RaDeGeometryBuffer | None = None,
) -> np.ndarray:
    """Draw explicit topological JunctionNodes (green=Corner, orange=T deg3, red=X deg>=4)."""
    canvas = (np.clip(base_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).copy()
    cand_nodes = [nd for nd in net.nodes.values() if nd.degree >= 2]
    if not cand_nodes:
        return canvas

    occ_mask = np.zeros(len(cand_nodes), dtype=bool)
    if horizon_renderer is not None and geom_buffer is not None:
        pts_nd = np.stack([nd.position for nd in cand_nodes], axis=0)
        occ_mask, _ = horizon_renderer.compute_point_occlusion_and_ndotv(pts_nd, view, geom_buffer)

    R = view.w2c[:3, :3]
    t = view.w2c[:3, 3]
    for idx_n, node in enumerate(cand_nodes):
        if occ_mask[idx_n]:
            continue
        xc = R @ node.position + t
        if xc[2] <= 0.2:
            continue
        u = int(round(view.fx * (xc[0] / xc[2]) + view.cx))
        v = int(round(view.fy * (xc[1] / xc[2]) + view.cy))
        if 0 <= u < view.width and 0 <= v < view.height:
            if node.degree >= 4:
                cv2.circle(canvas, (u, v), 3, (235, 20, 45), -1, lineType=cv2.LINE_AA)
            elif node.degree == 3:
                cv2.circle(canvas, (u, v), 2, (230, 95, 15), -1, lineType=cv2.LINE_AA)
            elif node.kind == "CORNER":
                cv2.circle(canvas, (u, v), 2, (20, 160, 45), -1, lineType=cv2.LINE_AA)
    return canvas


def score_projected_edges(
    prediction: np.ndarray,
    reference: np.ndarray,
    reference_distance: np.ndarray | None = None,
) -> dict[str, Any]:
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    pred_count = int(np.count_nonzero(prediction))
    ref_count = int(np.count_nonzero(reference))
    if pred_count and ref_count:
        if reference_distance is None:
            reference_distance = distance_transform_edt(~reference)
        pred_to_ref = reference_distance[prediction]
        ref_to_pred = distance_transform_edt(~prediction)[reference]
        precision = 100.0 * float(np.mean(pred_to_ref <= EDGE_TOLERANCE_PX))
        recall = 100.0 * float(np.mean(ref_to_pred <= EDGE_TOLERANCE_PX))
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-9 else 0.0
        chamfer = 0.5 * (
            float(np.minimum(pred_to_ref, CHAMFER_CAP_PX).mean())
            + float(np.minimum(ref_to_pred, CHAMFER_CAP_PX).mean())
        )
        status = "scored"
    elif pred_count or ref_count:
        precision = recall = f1 = 0.0
        chamfer = CHAMFER_CAP_PX
        status = "empty_prediction" if ref_count else "empty_reference"
    else:
        precision = recall = f1 = chamfer = None
        status = "both_empty"
    return {
        "prediction_edge_pixels": pred_count,
        "reference_edge_pixels": ref_count,
        "edge_status": status,
        "precision_2_5px_pct": precision,
        "recall_2_5px_pct": recall,
        "f1_2_5px_pct": f1,
        "bidirectional_chamfer_2d_px": chamfer,
    }


def _geometry_metrics(
    points: np.ndarray, evaluator: GPUViewFieldEvaluator | None, pixel_scale: float
) -> dict[str, float | int]:
    hull_bad_pct = fsv_bad_pct = 0.0
    if len(points):
        assert evaluator is not None
        q = evaluator.query_points(points, pixel_scale=pixel_scale)
        hull_bad_pct = 100.0 * float(np.mean(q["hull_viol_rate"] > 0.075))
        fsv_bad_pct = 100.0 * float(np.mean(q["free_space_viol"] > 0))
    return {
        "num_gaussians": len(points),
        "hull_violation_node_pct": hull_bad_pct,
        "free_space_violation_node_pct": fsv_bad_pct,
    }


def evaluate_line_bank_vs_views(
    gs_bank: dict[str, np.ndarray],
    views: list[MultiModalView],
    train_views_for_hull: list[MultiModalView],
    pixel_scale: float,
    device: torch.device,
    *,
    include_per_view: bool = False,
) -> dict[str, Any]:
    points = gs_bank["means"]
    evaluator = GPUViewFieldEvaluator(train_views_for_hull, device=device) if len(points) else None
    geometry = _geometry_metrics(points, evaluator, pixel_scale)
    per_view = []
    for v in views:
        rendered = render_gaussian_bank(gs_bank, v, device=device)
        prediction = (1.0 - rendered.mean(axis=2)) > 0.08
        background = v.outside_hull_dt > EDGE_TOLERANCE_PX
        per_view.append(
            {
                "view_name": v.view_name,
                "split": v.split,
                **geometry,
                **score_projected_edges(prediction, v.edge_mask, v.edge_dt),
                "bg_sky_leak_pixels": int(np.count_nonzero(prediction & background)),
            }
        )

    def mean(items: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
        return float(np.mean([it[key] for it in items])) if items else default

    scored = [it for it in per_view if it["edge_status"] != "both_empty"]
    summary: dict[str, Any] = {
        **geometry,
        "mean_bg_sky_leak_pixels": mean(per_view, "bg_sky_leak_pixels"),
        "precision_2_5px_pct": mean(scored, "precision_2_5px_pct"),
        "recall_2_5px_pct": mean(scored, "recall_2_5px_pct"),
        "f1_2_5px_pct": mean(scored, "f1_2_5px_pct"),
        "bidirectional_chamfer_2d_px": mean(scored, "bidirectional_chamfer_2d_px", default=99.0),
    }
    if include_per_view:
        summary["per_view"] = per_view
    return summary


def render_surface_coupled_network_view(
    base_gs: dict[str, np.ndarray],
    view: MultiModalView,
    horizon_renderer: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    color_mode: str = "ink",
    bg_val: float = 1.0,
    geom_buffer: RaDeGeometryBuffer | None = None,
    allowed_cole_categories: set[str] | frozenset[str] | None = None,
) -> tuple[np.ndarray, int]:
    """Render 3D curve network with RaDe-GS surface occlusion, horizon gating, dynamic horizons, and artist layer filtering."""
    geom = geom_buffer if geom_buffer is not None else horizon_renderer.render_geometry_buffer(view)
    static_vis_gs = horizon_renderer.filter_static_bank_for_view(base_gs, view, geom)
    img_static = render_gaussian_bank(static_vis_gs, view, device=device, bg_val=bg_val)
    # Exclude interior coaxial groove rings when computing silhouette coverage mask so orthogonal horizontal rings
    # never puncture holes in vertical smooth-surface silhouettes!
    cov_vis_gs = static_vis_gs
    if "primitive_id" in static_vis_gs and len(static_vis_gs["primitive_id"]) > 0 and hasattr(horizon_renderer, "net"):
        non_groove_ids = [
            cid
            for cid, c in horizon_renderer.net.curves.items()
            if not (c.role == "CANONICAL_COAXIAL_ARC" and (c.ribbon is None or c.ribbon.cole_category != "EXTERIOR_SILHOUETTE"))
        ]
        keep_cov = np.isin(static_vis_gs["primitive_id"], non_groove_ids)
        cov_vis_gs = {k: v[keep_cov] for k, v in static_vis_gs.items() if len(v) == len(keep_cov)}

    if color_mode == "ink" and cov_vis_gs is static_vis_gs:
        static_mask = (1.0 - img_static.mean(axis=2)) > 0.07
    else:
        ink_vis_gs = {**cov_vis_gs, "colors": np.zeros_like(cov_vis_gs["colors"])}
        img_ink_static = render_gaussian_bank(ink_vis_gs, view, device=device, bg_val=1.0)
        static_mask = (1.0 - img_ink_static.mean(axis=2)) > 0.07

    dyn_gs, dyn_prims = horizon_renderer.extract_dynamic_horizon_gaussians(
        view=view,
        geom=geom,
        static_covered_mask=static_mask,
        color_mode=color_mode,
        allowed_cole_categories=allowed_cole_categories,
    )
    if len(dyn_gs["means"]) == 0:
        return img_static, 0

    combined_gs = {
        k: np.concatenate([static_vis_gs[k], dyn_gs[k]], axis=0)
        for k in ("means", "covariance", "opacity", "colors")
    }
    return render_gaussian_bank(combined_gs, view, device=device, bg_val=bg_val), len(dyn_prims)


def evaluate_network_vs_views(
    net: CurveNetwork3D,
    views: list[MultiModalView],
    train_views_for_hull: list[MultiModalView],
    pixel_scale: float,
    device: torch.device,
    *,
    surface_ply_path: str | Path | None = None,
    include_per_view: bool = False,
    allowed_cole_categories: set[str] | frozenset[str] | None = None,
    min_cole_salience: float = 0.0,
    horizon_renderer: SurfaceCoupledHorizonRenderer | None = None,
) -> dict[str, Any]:
    base_gs = net.to_line_gaussians(
        color_mode="ink",
        use_ribbon_surflets=True,
        allowed_cole_categories=allowed_cole_categories,
        min_cole_salience=min_cole_salience,
    )
    if surface_ply_path is None or not Path(surface_ply_path).is_file():
        return evaluate_line_bank_vs_views(
            base_gs, views, train_views_for_hull, pixel_scale, device, include_per_view=include_per_view
        )

    points = base_gs["means"]
    evaluator = GPUViewFieldEvaluator(train_views_for_hull, device=device) if len(points) else None
    geometry = _geometry_metrics(points, evaluator, pixel_scale)
    hor_renderer = (
        horizon_renderer
        if horizon_renderer is not None
        else SurfaceCoupledHorizonRenderer(
            surface_ply_path=surface_ply_path,
            net=net,
            train_views_for_orientation=train_views_for_hull,
            device=device,
        )
    )

    per_view = []
    for v in views:
        rendered, n_dyn = render_surface_coupled_network_view(
            base_gs,
            v,
            hor_renderer,
            device=device,
            color_mode="ink",
            bg_val=1.0,
            allowed_cole_categories=allowed_cole_categories,
        )
        prediction = (1.0 - rendered.mean(axis=2)) > 0.08
        background = v.outside_hull_dt > EDGE_TOLERANCE_PX
        per_view.append(
            {
                "view_name": v.view_name,
                "split": v.split,
                "dynamic_horizon_primitives": n_dyn,
                **geometry,
                **score_projected_edges(prediction, v.edge_mask, v.edge_dt),
                "bg_sky_leak_pixels": int(np.count_nonzero(prediction & background)),
            }
        )

    def mean(items: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
        return float(np.mean([it[key] for it in items])) if items else default

    scored = [it for it in per_view if it["edge_status"] != "both_empty"]
    summary: dict[str, Any] = {
        **geometry,
        "mean_dynamic_horizon_primitives": round(mean(per_view, "dynamic_horizon_primitives"), 2),
        "mean_bg_sky_leak_pixels": mean(per_view, "bg_sky_leak_pixels"),
        "precision_2_5px_pct": mean(scored, "precision_2_5px_pct"),
        "recall_2_5px_pct": mean(scored, "recall_2_5px_pct"),
        "f1_2_5px_pct": mean(scored, "f1_2_5px_pct"),
        "bidirectional_chamfer_2d_px": mean(scored, "bidirectional_chamfer_2d_px", default=99.0),
    }
    if include_per_view:
        summary["per_view"] = per_view
    return summary


def save_universal_comparison_panel(
    out_path: str | Path,
    view: MultiModalView,
    raw_gs: dict[str, np.ndarray],
    v05_gs: dict[str, np.ndarray] | None,
    net: CurveNetwork3D,
    device: torch.device,
    raw_label: str,
    v05_label: str = "v05 Assigned Ink",
    horizon_renderer: SurfaceCoupledHorizonRenderer | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """Save 5-panel comparison including static-only vs RaDe-GS + Method 2 dynamic horizon rendering."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    ink_gs = net.to_line_gaussians(color_mode="ink", use_ribbon_surflets=True)
    prim_gs = net.to_line_gaussians(color_mode="primitive", use_ribbon_surflets=True)
    sm = net.summary_stats()

    if horizon_renderer is not None:
        v05_panel_gs = v05_gs if v05_gs is not None else raw_gs
        v05_u8 = (render_gaussian_bank(v05_panel_gs, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
        static_xray_u8 = (render_gaussian_bank(ink_gs, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
        geom_buf = horizon_renderer.render_geometry_buffer(view)
        m2_ink_f, n_dyn = render_surface_coupled_network_view(
            ink_gs, view, horizon_renderer, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_buf
        )
        m2_prim_f, _ = render_surface_coupled_network_view(
            prim_gs, view, horizon_renderer, device=device, color_mode="primitive", bg_val=1.0, geom_buffer=geom_buf
        )
        m2_ink_u8 = (m2_ink_f * 255.0 + 0.5).astype(np.uint8)
        m2_prim_u8 = draw_vector_junctions_overlay(
            m2_prim_f, net, view, horizon_renderer=horizon_renderer, geom_buffer=geom_buf
        )
        n_hor = sm.get("view_mode_counts", {}).get("HORIZON_CONTOUR", 0)
        panels = [rgb_u8, v05_u8, static_xray_u8, m2_ink_u8, m2_prim_u8]
        titles = [
            f"{net.scene_name} {view.view_name} ({view.split.upper()})",
            v05_label if v05_gs is not None else raw_label,
            f"Before Decoupling (Static X-Ray, {sm['num_curves']} edges)",
            f"RaDe-GS + Method 2 (-{n_hor} baked, +{n_dyn} dyn)",
            f"Static Carriers + RaDe Horizon (T={sm['node_degrees']['deg3_t']}, X={sm['node_degrees']['deg4plus_x']})",
        ]
    else:
        raw_u8 = (render_gaussian_bank(raw_gs, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
        ink_u8 = (render_gaussian_bank(ink_gs, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
        prim_u8 = draw_vector_junctions_overlay(render_gaussian_bank(prim_gs, view, device=device, bg_val=1.0), net, view)
        panels = [rgb_u8, raw_u8]
        titles = [f"{net.scene_name} {view.view_name} ({view.split.upper()})", raw_label]
        if v05_gs is not None:
            v05_u8 = (render_gaussian_bank(v05_gs, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
            panels.append(v05_u8)
            titles.append(v05_label)
        panels.extend([ink_u8, prim_u8])
        titles.extend(
            [
                f"Universal Ink ({sm['num_unique_carriers']} carriers / {sm['num_curves']} edges)",
                f"Carriers + Nodes (T={sm['node_degrees']['deg3_t']}, X={sm['node_degrees']['deg4plus_x']})",
            ]
        )

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (380, 380), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h = 34
    grid = Image.new("RGB", (pw * len(panels), ph + header_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 8, 9), title, fill=(20, 20, 25))
    grid.save(dest)
    return dest
