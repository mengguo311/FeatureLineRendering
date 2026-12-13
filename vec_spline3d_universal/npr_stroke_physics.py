"""3D object-space stroke chaining, surfel cavity AO & dual-side SH0 albedo cues,
carrier-wise 1D hysteresis visibility, and 8-D view-coupled NPR stroke physics.

Strict zero-leakage invariant: only 3D `CurveNetwork3D`, 3D `.ply` surfels, and
camera pose/intrinsics (`w2c, fx, fy, cx, cy, width, height`) are ever read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from plyfile import PlyData
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .horizon_decoupling import SurfaceCoupledHorizonRenderer
from .image_space_line_layer import ImageSpaceStroke2D, ImageSpaceLineLayerResult
from .image_space_selection import SpanOrigin
from .multimodal_data import MultiModalView
from .surface_paint_plan import SurfaceTemporalLock, SurfacePaintPlan, build_surface_paint_plan, surface_lighting
from .calligraphy_brush import brush_pass, ribbon_span
from .soft_ink_vectorizer import vectorize_soft_detail_ink
from .npr_style_spec import LevelStrokeRule, PersonalizedNPRStyleSpec
from .radegs_backend import RaDeGeometryBuffer
from . render_eval import render_gaussian_bank
from .schema import COLE_CATEGORIES, CurveNetwork3D, ParametricCurvePrimitive, resolve_safe_path

SH_C0 = 0.28209479177387814

# Priority order when picking dominant canonical role along a merged chain
ROLE_PRIORITY: dict[str, int] = {
    "CANONICAL_WINDOW_MUNTIN": 5,
    "CANONICAL_RECTANGLE_EDGE": 4,
    "CANONICAL_COAXIAL_ARC": 4,
    "CANONICAL_CIRCLE_ARC": 4,
    "CLOSED_CIRCLE_ARC": 3,
    "PRIMARY": 1,
}


@dataclass
class StrokeChain3D:
    """Maximal C1-continuous 3D stroke chain assembled across SMOOTH_CONTINUATION nodes."""

    chain_id: int
    curve_ids: list[int]
    directions: list[int]
    is_closed_loop: bool
    cole_category: str
    cole_salience: float
    role: str
    view_mode: str
    grazing_sigma: float
    dihedral_deg: float
    depth_jump_rel: float
    photometric_stationarity: float
    start_node_kind: str
    end_node_kind: str
    pts_3d: np.ndarray          # (N, 3)
    tangents_3d: np.ndarray     # (N, 3)
    binormals_3d: np.ndarray    # (N, 3)
    normals_3d: np.ndarray      # (N, 3)
    arc_s: np.ndarray           # (N,) cumulative 3D world arc-length
    total_length: float
    phase_seed: float
    ink_weight: float = 1.0
    detail_subrole: str = ""


NPRStrokeChain = StrokeChain3D


@dataclass
class NetworkSurfaceCues:
    """Precomputed view-invariant 3D surface cues aligned with `chains`."""

    p_med: float
    gravity_up: np.ndarray                   # (3,) unit world upward vector
    chain_cavity_ao: list[np.ndarray]        # per-chain (N,) in [0, 1]
    chain_darker_albedo: list[np.ndarray]    # per-chain (N, 3) SH0 RGB in [0, 1]
    chain_brighter_lum: list[np.ndarray]     # per-chain (N,) SH0 luminance in [0, 1]
    chain_albedo_step: list[np.ndarray]      # per-chain (N,) cross-curve luminance delta


@dataclass
class VisibleStrokeRibbon:
    """Contiguous visible 2D variable-width ribbon span ready for raster or SVG rendering."""

    chain_id: int
    cole_category: str
    role: str
    layer_tag: str              # e.g. "C1_EXTERIOR_SILHOUETTE", "XRAY_CANONICAL", "C6_GLINT"
    uv: np.ndarray              # (M, 2) screen coordinates in view pixel space
    width_px: np.ndarray        # (M,) full stroke width in pixels
    rgb: np.ndarray             # (M, 3) float64 RGB in [0, 1]
    alpha: np.ndarray           # (M,) float64 opacity in [0, 1]
    depth: np.ndarray           # (M,) camera-space depth z
    halo_width_px: float = 0.0
    is_closed: bool = False
    view_silhouette: bool = False
    rasterize: bool = True
    origin: SpanOrigin | None = None
    snapped_3d_endpoints: tuple[bool, bool] = (False, False)
    soft_ink_gain: np.ndarray | None = None
    physical_kind: str = ""
    boundary_role: str = ""
    measured_width_px: np.ndarray | None = None
    surface_sign: float = 0.
    body_thickness_px: np.ndarray | None = None  # C1 samples before outward displacement
    valley_load: np.ndarray | None = None
    halo_paths: list[str] | None = field(default=None, init=False, repr=False)

    @property
    def artistic_width_px(self):
        return self.width_px

    @property
    def raster_alpha(self) -> np.ndarray:
        return self.alpha if self.soft_ink_gain is None else self.alpha * self.soft_ink_gain


@dataclass
class StippleDot2D:
    """3D-arc-length-locked stipple dot projected to 2D screen space."""

    chain_id: int
    cole_category: str
    uv: tuple[float, float]
    radius_px: float
    rgb: tuple[float, float, float]
    alpha: float
    depth: float


@dataclass
class ViewStrokePlan:
    """Complete view-evaluated multi-level stroke plan for rasterization and SVG export."""

    scene_name: str
    view_name: str
    style_name: str
    width: int
    height: int
    xray_ribbons: list[VisibleStrokeRibbon] = field(default_factory=list)
    ribbons_by_category: dict[str, list[VisibleStrokeRibbon]] = field(default_factory=dict)
    halo_ribbons: list[VisibleStrokeRibbon] = field(default_factory=list)
    glint_ribbons: list[VisibleStrokeRibbon] = field(default_factory=list)
    stipple_dots: list[StippleDot2D] = field(default_factory=list)
    view_promoted_chain_count: int = 0
    mean_view_promotion_weight: float = 0.0
    image_space_ribbon_count: int = 0
    soft_detail_ink: np.ndarray | None = None
    soft_detail_depth: np.ndarray | None = None
    soft_detail_dark_rgb: np.ndarray | None = None
    soft_detail_style_rgb: tuple[float, float, float] = (.14, .14, .16)
    soft_detail_opacity: float = 0.
    soft_detail_paper_tint: bool = False
    soft_detail_ribbons: list[VisibleStrokeRibbon] = field(default_factory=list)
    supersample: int = 3
    pixel_scale: float = 0.
    h11_detail_mode: bool = False
    paper_rgb: tuple[float, float, float] = (1., 1., 1.)
    expressive_mode: bool = False
    exact_vector_width: bool = False
    blueprint_grid: bool = False
    vector_strict: bool = False
    surface_paint_plan: SurfacePaintPlan | None = None
    long_stroke_width_ratios: list[float] = field(default_factory=list)
    overstroke_count: int = 0

    @property
    def vector_only(self):
        return self.vector_strict or self.h11_detail_mode or self.expressive_mode or self.exact_vector_width


def _deterministic_phase(chain_id: int, pts: np.ndarray) -> float:
    c = np.mean(pts, axis=0) if len(pts) > 0 else np.zeros(3)
    h = (
        int(chain_id) * 73856093
        ^ int(round(float(c[0]) * 1000.0)) * 19349663
        ^ int(round(float(c[1]) * 1000.0)) * 83492791
        ^ int(round(float(c[2]) * 1000.0)) * 49979687
    ) & 0x7FFFFFFF
    return float(h % 9973) / 100.0


def _bandlimited_1d_noise(x: np.ndarray, seed: float) -> np.ndarray:
    """Smooth C1 deterministic 1D value noise in [-1, 1] with zero grid bias."""
    u = np.asarray(x, dtype=np.float64) + float(seed)
    i0 = np.floor(u).astype(np.int64)
    f = u - np.floor(u)
    # Quintic smoothstep 6f^5 - 15f^4 + 10f^3
    s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)

    def _hash_i64(k: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            z = k.astype(np.uint64) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        return (z.astype(np.float64) / float(0xFFFFFFFFFFFFFFFF)) * 2.0 - 1.0

    v0 = _hash_i64(i0)
    v1 = _hash_i64(i0 + 1)
    return (1.0 - s) * v0 + s * v1


def _self_similar_paper_modulation(
    s_norm: np.ndarray,
    z_cam: np.ndarray,
    z_ref: float,
    phase_seed: float,
    dry_brush_strength: float,
) -> np.ndarray:
    """Self-similar 3D arc-length paper/bristle modulation with zero shower-door swimming."""
    if dry_brush_strength <= 1e-4 or len(s_norm) == 0:
        return np.ones_like(s_norm, dtype=np.float64)

    oct_f = np.clip(np.log2(np.maximum(z_cam, 0.12) / max(z_ref, 0.12)), -3.0, 3.0)
    oct_lo = np.floor(oct_f)
    frac = oct_f - oct_lo

    freq_lo = 0.24 / np.power(2.0, oct_lo)
    freq_hi = 0.24 / np.power(2.0, oct_lo + 1.0)

    n_lo = 0.65 * _bandlimited_1d_noise(s_norm * freq_lo, phase_seed) + 0.35 * _bandlimited_1d_noise(
        s_norm * (2.3 * freq_lo), phase_seed + 17.3
    )
    n_hi = 0.65 * _bandlimited_1d_noise(s_norm * freq_hi, phase_seed) + 0.35 * _bandlimited_1d_noise(
        s_norm * (2.3 * freq_hi), phase_seed + 17.3
    )
    grain = 0.5 + 0.5 * ((1.0 - frac) * n_lo + frac * n_hi)
    # Dry-brush bristle breakup: high strength carves crisp paper-tooth gaps
    mod = np.clip(1.0 - dry_brush_strength * (1.0 - grain) * 1.25, 0.12, 1.0)
    return mod


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _build_single_chain(
    chain_id: int,
    net: CurveNetwork3D,
    ordered_cids: list[int],
    ordered_dirs: list[int],
    is_closed: bool,
    p_med: float,
    sample_step_p: float,
    ink_weights: dict[str, float],
) -> StrokeChain3D:
    pts_list: list[np.ndarray] = []
    tan_list: list[np.ndarray] = []
    bin_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []

    lengths: list[float] = []
    subrole_weights: dict[str, float] = {}
    cat_weights: dict[str, float] = {}
    best_role = "PRIMARY"
    best_role_prio = -1
    sal_acc = 0.0
    dih_acc = 0.0
    djump_acc = 0.0
    stat_acc = 0.0
    gsig_acc = 0.0
    hor_len = 0.0
    tot_len_w = 0.0
    ink_acc = 0.0

    step_world = max(sample_step_p * p_med, 1e-5)

    for k_idx, (cid, d_sign) in enumerate(zip(ordered_cids, ordered_dirs)):
        c = net.curves[cid]
        c_len = max(c.arc_length(num_samples=32), 1e-6)
        lengths.append(c_len)
        tot_len_w += c_len
        if ink_weights:
            weight = ink_weights.get(str(cid), 1.)
            if not isinstance(weight, (int, float)) or not 0. < weight <= 1.:
                weight = 1.
            ink_acc += c_len * weight

        c_cat = c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE"
        subrole = c.ribbon.detail_subrole if c.ribbon else ""
        subrole_weights[subrole] = subrole_weights.get(subrole, 0.0) + c_len
        cat_weights[c_cat] = cat_weights.get(c_cat, 0.0) + c_len
        r_prio = ROLE_PRIORITY.get(c.role, 2 if c.role.startswith("CANONICAL_") else 0)
        if r_prio > best_role_prio:
            best_role_prio = r_prio
            best_role = c.role

        if c.ribbon is not None:
            sal_acc += c_len * float(c.ribbon.cole_salience)
            dih_acc += c_len * max(float(c.ribbon.planar_dihedral_deg), float(c.ribbon.dihedral_deg))
            djump_acc += c_len * float(c.ribbon.depth_jump_rel)
            stat_acc += c_len * float(c.ribbon.photometric_stationarity)
            gsig_acc += c_len * float(c.ribbon.grazing_sigma)
            if c.ribbon.view_mode == "HORIZON_CONTOUR":
                hor_len += c_len
        else:
            sal_acc += c_len * 0.75
            stat_acc += c_len * 1.0
            gsig_acc += c_len * 0.30

        n_s = max(8, min(140, int(np.ceil(c_len / step_world)) + 1))
        _, pts_c, tan_c, bin_c, nrm_c = c.evaluate_darboux_frame(num_samples=n_s)
        if d_sign < 0:
            pts_c = pts_c[::-1].copy()
            tan_c = -tan_c[::-1].copy()
            bin_c = -bin_c[::-1].copy()
            nrm_c = nrm_c[::-1].copy()

        if k_idx > 0:
            pts_c = pts_c[1:]
            tan_c = tan_c[1:]
            bin_c = bin_c[1:]
            nrm_c = nrm_c[1:]

        pts_list.append(pts_c)
        tan_list.append(tan_c)
        bin_list.append(bin_c)
        nrm_list.append(nrm_c)

    pts_all = np.concatenate(pts_list, axis=0)
    tan_all = np.concatenate(tan_list, axis=0)
    bin_all = np.concatenate(bin_list, axis=0)
    nrm_all = np.concatenate(nrm_list, axis=0)

    if len(pts_all) >= 2:
        seg_ds = np.linalg.norm(np.diff(pts_all, axis=0), axis=1)
        arc_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    else:
        arc_s = np.zeros(len(pts_all), dtype=np.float64)

    first_c = net.curves[ordered_cids[0]]
    last_c = net.curves[ordered_cids[-1]]
    start_nid = first_c.start_node_id if ordered_dirs[0] > 0 else first_c.end_node_id
    end_nid = last_c.end_node_id if ordered_dirs[-1] > 0 else last_c.start_node_id
    start_kind = net.nodes[start_nid].kind if start_nid in net.nodes else "ENDPOINT"
    end_kind = net.nodes[end_nid].kind if end_nid in net.nodes else "ENDPOINT"

    dom_cat = max(cat_weights.items(), key=lambda kv: kv[1])[0]
    inv_w = 1.0 / max(tot_len_w, 1e-8)

    return StrokeChain3D(
        chain_id=chain_id,
        curve_ids=ordered_cids,
        directions=ordered_dirs,
        is_closed_loop=is_closed,
        cole_category=dom_cat,
        detail_subrole=max(subrole_weights, key=subrole_weights.get),
        cole_salience=sal_acc * inv_w,
        role=best_role,
        view_mode="HORIZON_CONTOUR" if hor_len > 0.5 * tot_len_w else "STATIC_FEATURE",
        grazing_sigma=gsig_acc * inv_w,
        dihedral_deg=dih_acc * inv_w,
        depth_jump_rel=djump_acc * inv_w,
        photometric_stationarity=stat_acc * inv_w,
        start_node_kind=start_kind,
        end_node_kind=end_kind,
        pts_3d=pts_all,
        tangents_3d=tan_all,
        binormals_3d=bin_all,
        normals_3d=nrm_all,
        arc_s=arc_s,
        total_length=float(arc_s[-1]) if len(arc_s) > 0 else 0.0,
        phase_seed=_deterministic_phase(chain_id, pts_all),
        ink_weight=ink_acc / tot_len_w if ink_weights else 1.0,
    )


def assemble_stroke_chains(
    net: CurveNetwork3D,
    *,
    sample_step_p: float = 0.55,
    cos_smooth_tol: float = 0.948,  # ~18.5 degrees
) -> list[StrokeChain3D]:
    """Assemble maximal C1-continuous 3D stroke chains across SMOOTH_CONTINUATION nodes
    and closed circular/coaxial carriers so mid-ring endpoints never suffer taper pinching.
    """
    if not net.curves:
        return []

    p_med = max(float(np.median([c.pixel_scale for c in net.curves.values()])), 1e-5)
    optimization = net.metadata.get("canonical_shape_optimization")
    track_refinement = optimization.get("track_refinement") if isinstance(optimization, dict) else None
    balanced = optimization.get("balanced_refinement") if isinstance(optimization, dict) else None
    ink_weights = balanced.get("ink_weights") if isinstance(balanced, dict) else None
    ink_weights = ink_weights if isinstance(ink_weights, dict) else {}
    explicit_topology = isinstance(track_refinement, dict)
    certified_gap_nodes = set()
    if explicit_topology:
        certified_gap_nodes = {
            (int(receipt["curve_id"]), int(node_id))
            for receipt in track_refinement.get("gap_receipts", ())
            for node_id in receipt["endpoint_node_ids"]
        }

    # Map each curve endpoint (cid, end_idx 0|1) to at most one smooth partner (other_cid, other_end)
    partner: dict[tuple[int, int], tuple[int, int]] = {}

    def _can_join(
        ca: ParametricCurvePrimitive, ea: int, cb: ParametricCurvePrimitive, eb: int,
        *, node_id: int | None = None,
    ) -> bool:
        if ca.curve_id == cb.curve_id and (not explicit_topology or ea == eb):
            return False
        ta = ca.endpoint_tangent(ea)
        tb = cb.endpoint_tangent(eb)
        # Outward tangents must oppose within ~18.5 deg for C1 continuation
        if float(np.dot(ta, tb)) > -cos_smooth_tol:
            return False
        same_closed_carrier = (
            ca.carrier_id >= 0
            and ca.carrier_id == cb.carrier_id
            and ca.carrier_id in net.carriers
            and net.carriers[ca.carrier_id].is_closed_loop
        )
        if same_closed_carrier:
            return True
        cat_a = ca.ribbon.cole_category if ca.ribbon is not None else "SHARP_CREASE"
        cat_b = cb.ribbon.cole_category if cb.ribbon is not None else "SHARP_CREASE"
        vm_a = ca.ribbon.view_mode if ca.ribbon is not None else "STATIC_FEATURE"
        vm_b = cb.ribbon.view_mode if cb.ribbon is not None else "STATIC_FEATURE"
        certified_gap_seam = ((ca.curve_id, node_id) in certified_gap_nodes
                              or (cb.curve_id, node_id) in certified_gap_nodes)
        return (cat_a == cat_b or certified_gap_seam) and vm_a == vm_b and ca.role == cb.role

    # 1) Explicit topological graph nodes
    for node in net.nodes.values():
        if len(node.incident) == 2 and node.kind in {"SMOOTH_CONTINUATION", "ENDPOINT"}:
            (c1, e1), (c2, e2) = node.incident
            if c1 in net.curves and c2 in net.curves and _can_join(
                net.curves[c1], e1, net.curves[c2], e2, node_id=node.node_id,
            ):
                partner[(c1, e1)] = (c2, e2)
                partner[(c2, e2)] = (c1, e1)
        elif len(node.incident) > 2:
            # Allow closed circular/coaxial rings sharing a carrier to pair even if a T-branch touches the node
            by_carrier: dict[int, list[tuple[int, int]]] = {}
            for cid, eidx in node.incident:
                if cid in net.curves and net.curves[cid].carrier_id >= 0:
                    by_carrier.setdefault(net.curves[cid].carrier_id, []).append((cid, eidx))
            for _, pairs in by_carrier.items():
                if len(pairs) == 2:
                    (c1, e1), (c2, e2) = pairs
                    if _can_join(net.curves[c1], e1, net.curves[c2], e2, node_id=node.node_id):
                        partner[(c1, e1)] = (c2, e2)
                        partner[(c2, e2)] = (c1, e1)

    # Legacy packages can infer smooth joins from nearby endpoints. Stage 6 track
    # refinement already records the validated joins in the network graph.
    if not explicit_topology and not net.metadata.get("h12_field_mode"):
        unpaired_ends: list[tuple[int, int, np.ndarray]] = []
        for cid in sorted(net.curves.keys()):
            c = net.curves[cid]
            for eidx, pt in ((0, c.control_points[0]), (1, c.control_points[-1])):
                if (cid, eidx) not in partner:
                    unpaired_ends.append((cid, eidx, pt))
        if len(unpaired_ends) >= 2:
            pts_u = np.stack([x[2] for x in unpaired_ends], axis=0)
            tree_u = cKDTree(pts_u)
            for i, (c1, e1, pt1) in enumerate(unpaired_ends):
                if (c1, e1) in partner:
                    continue
                nbrs = tree_u.query_ball_point(pt1, r=1.5 * p_med)
                best_j = -1
                best_dot = 1.0
                for j in nbrs:
                    if j <= i:
                        continue
                    c2, e2, _ = unpaired_ends[j]
                    if (c2, e2) in partner:
                        continue
                    if _can_join(net.curves[c1], e1, net.curves[c2], e2):
                        d_val = float(np.dot(net.curves[c1].endpoint_tangent(e1), net.curves[c2].endpoint_tangent(e2)))
                        if d_val < best_dot:
                            best_dot = d_val
                            best_j = j
                if best_j >= 0:
                    c2, e2, _ = unpaired_ends[best_j]
                    partner[(c1, e1)] = (c2, e2)
                    partner[(c2, e2)] = (c1, e1)

    visited: set[int] = set()
    chains: list[StrokeChain3D] = []

    # First trace open chains starting from true open endpoints (unpaired ends)
    for cid in sorted(net.curves.keys()):
        if cid in visited:
            continue
        has_0 = (cid, 0) in partner
        has_1 = (cid, 1) in partner
        if has_0 and has_1:
            continue  # interior of open chain or part of closed cycle; handled after open chains

        # Start from an unpaired end
        cur_cid = cid
        cur_dir = +1 if not has_0 else -1
        cids_seq: list[int] = []
        dirs_seq: list[int] = []
        while cur_cid not in visited:
            visited.add(cur_cid)
            cids_seq.append(cur_cid)
            dirs_seq.append(cur_dir)
            exit_end = 1 if cur_dir > 0 else 0
            nxt = partner.get((cur_cid, exit_end))
            if nxt is None or nxt[0] in visited:
                break
            nxt_cid, nxt_entry_end = nxt
            cur_cid = nxt_cid
            cur_dir = +1 if nxt_entry_end == 0 else -1

        chains.append(
            _build_single_chain(len(chains), net, cids_seq, dirs_seq, False, p_med, sample_step_p, ink_weights)
        )

    # Second trace remaining closed cycles (all endpoints paired!)
    for cid in sorted(net.curves.keys()):
        if cid in visited:
            continue
        cur_cid = cid
        cur_dir = +1
        cids_seq = []
        dirs_seq = []
        is_closed = False
        while cur_cid not in visited:
            visited.add(cur_cid)
            cids_seq.append(cur_cid)
            dirs_seq.append(cur_dir)
            exit_end = 1 if cur_dir > 0 else 0
            nxt = partner.get((cur_cid, exit_end))
            if nxt is None:
                break
            if nxt[0] == cid:
                is_closed = True
                break
            if nxt[0] in visited:
                break
            nxt_cid, nxt_entry_end = nxt
            cur_cid = nxt_cid
            cur_dir = +1 if nxt_entry_end == 0 else -1

        # Also check single-primitive closed curve
        if len(cids_seq) == 1:
            c_only = net.curves[cids_seq[0]]
            if np.linalg.norm(c_only.control_points[-1] - c_only.control_points[0]) <= 1.2 * p_med:
                is_closed = True

        chains.append(
            _build_single_chain(len(chains), net, cids_seq, dirs_seq, is_closed, p_med, sample_step_p, ink_weights)
        )

    return chains


def precompute_network_surface_cues(
    net: CurveNetwork3D,
    chains: list[StrokeChain3D],
    surface_ply_path: str | Path | None = None,
    train_views_for_up: list[MultiModalView] | None = None,
) -> NetworkSurfaceCues:
    """Precompute view-invariant 3D cavity occlusion AO and cross-curve SH0 albedo cues."""
    p_med = max(float(np.median([c.pixel_scale for c in net.curves.values()])) if net.curves else 0.002, 1e-5)

    # Universal scene-up vector from training camera poses (-R[1, :] in OpenCV w2c is camera screen-up)
    gravity_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if train_views_for_up:
        ups = np.stack([-v.w2c[1, :3] for v in train_views_for_up], axis=0)
        mean_up = np.mean(ups, axis=0)
        u_len = float(np.linalg.norm(mean_up))
        if u_len > 1e-6:
            gravity_up = mean_up / u_len
    elif net.coaxial_families:
        fam0 = net.coaxial_families[0]
        ax = fam0.get("axis") if isinstance(fam0, dict) else getattr(fam0, "axis", None)
        if ax is not None:
            ax_arr = np.asarray(ax, dtype=np.float64)
            if np.linalg.norm(ax_arr) > 1e-6:
                gravity_up = ax_arr / np.linalg.norm(ax_arr)

    if not chains:
        return NetworkSurfaceCues(p_med, gravity_up, [], [], [], [])

    if surface_ply_path is None:
        return NetworkSurfaceCues(
            p_med=p_med,
            gravity_up=gravity_up,
            chain_cavity_ao=[np.zeros(len(ch.pts_3d), dtype=np.float64) for ch in chains],
            chain_darker_albedo=[np.full((len(ch.pts_3d), 3), 0.35, dtype=np.float64) for ch in chains],
            chain_brighter_lum=[np.full(len(ch.pts_3d), 0.55, dtype=np.float64) for ch in chains],
            chain_albedo_step=[np.zeros(len(ch.pts_3d), dtype=np.float64) for ch in chains],
        )

    ply_p = resolve_safe_path(surface_ply_path)
    vdata = PlyData.read(ply_p)["vertex"].data
    names_set = set(vdata.dtype.names or ())
    means = np.stack([vdata["x"], vdata["y"], vdata["z"]], axis=-1).astype(np.float64)
    raw_op = vdata["opacity"].astype(np.float64)
    op_sig = np.where(np.isposinf(raw_op), 1.0, np.where(np.isneginf(raw_op), 0.0, expit(np.clip(raw_op, -40.0, 40.0))))

    keep = op_sig > 0.14
    xyz_s = means[keep]
    if "f_dc_0" in names_set:
        dc = np.stack([vdata["f_dc_0"][keep], vdata["f_dc_1"][keep], vdata["f_dc_2"][keep]], axis=-1).astype(np.float64)
        sh0_rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
    else:
        sh0_rgb = np.full((len(xyz_s), 3), 0.5, dtype=np.float64)

    if len(xyz_s) < 8:
        return NetworkSurfaceCues(
            p_med=p_med,
            gravity_up=gravity_up,
            chain_cavity_ao=[np.zeros(len(ch.pts_3d), dtype=np.float64) for ch in chains],
            chain_darker_albedo=[np.full((len(ch.pts_3d), 3), 0.35, dtype=np.float64) for ch in chains],
            chain_brighter_lum=[np.full(len(ch.pts_3d), 0.55, dtype=np.float64) for ch in chains],
            chain_albedo_step=[np.zeros(len(ch.pts_3d), dtype=np.float64) for ch in chains],
        )

    tree = cKDTree(xyz_s)
    slices: list[tuple[int, int]] = []
    off = 0
    for ch in chains:
        slices.append((off, off + len(ch.pts_3d)))
        off += len(ch.pts_3d)

    pts_all = np.concatenate([ch.pts_3d for ch in chains], axis=0)
    nrm_all = np.concatenate([ch.normals_3d for ch in chains], axis=0)
    bin_all = np.concatenate([ch.binormals_3d for ch in chains], axis=0)

    # 1) 3D Cavity Ambient Occlusion: surfels rising into outward normal hemisphere within 8.5 * p_med
    k_ao = min(16, len(xyz_s))
    dists, idxs = tree.query(pts_all, k=k_ao, distance_upper_bound=8.5 * p_med)
    if k_ao == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    valid = np.isfinite(dists) & (dists > 0.75 * p_med) & (idxs < len(xyz_s))
    safe_idx = np.where(valid, idxs, 0)
    delta = xyz_s[safe_idx] - pts_all[:, None, :]
    dist_safe = np.maximum(dists, 1e-6)
    elev = np.sum(delta * nrm_all[:, None, :], axis=2) / dist_safe
    pos_elev = np.where(valid & (elev > 0.14), elev * np.exp(-dists / (5.0 * p_med)), 0.0)
    ao_raw = np.clip(np.sum(pos_elev, axis=1) / 2.6, 0.0, 1.0)

    # 2) Cross-curve dual-side SH0 albedo sampling at +/- 2.6 * p_med * B(S)
    step_lat = 2.6 * p_med
    _, idx_pos = tree.query(pts_all + step_lat * bin_all, k=4)
    _, idx_neg = tree.query(pts_all - step_lat * bin_all, k=4)
    rgb_pos = np.mean(sh0_rgb[idx_pos], axis=1)
    rgb_neg = np.mean(sh0_rgb[idx_neg], axis=1)
    lum_pos = 0.2126 * rgb_pos[:, 0] + 0.7152 * rgb_pos[:, 1] + 0.0722 * rgb_pos[:, 2]
    lum_neg = 0.2126 * rgb_neg[:, 0] + 0.7152 * rgb_neg[:, 1] + 0.0722 * rgb_neg[:, 2]

    pick_pos = (lum_pos <= lum_neg)[:, None]
    darker_all = np.where(pick_pos, rgb_pos, rgb_neg)
    brighter_lum_all = np.maximum(lum_pos, lum_neg)
    step_all = np.abs(lum_pos - lum_neg)

    chain_ao: list[np.ndarray] = []
    chain_dark: list[np.ndarray] = []
    chain_blum: list[np.ndarray] = []
    chain_step: list[np.ndarray] = []
    for ch, (s0, s1) in zip(chains, slices):
        ao_c = ao_raw[s0:s1].copy()
        if len(ao_c) >= 5:
            ao_c = uniform_filter1d(ao_c, size=5, mode="nearest")
        chain_ao.append(ao_c)
        chain_dark.append(darker_all[s0:s1].copy())
        chain_blum.append(brighter_lum_all[s0:s1].copy())
        chain_step.append(step_all[s0:s1].copy())

    return NetworkSurfaceCues(
        p_med=p_med,
        gravity_up=gravity_up,
        chain_cavity_ao=chain_ao,
        chain_darker_albedo=chain_dark,
        chain_brighter_lum=chain_blum,
        chain_albedo_step=chain_step,
    )


def compute_hysteresis_visibility(
    raw_vis: np.ndarray,
    dz_p: np.ndarray,
    ndotv: np.ndarray,
    arc_s: np.ndarray,
    p_med: float,
    max_gap_p: float = 8.5,
    is_closed_loop: bool = False,
) -> np.ndarray:
    """1D carrier-wise morphological hysteresis visibility filter:
    bridges short (< max_gap_p) glossy surface depth-noise dropouts when front-facing
    (ndotv > 0.08 and dz_p < 18.0), while strictly preserving sharp foreground occlusions (dz_p >= 18.0).
    """
    n = len(raw_vis)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    vis_b = np.asarray(raw_vis, dtype=bool).copy()
    max_gap_world = max_gap_p * p_med

    if n >= 3 and max_gap_p > 0.0:
        # Handle wrap-around on closed rings by tiling once if closed
        work_vis = np.concatenate([vis_b, vis_b]) if is_closed_loop else vis_b
        work_dz = np.concatenate([dz_p, dz_p]) if is_closed_loop else dz_p
        work_nv = np.concatenate([ndotv, ndotv]) if is_closed_loop else ndotv
        if is_closed_loop:
            step_end = max(float(arc_s[1] - arc_s[0]), p_med * 0.5)
            work_s = np.concatenate([arc_s, arc_s + float(arc_s[-1]) + step_end])
        else:
            work_s = arc_s

        m = len(work_vis)
        i = 0
        while i < m:
            if work_vis[i]:
                i += 1
                continue
            j = i
            while j < m and not work_vis[j]:
                j += 1
            # Gap [i, j) bounded by visible samples on both sides
            if i > 0 and j < m:
                gap_len = float(work_s[j] - work_s[i - 1])
                if gap_len <= max_gap_world:
                    # Bridge ONLY if surface-hugging (not behind a true foreground occluder)
                    if np.all(work_dz[i:j] < 18.0) and np.mean(work_nv[i:j]) > 0.08:
                        work_vis[i:j] = True
            i = j

        vis_b = (work_vis[:n] | work_vis[n:]) if is_closed_loop else work_vis

    vis_f = vis_b.astype(np.float64)
    if n >= 5:
        # Soft feather ONLY on grazing/surface transitions (dz_p < 18), keeping foreground cuts crisp
        smooth_v = uniform_filter1d(vis_f, size=3, mode="wrap" if is_closed_loop else "nearest")
        vis_f = np.where((dz_p < 18.0) & vis_b, np.maximum(0.45, smooth_v), vis_f)
    return vis_f


def _extend_chain_overstrokes(
    pts: np.ndarray,
    tan: np.ndarray,
    binrm: np.ndarray,
    nrm: np.ndarray,
    arc_s: np.ndarray,
    ao: np.ndarray,
    dark_rgb: np.ndarray,
    blum: np.ndarray,
    chain: StrokeChain3D,
    overstroke_world: float,
    p_med: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extend straight architectural strokes slightly past CORNER nodes (never JUNCTION_T)."""
    if chain.is_closed_loop or overstroke_world <= 0.1 * p_med or len(pts) < 2:
        return pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum

    n_ext = max(2, min(5, int(np.ceil(overstroke_world / max(0.55 * p_med, 1e-5)))))
    ds = overstroke_world / float(n_ext)

    if chain.start_node_kind == "CORNER":
        steps = np.arange(n_ext, 0, -1, dtype=np.float64)[:, None] * ds
        p_pre = pts[0:1] - steps * tan[0:1]
        s_pre = arc_s[0] - steps[:, 0]
        pts = np.concatenate([p_pre, pts], axis=0)
        tan = np.concatenate([np.repeat(tan[0:1], n_ext, axis=0), tan], axis=0)
        binrm = np.concatenate([np.repeat(binrm[0:1], n_ext, axis=0), binrm], axis=0)
        nrm = np.concatenate([np.repeat(nrm[0:1], n_ext, axis=0), nrm], axis=0)
        arc_s = np.concatenate([s_pre, arc_s], axis=0)
        ao = np.concatenate([np.repeat(ao[0:1], n_ext), ao], axis=0)
        dark_rgb = np.concatenate([np.repeat(dark_rgb[0:1], n_ext, axis=0), dark_rgb], axis=0)
        blum = np.concatenate([np.repeat(blum[0:1], n_ext), blum], axis=0)

    if chain.end_node_kind == "CORNER":
        steps = np.arange(1, n_ext + 1, dtype=np.float64)[:, None] * ds
        p_post = pts[-1:] + steps * tan[-1:]
        s_post = arc_s[-1] + steps[:, 0]
        pts = np.concatenate([pts, p_post], axis=0)
        tan = np.concatenate([tan, np.repeat(tan[-1:], n_ext, axis=0)], axis=0)
        binrm = np.concatenate([binrm, np.repeat(binrm[-1:], n_ext, axis=0)], axis=0)
        nrm = np.concatenate([nrm, np.repeat(nrm[-1:], n_ext, axis=0)], axis=0)
        arc_s = np.concatenate([arc_s, s_post], axis=0)
        ao = np.concatenate([ao, np.repeat(ao[-1:], n_ext)], axis=0)
        dark_rgb = np.concatenate([dark_rgb, np.repeat(dark_rgb[-1:], n_ext, axis=0)], axis=0)
        blum = np.concatenate([blum, np.repeat(blum[-1:], n_ext)], axis=0)

    arc_s = arc_s - float(arc_s[0])
    return pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum


def _compute_screen_curvature_and_normal(
    uv: np.ndarray,
    pts_3d: np.ndarray,
    normals_3d: np.ndarray,
    view: MultiModalView,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(abs_kappa_2d, outward_n2d)` for a 2D projected chain."""
    n = len(uv)
    if n < 2:
        return np.zeros(n, dtype=np.float64), np.tile(np.array([[0.0, -1.0]]), (n, 1))

    d_uv = np.gradient(uv, axis=0)
    ds_2d = np.linalg.norm(d_uv, axis=1, keepdims=True)
    t_2d = np.where(ds_2d > 1e-6, d_uv / np.maximum(ds_2d, 1e-6), np.array([[1.0, 0.0]]))

    if n >= 3:
        d2_uv = np.gradient(t_2d, axis=0)
        kappa = np.linalg.norm(d2_uv, axis=1) / np.maximum(ds_2d[:, 0], 0.5)
    else:
        kappa = np.zeros(n, dtype=np.float64)

    # Candidate perpendicular in 2D: (-ty, tx)
    perp_2d = np.stack([-t_2d[:, 1], t_2d[:, 0]], axis=1)

    # Orient perp_2d to align with projected outward 3D surface normal N(S)
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    xc = pts_3d @ R.T + t
    zc = np.maximum(xc[:, 2], 1e-3)
    xc_off = (pts_3d + 0.01 * normals_3d) @ R.T + t
    zc_off = np.maximum(xc_off[:, 2], 1e-3)
    du = view.fx * (xc_off[:, 0] / zc_off - xc[:, 0] / zc)
    dv = view.fy * (xc_off[:, 1] / zc_off - xc[:, 1] / zc)
    sgn = np.where(du * perp_2d[:, 0] + dv * perp_2d[:, 1] >= 0.0, 1.0, -1.0)[:, None]
    outward_n2d = perp_2d * sgn
    return kappa, outward_n2d


def _key_light_world_dir(view: MultiModalView, azimuth_deg: float, elevation_deg: float, light_space="camera", gravity_up=None) -> np.ndarray:
    """Use the camera basis or a fixed orthonormal basis around the gravity axis."""
    R = view.w2c[:3, :3]
    cam_right = R[0, :]
    cam_up = -R[1, :]
    cam_back = -R[2, :]  # toward viewer
    if light_space == "world":
        cam_up = np.asarray((0., 1., 0.) if gravity_up is None else gravity_up, float)
        cam_up = cam_up/max(np.linalg.norm(cam_up), 1e-9)
        axis = np.eye(3)[np.argmin(abs(cam_up))]
        cam_right = axis - (axis @ cam_up)*cam_up
        cam_right /= np.linalg.norm(cam_right)
        cam_back = np.cross(cam_right, cam_up)
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    l_vec = (
        math.cos(el) * math.sin(az) * cam_right
        + math.sin(el) * cam_up
        + math.cos(el) * math.cos(az) * cam_back
    )
    nrm = float(np.linalg.norm(l_vec))
    return l_vec / max(nrm, 1e-9)


def _suppressed_indications(chains, sparsity, p_med):
    if sparsity <= 0:
        return set()
    candidates = sorted((ch for ch in chains if ch.cole_category == "MATERIAL_ALBEDO_EDGE"
                         and ch.detail_subrole == "TEXTURE_INDICATION" and not ch.role.startswith("CANONICAL_")),
                        key=lambda ch: (-ch.cole_salience * ch.total_length, ch.chain_id))
    if not candidates:
        return set()
    midpoints = np.array([[np.interp(.5*ch.total_length, ch.arc_s, axis) for axis in ch.pts_3d.T]
                          for ch in candidates])
    tree = cKDTree(midpoints)
    suppressed = set()
    for i, midpoint in enumerate(midpoints):
        if i not in suppressed:
            suppressed.update(j for j in tree.query_ball_point(midpoint, (3.5 + 10.5*sparsity)*p_med) if j > i)
    return {candidates[i].chain_id for i in suppressed}


def _unowned_spans(rib, tree, z, width):
    """Clip discrete spans against actual calibrated paths before SVG grouping."""
    distance, ids = tree.query(rib.uv, k=list(range(1, min(8, len(z))+1)))
    same = abs(z[ids]-rib.depth[:, None]) <= .015*rib.depth[:, None]
    covered = (same & (distance <= .5*(width[ids]+rib.width_px[:, None])+.9)).any(1)
    if not covered.any():
        yield rib
        return
    keep = np.flatnonzero(~covered)
    for run in np.split(keep, np.flatnonzero(np.diff(keep) > 1)+1):
        if len(run) < 2:
            continue
        gain = None if rib.soft_ink_gain is None else np.broadcast_to(rib.soft_ink_gain, rib.alpha.shape)[run]
        yield replace(rib, uv=rib.uv[run], width_px=rib.width_px[run], rgb=rib.rgb[run],
                      alpha=rib.alpha[run], depth=rib.depth[run], soft_ink_gain=gain, is_closed=False)


def _on_backdrop(ribbon, bg_dt, scale):
    """Reject spans predominantly beyond the opaque subject's support margin."""
    if bg_dt is None or ribbon.layer_tag == "XRAY_CANONICAL" or len(ribbon.uv) < 2:
        return False
    h, w = bg_dt.shape
    mid = .5*(ribbon.uv[:-1] + ribbon.uv[1:])
    x, y = np.rint(mid).astype(int).clip(0, [w-1, h-1]).T
    return np.count_nonzero(bg_dt[y, x] > 14.*scale) > .75*len(mid)


def _add_image_space_ribbons(plan, strokes, style, cues, light_dir, z_ref, viewport_scale, paper,
                             specular_gain=None, bg_dt=None):
    categories = {"IS_DEPTH_GEOM": "RIDGE_VALLEY_SUGGESTIVE",
                  "IS_FLOW_APPEARANCE": "MATERIAL_ALBEDO_EDGE",
                  "IS_SPECULAR_ACCENT": "SHADING_DETAIL_LINE"}
    owner = None
    detail = [r for r in plan.soft_detail_ribbons if r.rasterize and len(r.uv) >= 2 and r.raster_alpha.max() > .02]
    if (style.expressive_mode or specular_gain is not None) and detail:
        owner = (cKDTree(np.concatenate([r.uv for r in detail])), np.concatenate([r.depth for r in detail]),
                 np.concatenate([r.width_px for r in detail]))
    for st in strokes:
        if len(st.uv) < 2 or st.layer not in categories:
            continue
        cat = categories[st.layer]
        role = "IMAGE_SPACE_" + st.layer[3:]
        rule = style.effective_rule_for_curve(cat, role)
        glint = st.layer == "IS_SPECULAR_ACCENT"
        enabled = rule.enabled and (not glint or rule.stroke_mode == "glint")
        if style.expressive_mode and (not enabled or not rule.draws_line or not style.level_rules[cat].draws_line
                                      or st.salience < rule.min_salience):
            continue
        if not enabled and plan.soft_detail_ink is None:
            continue
        n = len(st.uv)
        width = np.full(n, rule.width_px * viewport_scale)
        rgb = np.tile(rule.ink_rgb, (n, 1))
        alpha = np.full(n, rule.opacity * (.25 + .75 * st.salience))
        if not glint:
            points = st.pts_3d
            if np.shape(points) != (n, 3) or not np.isfinite(points).all():
                points = st.uv * cues.p_med
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            taper = np.ones(n)
            for length, distance, welded in zip(
                (rule.taper_in_p, rule.taper_out_p), (arc, arc[-1] - arc), st.snapped_3d_endpoints
            ):
                if length > 0 and not welded:
                    envelope = _smoothstep(0., length * cues.p_med, distance) ** rule.taper_power
                    taper = np.minimum(taper, envelope)
            taper = rule.min_taper_frac + (1. - rule.min_taper_frac) * taper
            for tip, welded in zip((0, -1), st.snapped_3d_endpoints):
                if welded:
                    taper[tip] = 1.
            lit = np.maximum(0., st.normals_3d @ light_dir)
            shade = (1. + style.light_weight_gain * (1. - lit)
                     - style.gravity_weight_gain * (st.normals_3d @ cues.gravity_up))
            width *= (z_ref / np.maximum(st.depth, .25)) ** style.depth_width_exponent
            width *= taper * np.clip(shade, .62, 1.72)
            if rule.color_mode == "self_albedo":
                rgb = np.clip(st.darker_rgb * rule.albedo_darken_factor, .04, .78)
            elif rule.color_mode == "cavity_shaded":
                rgb = np.clip(rgb * (.78 + .22 * lit[:, None]), .02, .96)
            fade = style.aerial_fade_strength * np.clip((st.depth - z_ref) / max(.85 * z_ref, .25), 0., 1.)
            rgb = rgb + fade[:, None] * (paper - rgb)
            alpha *= _self_similar_paper_modulation(
                arc / cues.p_med, st.depth, z_ref, st.phase_seed,
                rule.dry_brush_strength if rule.stroke_mode == "dry_brush" else 0.)
        ribbon = VisibleStrokeRibbon(st.stroke_id, cat, role, st.layer, st.uv, width, rgb, alpha, st.depth,
                                     origin=st.origin, snapped_3d_endpoints=st.snapped_3d_endpoints)
        if style.expressive_mode:
            ribbon.width_px = np.clip(width, *style.width_limits(rule, viewport_scale))
        elif plan.soft_detail_ink is not None:
            ribbon.rasterize = (glint or (enabled and st.layer == "IS_DEPTH_GEOM" and st.salience >= .70))
            if glint and not enabled:
                ribbon.rgb[:] = (.99, .99, 1.)
        if st.origin is not None and not glint:
            if st.origin.source == "suggestive":
                ribbon.alpha *= .38
                ribbon.rasterize = enabled
            elif not style.expressive_mode and plan.soft_detail_ink is not None and plan.soft_detail_depth is not None:
                # Let verified material edges fill gaps in the soft detail pass.
                # A coincident soft stroke on the same sheet already supplies ink.
                x, y = np.clip(np.rint(st.uv).astype(int), 0, [plan.width - 1, plan.height - 1]).T
                contact = np.abs(plan.soft_detail_depth[y, x] - st.depth) <= .012 * np.maximum(st.depth, .25)
                overlap = np.where(contact, plan.soft_detail_ink[y, x], 0.)
                if st.layer == "IS_FLOW_APPEARANCE":
                    # Fill residual gaps continuously. A shared geometric
                    # interval inherits the stronger weight of the two lines.
                    gain = .75 * _smoothstep(.16, .65, st.salience)
                    if st.geometry_support is not None:
                        weight = np.convolve(np.pad(st.geometry_support, 1), [.25, .5, .25], mode="valid")
                        gain = np.maximum(gain, _smoothstep(.20, .75, weight))
                        ribbon.width_px *= 1. + .25 * weight
                    ribbon.rasterize = enabled and bool(np.any(gain > .02))
                elif st.layer == "IS_DEPTH_GEOM":
                    gain = _smoothstep(.30, .80, st.salience)
                    ribbon.rasterize = enabled and gain > .02
                if ribbon.rasterize:
                    ribbon.soft_ink_gain = np.asarray(gain, np.float64) * (1. - .48 * np.clip(overlap, 0., 1.))
        target = plan.glint_ribbons if glint else plan.ribbons_by_category[cat]
        if specular_gain is not None and st.layer == "IS_FLOW_APPEARANCE":
            x, y = np.clip(np.rint(st.uv).astype(int), 0, [plan.width-1, plan.height-1]).T
            ribbon.alpha *= specular_gain[y, x]
        if owner is not None and ribbon.rasterize and not glint:
            pieces = list(_unowned_spans(ribbon, *owner))
            if style.expressive_mode:
                pieces = [r for r in pieces if _long_enough(r.uv, rule, viewport_scale)
                          and not _on_backdrop(r, bg_dt, viewport_scale)]
            target.extend(pieces)
            plan.image_space_ribbon_count += len(pieces)
        elif not style.expressive_mode or (_long_enough(ribbon.uv, rule, viewport_scale)
                                           and not _on_backdrop(ribbon, bg_dt, viewport_scale)):
            target.append(ribbon)
            plan.image_space_ribbon_count += 1


def _indicate_secondary_ribbons(plan, image_space_strokes, fading_ids):
    g1 = {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"}
    total = sum(map(len, plan.ribbons_by_category.values())) + len(plan.glint_ribbons)
    dense = total >= 350
    salience = {st.stroke_id: st.salience for st in image_space_strokes or ()}
    primary = []
    secondary = []
    for category, ribbons in plan.ribbons_by_category.items():
        for ribbon in ribbons:
            length = np.linalg.norm(np.diff(ribbon.uv, axis=0), axis=1).sum()
            if ribbon.is_closed:
                length += np.linalg.norm(ribbon.uv[-1] - ribbon.uv[0])
            crease = category == "SHARP_CREASE"
            if dense and (category in g1 or (crease and length >= 20.)):
                primary.append(np.rint(ribbon.uv).astype(np.int32))
            if ribbon.chain_id in fading_ids and not ribbon.role.startswith("IMAGE_SPACE_"):
                continue
            if ribbon.role.startswith("CANONICAL_") or ribbon.role == "CLOSED_CIRCLE_ARC" or ribbon.view_silhouette:
                continue
            if crease and length < 18.:
                t = _smoothstep(4.5, 19., length)
                ribbon.width_px *= .68 + .32 * t
                ribbon.alpha *= .46 + .54 * t
            weak_is = (ribbon.layer_tag in {"IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE"}
                       and salience.get(ribbon.chain_id, 1.0) < .65)
            if dense and length < 15. and (crease or weak_is):
                secondary.append(ribbon)
    if not primary or not secondary:
        return
    mask = np.zeros((plan.height, plan.width), np.float32)
    cv2.polylines(mask, primary, False, 1., 1)
    density = cv2.GaussianBlur(mask, (0, 0), sigmaX=7.)
    for ribbon in secondary:
        x, y = np.clip(np.rint(ribbon.uv).astype(int), 0, [plan.width - 1, plan.height - 1]).T
        d_loc = np.median(density[y, x])
        if d_loc > .16:
            t = _smoothstep(.16, .34, d_loc)
            ribbon.alpha *= 1. - .42 * t
            ribbon.width_px *= 1. - .20 * t


def _long_enough(uv, rule, scale):
    return not rule.min_chain_length_px or cv2.arcLength(
        np.asarray(uv, np.float32), False) >= scale * rule.min_chain_length_px


def _structural_xray(ch, net, style, p_med):
    if (ch.cole_category not in style.xray_categories or ch.total_length < style.xray_min_length_p*p_med
            or not (ch.role == "H12_OBSERVED" or ch.role.startswith("CANONICAL_")
                    or ch.role == "CLOSED_CIRCLE_ARC")):
        return False
    confidence = [net.curves[i].confidence for i in ch.curve_ids if i in net.curves]
    return bool(confidence and sum(confidence)/len(confidence) >= style.xray_min_confidence)


def _architectural_run(chain, p_med):
    chord = np.linalg.norm(chain.pts_3d[-1]-chain.pts_3d[0])
    return (chain.role == "H12_OBSERVED" and chain.cole_category == "SHARP_CREASE"
            and not chain.is_closed_loop and (
                (chain.total_length >= 22*p_med and chain.total_length <= 1.08*chord)
                or (chain.total_length >= 12*p_med and chain.total_length <= 1.015*chord)))


def _extension_length(chain, rule, p_med):
    # Very straight but fragmented carriers receive a proportionally shorter tip.
    return min(rule.overstroke_p*p_med, .16*chain.total_length)


def _signed_creases(ribbons, style, signs, near_shadow, scale):
    """Route each visible signed span, including subspans of traced soft folds."""
    pool = style.surface_paint_mode in ("noir_shadow_mass", "sumi_soft_wash", "comic_halftone")
    ridge = style.effective_detail_kind_rule("geom_ridge", "SHARP_CREASE")
    reverse = ridge.action == "CONVERT_TO_HIGHLIGHT"
    for r in ribbons:
        if r.cole_category != "SHARP_CREASE" or r.physical_kind == "photo_groove":
            yield r
            continue
        sign = np.full(len(r.uv), r.surface_sign)
        if signs is not None or near_shadow is not None:
            h, w = (signs if signs is not None else near_shadow).shape
            x, y = np.rint(r.uv).astype(int).clip(0, [w-1, h-1]).T
            if signs is not None:
                sign = uniform_filter1d(signs[y, x].astype(float), 3, mode="nearest")
        valley = (sign < -.2) | (r.physical_kind == "geom_valley")
        if pool:
            r.valley_load = valley.astype(float)
            r.width_px = np.minimum(r.width_px*np.where(valley, 1.45, 1.), style.width_bounds_px[1]*scale)
            r.alpha = np.minimum(r.alpha*np.where(valley, 1.32, 1.), 1.)
        r.surface_sign = float(sign.mean())
        if not reverse:
            yield r
            continue
        convex = (sign > .2) & ~valley
        black = ~convex & ((r.physical_kind != "geom_ridge") | valley)
        white = convex & near_shadow[y, x] if near_shadow is not None and ridge.enabled else np.zeros_like(black)
        if style.surface_paint_mode == "comic_halftone":
            # Keep lit ridge accents outside the spotted blacks.
            r.width_px = np.where(convex, ridge.width_px*scale, r.width_px)
            black = ~white
        for mask, highlight in ((black, False), (white, True)):
            for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
                if b-a < 2:
                    continue
                piece = ribbon_span(r, slice(a, b))
                piece.surface_sign = float(sign[a:b].mean())
                if highlight:
                    piece.layer_tag = "SURFACE_HIGHLIGHT"
                    piece.physical_kind = "geom_ridge"
                    piece.rgb = np.broadcast_to(style.paper_rgb, (b-a, 3))
                    piece.width_px = np.full(b-a, ridge.width_px*scale)
                    piece.alpha = np.full(b-a, ridge.opacity)
                yield piece


def _finish_expressive(plan, style, result, scale, lighting):
    if not style.expressive_mode:
        return plan
    surface = plan.surface_paint_plan
    if surface is not None:
        near = None
        if surface.shadow_mask is not None:
            near = cv2.distanceTransform((~surface.shadow_mask).astype(np.uint8), cv2.DIST_L2, 0) <= 3.
        signs = getattr(result, "surface_sign", None)
        for ribbons in (plan.ribbons_by_category["SHARP_CREASE"], plan.soft_detail_ribbons):
            ribbons[:] = list(_signed_creases(ribbons, style, signs, near, scale))
    if any(rule.stroke_mode == "calligraphy" for rule in style.level_rules.values()):
        brush_pass(plan, style, scale, lighting)
    return plan


def evaluate_view_stroke_plan(
    net: CurveNetwork3D,
    chains: list[StrokeChain3D],
    cues: NetworkSurfaceCues,
    view: MultiModalView,
    hr: SurfaceCoupledHorizonRenderer,
    geom_buf: RaDeGeometryBuffer,
    style_spec: PersonalizedNPRStyleSpec,
    *,
    device: Any = None,
    cached_dyn_prims: list[ParametricCurvePrimitive] | None = None,
    view_g1_weights: dict[int, float] | None = None,
    image_space_strokes: list[ImageSpaceStroke2D] | None = None,
    temporal_state: Any | None = None,
    image_space_result: ImageSpaceLineLayerResult | None = None,
    hidden_curve_ids: set[int] | None = None,
    sh_rgb_buf: np.ndarray | None = None,
    surface_temporal_lock: SurfaceTemporalLock | None = None,
) -> ViewStrokePlan:
    """Evaluate 8-D view-coupled physical stroke attributes, occlusion halos, stipples,
    specular glints, and optional X-ray canonical dashed overlays for `view`.
    """
    plan = ViewStrokePlan(
        expressive_mode=style_spec.expressive_mode,
        vector_strict=style_spec.render_mode == "vector_strict",
        blueprint_grid=style_spec.expressive_mode and style_spec.underpaint_mode == "blueprint_dark",
        exact_vector_width=style_spec.exact_vector_width,
        paper_rgb=style_spec.paper_rgb,
        scene_name=net.scene_name,
        pixel_scale=cues.p_med,
        view_name=view.view_name,
        style_name=style_spec.name,
        width=int(view.width),
        height=int(view.height),
        ribbons_by_category={cat: [] for cat in COLE_CATEGORIES},
    )

    expressive = style_spec.expressive_mode
    bg_dt = lighting = None
    light_dir = _key_light_world_dir(view, style_spec.light_azimuth_deg, style_spec.light_elevation_deg,
                                     style_spec.light_space, cues.gravity_up)
    viewport_scale = float(max(plan.width, plan.height)) / 800.
    if expressive:
        from .boundary_ownership import boundary_ownership, boundary_ribbons, interior_ribbons
        core = getattr(image_space_result, "fg_core_mask", None)
        paint_rgb = None
        if style_spec.surface_paint_mode != "none":
            paint_rgb = getattr(geom_buf, "dc_rgb", None)
            if paint_rgb is None:
                paint_rgb = sh_rgb_buf
        owner = boundary_ownership(view, geom_buf, hr, net, core=core, paint_rgb=paint_rgb,
                                   curve_mask=getattr(image_space_result, "backbone_cov_mask", None),
                                   detail=getattr(image_space_result, "soft_detail_ink", None))
        if style_spec.surface_paint_mode != "none":
            lighting = surface_lighting(geom_buf, owner.paint_fg, light_dir, viewport_scale)
            plan.surface_paint_plan = build_surface_paint_plan(
                style_spec, geom_buf, owner, lighting, viewport_scale, sh_rgb_buf=sh_rgb_buf,
                image_space_result=image_space_result, temporal_lock=surface_temporal_lock)
        if not owner.isolated:
            bg_dt = owner.paint_bg_dt
        plan.ribbons_by_category["EXTERIOR_SILHOUETTE"].extend(
            boundary_ribbons(owner, geom_buf.depth, style_spec, viewport_scale))
        # The verified mask owns C1 exclusively. Projected horizons away from
        # those crossings describe self-occlusion and are evaluated with C2.
        confirmed = (owner.fg_dt > 0) & (owner.fg_dt <= 1.5) & (owner.exterior_confidence >= .55)
        occupied = cv2.dilate(confirmed.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        interior = list(interior_ribbons(owner, geom_buf.depth, core, occupied, style_spec, viewport_scale))
        plan.ribbons_by_category["OCCLUDING_CONTOUR"].extend(interior)
        if interior:
            lines = [np.rint(r.uv).astype(np.int32) for r in interior]
            cv2.polylines(occupied.view(np.uint8), lines, False, 1, 3)
    if image_space_result is not None:
        if image_space_strokes is None:
            image_space_strokes = image_space_result.strokes
        if image_space_result.soft_detail_ink is not None:
            plan.soft_detail_ink = image_space_result.soft_detail_ink
            plan.soft_detail_depth = image_space_result.soft_detail_depth
            plan.soft_detail_dark_rgb = image_space_result.soft_detail_dark_rgb
            crease = style_spec.effective_rule_for_curve("SHARP_CREASE", "G2")
            material = style_spec.effective_rule_for_curve("MATERIAL_ALBEDO_EDGE", "G4")
            plan.soft_detail_style_rgb = crease.ink_rgb if crease.enabled else material.ink_rgb
            plan.soft_detail_paper_tint = style_spec.underpaint_mode in {"watercolor_wash", "paper_grain"}
            plan.soft_detail_opacity = .85 if style_spec.underpaint_mode == "cel_3band" else .86
            if style_spec.underpaint_mode == "blueprint_dark":
                plan.soft_detail_style_rgb = (.58, .86, 1.)
                plan.soft_detail_opacity = .88
            plan.h11_detail_mode = getattr(image_space_result, "h11_detail_mode", False)
            plan.soft_detail_ribbons = vectorize_soft_detail_ink(
                plan.soft_detail_ink, plan.soft_detail_depth, plan.soft_detail_dark_rgb,
                style_spec=style_spec, viewport_scale=viewport_scale, paper_rgb=style_spec.paper_rgb,
                detail_kind=getattr(image_space_result, "detail_kind", None),
                surfel_channels=getattr(image_space_result, "surfel_channels", None),
                surface_sign=getattr(image_space_result, "surface_sign", None),
                style_rgb=plan.soft_detail_style_rgb, opacity=plan.soft_detail_opacity,
                paper_tint=plan.soft_detail_paper_tint, oriented=plan.h11_detail_mode,
                confidence=getattr(image_space_result, "soft_detail_geometry", None),
                tangent_xy=getattr(image_space_result, "tangent_xy", None),
                detail_confidence=getattr(image_space_result, "detail_confidence", None))
            if expressive:
                # Do not reinforce verified outlines with a coincident soft ridge.
                def independent(ribbon):
                    x, y = np.rint(ribbon.uv).astype(int).clip(0, [plan.width-1, plan.height-1]).T
                    return occupied[y, x].mean() < .5 and not _on_backdrop(ribbon, bg_dt, viewport_scale)
                plan.soft_detail_ribbons = [r for r in plan.soft_detail_ribbons if independent(r)]
    is_dense_net = len(chains) >= 1200
    p_med = cues.p_med
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    w_img, h_img = int(view.width), int(view.height)
    paper_arr = np.asarray(style_spec.paper_rgb, dtype=np.float64)

    # Reference camera depth from foreground median
    fg_depths = geom_buf.depth[geom_buf.alpha > 0.5]
    z_ref = float(np.median(fg_depths)) if fg_depths.size > 0 else float(np.linalg.norm(view.cam_center))
    z_ref = max(z_ref, 0.25)

    if image_space_strokes:
        _add_image_space_ribbons(plan, image_space_strokes, style_spec, cues, light_dir,
                                 z_ref, viewport_scale, paper_arr, getattr(image_space_result, "specular_gain", None),
                                 bg_dt=bg_dt)

    # Append visible dynamic curves for the enabled contour and ridge categories.
    active_cats = {
        cat for cat, rule in style_spec.level_rules.items() if (rule.draws_line if expressive else rule.enabled)
    }
    all_chains: list[StrokeChain3D] = list(chains)
    all_ao: list[np.ndarray] = list(cues.chain_cavity_ao)
    all_dark: list[np.ndarray] = list(cues.chain_darker_albedo)
    all_blum: list[np.ndarray] = list(cues.chain_brighter_lum)

    if ({"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "RIDGE_VALLEY_SUGGESTIVE"} & active_cats) and (
        cached_dyn_prims is not None or (device is not None and net.curves)
    ):
        if cached_dyn_prims is not None:
            dyn_prims = [
                dc
                for dc in cached_dyn_prims
                if (dc.ribbon.cole_category if dc.ribbon is not None else "EXTERIOR_SILHOUETTE") in active_cats
            ]
        else:
            gs_stat = net.to_line_gaussians(color_mode="ink", allowed_cole_categories=active_cats)
            vis_stat = hr.filter_static_bank_for_view(gs_stat, view, geom_buf)
            if "primitive_id" in vis_stat and len(vis_stat["primitive_id"]) > 0:
                non_groove_ids = [
                    cid
                    for cid, c in net.curves.items()
                    if not (
                        c.role == "CANONICAL_COAXIAL_ARC"
                        and (c.ribbon is None or c.ribbon.cole_category != "EXTERIOR_SILHOUETTE")
                    )
                ]
                keep_cov = np.isin(vis_stat["primitive_id"], non_groove_ids)
                vis_stat = {k: v[keep_cov] for k, v in vis_stat.items() if len(v) == len(keep_cov)}
            im_stat = render_gaussian_bank(vis_stat, view, device=device, bg_val=1.0)
            cov_mask = np.min(im_stat, axis=2) < 0.86
            _, dyn_prims = hr.extract_dynamic_horizon_gaussians(
                view, geom_buf, cov_mask, color_mode="ink", allowed_cole_categories=active_cats
            )
            if image_space_strokes is None and "RIDGE_VALLEY_SUGGESTIVE" in active_cats:
                dyn_prims.extend(hr.extract_dynamic_suggestive_contours(view, geom_buf, cov_mask))
        for d_idx, dc in enumerate(dyn_prims):
            d_len = max(dc.arc_length(num_samples=24), 1e-6)
            n_s = max(10, min(96, int(np.ceil(d_len / max(0.60 * p_med, 1e-5))) + 1))
            _, pts_d, tan_d, bin_d, nrm_d = dc.evaluate_darboux_frame(num_samples=n_s)
            seg_ds = np.linalg.norm(np.diff(pts_d, axis=0), axis=1)
            arc_d = np.concatenate([[0.0], np.cumsum(seg_ds)])
            d_cat = dc.ribbon.cole_category if dc.ribbon is not None else "EXTERIOR_SILHOUETTE"
            d_sal = float(dc.ribbon.cole_salience) if dc.ribbon is not None else 0.90
            dyn_ch = StrokeChain3D(
                chain_id=100000 + d_idx,
                curve_ids=[int(dc.curve_id)],
                directions=[+1],
                is_closed_loop=False,
                cole_category=d_cat,
                cole_salience=d_sal,
                role=dc.role,
                view_mode="STATIC_FEATURE",  # already extracted specifically for this view's horizon
                grazing_sigma=0.30,
                dihedral_deg=0.0,
                depth_jump_rel=0.10,
                photometric_stationarity=1.0,
                start_node_kind="ENDPOINT",
                end_node_kind="ENDPOINT",
                pts_3d=pts_d,
                tangents_3d=tan_d,
                binormals_3d=bin_d,
                normals_3d=nrm_d,
                arc_s=arc_d,
                total_length=float(arc_d[-1]),
                phase_seed=_deterministic_phase(100000 + d_idx, pts_d),
            )
            all_chains.append(dyn_ch)
            all_ao.append(np.zeros(len(pts_d), dtype=np.float64))
            all_dark.append(np.full((len(pts_d), 3), 0.25, dtype=np.float64))
            all_blum.append(np.full(len(pts_d), 0.5, dtype=np.float64))

    # Pre-prepare active chains & batch point-wise occlusion / ndotv in ONE single call per view (~6ms vs 20s!)
    prepared_items: list[tuple[StrokeChain3D, LevelStrokeRule, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]] = []
    pts_batch_list: list[np.ndarray] = []
    nrm_batch_list: list[np.ndarray] = []
    b_off = 0

    structural_xrays = set()
    suppressed = _suppressed_indications(chains, style_spec.g4_indication_sparsity, p_med)
    for ch, ao_arr, dark_arr, blum_arr in zip(all_chains, all_ao, all_dark, all_blum):
        if hidden_curve_ids and ch.curve_ids and all(cid in hidden_curve_ids for cid in ch.curve_ids):
            continue
        if ch.chain_id in suppressed:
            continue
        if style_spec.xray_h12_structural and _structural_xray(ch, net, style_spec, p_med):
            structural_xrays.add(ch.chain_id)
        if expressive:
            if ch.cole_category not in active_cats:
                continue
            if ch.cole_category == "EXTERIOR_SILHOUETTE":
                ch = replace(ch, cole_category="OCCLUDING_CONTOUR")
        rule = style_spec.effective_rule_for_curve(ch.cole_category, ch.role)
        if expressive and (not rule.draws_line or ch.cole_category not in active_cats or
                           (rule.stroke_mode in ("stipple", "glint") and "SHADING_DETAIL_LINE" not in active_cats)):
            continue
        is_canonical = ch.role.startswith("CANONICAL_") or ch.is_closed_loop

        if not rule.enabled and not (style_spec.xray_occluded_canonical and is_canonical):
            continue
        if rule.enabled and ch.cole_salience < rule.min_salience and (expressive or not is_canonical):
            continue

        pts = ch.pts_3d
        tan = ch.tangents_3d
        binrm = ch.binormals_3d
        nrm = ch.normals_3d
        arc_s = ch.arc_s
        ao = ao_arr
        dark_rgb = dark_arr
        blum = blum_arr

        drafting = expressive and rule.overstroke_p > 0 and _architectural_run(ch, p_med)
        if drafting:
            ch = replace(ch, start_node_kind="CORNER", end_node_kind="CORNER")
        if rule.overstroke_p > 0.0 and (drafting or (not expressive and ch.role != "H12_OBSERVED")):
            pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum = _extend_chain_overstrokes(
                pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum, ch,
                _extension_length(ch, rule, p_med) if drafting else rule.overstroke_p*p_med, p_med
            )

        # Controlled 3D object-space hand tremor along ribbon binormal B(S)
        if rule.tremor_amp_p > 0.0:
            s_wave = arc_s / max(style_spec.tremor_wavelength_p * p_med, 1e-6)
            disp = (rule.tremor_amp_p * p_med) * _bandlimited_1d_noise(s_wave, ch.phase_seed)
            pts = pts + disp[:, None] * binrm

        m_len = len(pts)
        if m_len < 2:
            continue
        pts_batch_list.append(pts)
        nrm_batch_list.append(nrm)
        prepared_items.append(
            (ch, rule, is_canonical, pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum, (b_off, b_off + m_len))
        )
        b_off += m_len

    has_prev = bool(getattr(temporal_state, "prev_3d_initialized", False))
    prev_alpha_map = getattr(temporal_state, "prev_3d_alpha", {})
    next_alpha_map: dict[int, float] = {}
    fading_ids = set()
    if not prepared_items:
        if temporal_state is not None:
            temporal_state.prev_3d_alpha = next_alpha_map
            temporal_state.prev_3d_initialized = True
        return _finish_expressive(plan, style_spec, image_space_result, viewport_scale, lighting)

    pts_batch = np.concatenate(pts_batch_list, axis=0)
    nrm_batch = np.concatenate(nrm_batch_list, axis=0)
    margin = None
    occlusion_args = {}
    if isinstance(hr, SurfaceCoupledHorizonRenderer):
        margin = np.full(len(pts_batch), -np.inf)
        occlusion_args["depth_margin_p"] = margin
    occ_batch, ndotv_batch = hr.compute_point_occlusion_and_ndotv(
        pts_batch, view, geom_buf, normals=nrm_batch, **occlusion_args)

    local_density = None
    if expressive and image_space_result is not None and (
            any(r.isolation_boost for r in style_spec.level_rules.values()) or style_spec.role_overrides):
        coverage = getattr(image_space_result, "backbone_cov_mask", None)
        if coverage is not None:
            local_density = np.minimum(1., 4.*cv2.blur(coverage.astype(np.float32), (21, 21)))
    promotion_weights = []
    for ch, rule, is_canonical, pts, tan, binrm, nrm, arc_s, ao, dark_rgb, blum, (s0_b, s1_b) in prepared_items:
        is_occ_raw = occ_batch[s0_b:s1_b]
        ndotv = ndotv_batch[s0_b:s1_b]

        xc = pts @ R.T + t
        zc = xc[:, 2]
        u_px = view.fx * xc[:, 0] / np.maximum(zc, 1e-4) + view.cx
        v_px = view.fy * xc[:, 1] / np.maximum(zc, 1e-4) + view.cy
        in_frustum = (zc > 0.18) & (u_px >= -16.0) & (u_px <= w_img + 16.0) & (v_px >= -16.0) & (v_px <= h_img + 16.0)
        if not np.any(in_frustum):
            continue

        ui = np.clip(np.rint(u_px).astype(np.int32), 0, w_img - 1)
        vi = np.clip(np.rint(v_px).astype(np.int32), 0, h_img - 1)
        dz_p = (zc - geom_buf.depth[vi, ui]) / p_med

        # Optional X-ray dashed construction pass for occluded canonical shapes
        if (ch.chain_id in structural_xrays
                or not style_spec.xray_h12_structural and style_spec.xray_occluded_canonical and is_canonical):
            xray_mask = in_frustum & is_occ_raw
            if int(np.sum(xray_mask)) >= 2:
                s_norm_x = arc_s / p_med
                dash_on = np.mod(s_norm_x, 9.0) < 5.0
                xray_runs_mask = xray_mask & dash_on
                idx_x = np.flatnonzero(xray_runs_mask)
                if len(idx_x) >= 2:
                    splits_x = np.where(np.diff(idx_x) > 1)[0] + 1
                    uv_all = np.stack([u_px, v_px], axis=1)
                    x_col = np.repeat(np.asarray(style_spec.xray_ink_rgb, dtype=np.float64)[None, :], len(pts), axis=0)
                    for r_x in np.split(idx_x, splits_x):
                        if len(r_x) >= 2:
                            plan.xray_ribbons.append(
                                VisibleStrokeRibbon(
                                    chain_id=ch.chain_id,
                                    cole_category=ch.cole_category,
                                    role=ch.role,
                                    layer_tag="XRAY_CANONICAL",
                                    uv=uv_all[r_x],
                                    width_px=np.full(len(r_x), style_spec.xray_width_px * viewport_scale),
                                    rgb=x_col[r_x],
                                    alpha=np.full(len(r_x), style_spec.xray_opacity * ch.ink_weight),
                                    depth=zc[r_x],
                                    halo_width_px=0.0,
                                    is_closed=False,
                                )
                            )

        if not rule.enabled:
            continue

        # 1D carrier-wise hysteresis visibility
        vis_raw = in_frustum & ~is_occ_raw
        depth_fade = 1.
        if margin is not None and ch.cole_category != "EXTERIOR_SILHOUETTE":
            depth_fade = 1. - _smoothstep(-1.4, 2.2, margin[s0_b:s1_b])
            vis_raw |= in_frustum & (depth_fade > 0.)
        vis_hyst = compute_hysteresis_visibility(
            raw_vis=vis_raw,
            dz_p=dz_p,
            ndotv=ndotv,
            arc_s=arc_s,
            p_med=p_med,
            max_gap_p=style_spec.hysteresis_gap_p,
            is_closed_loop=ch.is_closed_loop,
        )
        vis_hyst *= depth_fade
        static_temporal = temporal_state is not None and ch.role not in ("DYNAMIC_HORIZON", "DYNAMIC_SUGGESTIVE")
        prev_op = prev_alpha_map.get(ch.chain_id, 0.)
        can_fade = static_temporal and has_prev and prev_op >= .06
        disappeared = np.max(vis_hyst) <= .05
        if disappeared and not can_fade:
            continue

        # Continuous grazing envelope G_k(N . v)
        grazing_w = np.ones(len(pts), dtype=np.float64)
        grazing_a = np.ones(len(pts), dtype=np.float64)
        if ch.view_mode == "HORIZON_CONTOUR":
            sig_g = max(ch.grazing_sigma, 0.18)
            grazing_a = np.exp(-0.65 * np.square(np.abs(ndotv) / sig_g))
        elif (
            style_spec.coaxial_silhouette_fade
            and ch.role == "CANONICAL_COAXIAL_ARC"
            and ch.cole_category != "EXTERIOR_SILHOUETTE"
        ):
            ss_g = _smoothstep(0.02, 0.24, np.maximum(0.0, ndotv))
            grazing_w = 0.35 + 0.65 * ss_g
            grazing_a = 0.22 + 0.78 * ss_g

        uv_raw = np.stack([u_px, v_px], axis=1)
        kappa_2d, out_n2d = _compute_screen_curvature_and_normal(uv_raw, pts, nrm, view)

        # Programmable stroke width equation w_k(S, v)
        persp = np.clip(np.power(z_ref / np.maximum(zc, 0.15), style_spec.persp_scale_exp), 0.58, 1.52)

        if ch.is_closed_loop or (rule.taper_in_p <= 0.0 and rule.taper_out_p <= 0.0):
            taper_env = np.ones(len(pts), dtype=np.float64)
        else:
            L_tot = max(float(arc_s[-1]), 1e-6)
            t_in = (
                np.power(np.clip(arc_s / max(rule.taper_in_p * p_med, 1e-6), 0.0, 1.0), rule.taper_power)
                if rule.taper_in_p > 0.0
                else np.ones(len(pts))
            )
            t_out = (
                np.power(np.clip((L_tot - arc_s) / max(rule.taper_out_p * p_med, 1e-6), 0.0, 1.0), rule.taper_power)
                if rule.taper_out_p > 0.0
                else np.ones(len(pts))
            )
            taper_raw = np.minimum(t_in, t_out)
            min_taper = rule.min_taper_frac
            if not expressive and ch.cole_category == "SHARP_CREASE" and arc_s[-1] < 24. * p_med:
                min_taper = max(min_taper, .72)
            taper_env = min_taper + (1. - min_taper) * taper_raw

        ndotl = np.sum(nrm * light_dir[None, :], axis=1)
        ndotg = np.sum(nrm * cues.gravity_up[None, :], axis=1)
        shade_weight = np.clip(
            1.0
            + style_spec.light_weight_gain * (1.0 - np.maximum(0.0, ndotl))
            + style_spec.cavity_ao_gain * ao
            - style_spec.gravity_weight_gain * ndotg,
            0.62,
            1.72,
        )
        curv_weight = 1.0 + style_spec.curvature_weight_gain * np.tanh(8.0 * kappa_2d)

        if not expressive and ch.cole_category == "SHARP_CREASE" and (is_dense_net or arc_s[-1] < 22. * p_med):
            shade_weight = 1. + .35 * (shade_weight - 1.)
            curv_weight = 1. + .30 * (curv_weight - 1.)
        elif not expressive and is_dense_net and ch.cole_category == "EXTERIOR_SILHOUETTE":
            shade_weight = 1. + .55 * (shade_weight - 1.)

        # Level-specific geometric salience boosts (C2 depth jump, C3 dihedral angle)
        level_geom_scale = 1.0
        if ch.cole_category == "OCCLUDING_CONTOUR" and ch.depth_jump_rel > 0.0:
            level_geom_scale = 0.82 + 0.36 * math.tanh(ch.depth_jump_rel / 0.045)
        elif ch.cole_category == "SHARP_CREASE" and ch.dihedral_deg > 0.0:
            level_geom_scale = 0.85 + 0.30 * min(1.35, (ch.dihedral_deg / 90.0) ** 0.6)

        width = rule.width_px * level_geom_scale
        opacity = rule.opacity
        if not expressive and ch.role == "H12_OBSERVED" and ch.cole_category == "SHARP_CREASE":
            width *= .80
            opacity *= .86
        elif not expressive and is_dense_net and ch.cole_category == "SHARP_CREASE":
            width *= .72
        if ch.role == "DYNAMIC_HORIZON":
            full_salience = .95 if ch.cole_category == "EXTERIOR_SILHOUETTE" else .89
            opacity *= min(1., ch.cole_salience / full_salience)
        halo = rule.halo_width_px
        w_sil = 0.0
        if not expressive and view_g1_weights and ch.cole_category != "EXTERIOR_SILHOUETTE" and ch.role not in ("DYNAMIC_HORIZON", "DYNAMIC_SUGGESTIVE"):
            w_sil = max((view_g1_weights.get(cid, 0.0) for cid in ch.curve_ids), default=0.0)
        if w_sil > 0.01:
            target = style_spec.effective_rule_for_curve("EXTERIOR_SILHOUETTE", ch.role)
            width += w_sil * (target.width_px - width)
            opacity += w_sil * (target.opacity - opacity)
            halo += w_sil * (target.halo_width_px - halo)

        w_px = (
            width
            * viewport_scale
            * persp
            * taper_env
            * grazing_w
            * shade_weight
            * curv_weight
        )
        if expressive:
            if rule.isolation_boost and local_density is not None:
                w_px *= 1. + rule.isolation_boost * (1. - local_density[vi, ui])
            uv_shifted = uv_raw
            w_px = np.clip(w_px, *style_spec.width_limits(rule, viewport_scale))
        else:
            w_px = np.clip(w_px, 0.28 * viewport_scale, 7.5 * viewport_scale)
            uv_shifted = uv_raw + (rule.outward_shift_frac * 0.5 * w_px)[:, None] * out_n2d
            w_px *= 0.46 + 0.54*ch.ink_weight

        # Programmable stroke color C(S)
        base_ink = np.repeat(np.asarray(rule.ink_rgb, dtype=np.float64)[None, :], len(pts), axis=0)
        if rule.color_mode == "self_albedo":
            # Darken darker-side SH0 albedo for harmonious material-tinted ink (terracotta, umber, forest green)
            col_rgb = np.clip(dark_rgb * rule.albedo_darken_factor, 0.04, 0.78)
        elif rule.color_mode == "cavity_shaded":
            # Darken recessed cavities and slightly warm/lighten sunlit convex creases
            cav_factor = np.clip(1.0 - 0.35 * ao + 0.22 * np.maximum(0.0, ndotl), 0.55, 1.35)[:, None]
            col_rgb = np.clip(base_ink * cav_factor, 0.02, 0.96)
        elif rule.color_mode == "white_glint":
            col_rgb = base_ink.copy()
        else:
            col_rgb = base_ink.copy()

        # Atmospheric depth perspective fade toward paper tone (except white glints)
        if style_spec.aerial_fade_strength > 0.0 and rule.color_mode != "white_glint":
            dist_rel = np.clip((zc - z_ref) / max(0.85 * z_ref, 0.25), 0.0, 1.0)
            fade = (style_spec.aerial_fade_strength * dist_rel)[:, None]
            col_rgb = (1.0 - fade) * col_rgb + fade * paper_arr[None, :]

        # Self-similar 3D arc-length dry-brush / paper modulation
        s_norm = arc_s / p_med
        paper_mod = _self_similar_paper_modulation(
            s_norm=s_norm,
            z_cam=zc,
            z_ref=z_ref,
            phase_seed=ch.phase_seed,
            dry_brush_strength=rule.dry_brush_strength if rule.stroke_mode == "dry_brush" else 0.0,
        )

        alpha_s = np.clip(opacity * vis_hyst * grazing_a * paper_mod, 0.0, 1.0)

        # Dispatch by stroke_mode
        if rule.stroke_mode == "stipple":
            if ch.cole_category == "SHADING_DETAIL_LINE" and ch.detail_subrole == "SPECULAR_GLINT":
                continue
            # 3D arc-length-locked stippling weighted by shadow & cavity occlusion
            spacing_world = max(rule.stipple_spacing_p * p_med, 0.8 * p_med)
            n_dots = int(math.floor(float(arc_s[-1]) / spacing_world))
            if n_dots >= 1 and len(arc_s) >= 2:
                j_idx = np.arange(n_dots, dtype=np.int64)
                jitter = 0.32 * _bandlimited_1d_noise(j_idx.astype(np.float64) * 0.77, ch.phase_seed + 5.1)
                s_stations = np.clip((j_idx.astype(np.float64) + 0.5 + jitter) * spacing_world, 0.0, float(arc_s[-1]))
                k_near = np.clip(np.searchsorted(arc_s, s_stations), 0, len(arc_s) - 1)
                for st_i, ki in enumerate(k_near):
                    if alpha_s[ki] < 0.18 or not in_frustum[ki]:
                        continue
                    # Probability / density gate driven by shadow + cavity AO
                    darkness_drive = 0.38 + 0.45 * (1.0 - max(0.0, float(ndotl[ki]))) + 0.45 * float(ao[ki])
                    gate_val = 0.5 + 0.5 * float(
                        _bandlimited_1d_noise(np.array([float(st_i) * 1.37]), ch.phase_seed + 31.7)[0]
                    )
                    if gate_val > darkness_drive or (ch.cole_category == "SHADING_DETAIL_LINE" and darkness_drive < .45):
                        continue
                    rad = float(np.clip(0.52 * w_px[ki] * (0.75 + 0.45 * darkness_drive), 0.45 * viewport_scale, 2.4 * viewport_scale))
                    plan.stipple_dots.append(
                        StippleDot2D(
                            chain_id=ch.chain_id,
                            cole_category=ch.cole_category,
                            uv=(float(uv_shifted[ki, 0]), float(uv_shifted[ki, 1])),
                            radius_px=rad,
                            rgb=(float(col_rgb[ki, 0]), float(col_rgb[ki, 1]), float(col_rgb[ki, 2])),
                            alpha=float(alpha_s[ki] * ch.ink_weight),
                            depth=float(zc[ki]),
                        )
                    )
            continue

        if rule.stroke_mode == "glint":
            # Select view-dependent glossy highlights or bright-side specular ridges
            v_unit = view.cam_center[None, :] - pts
            v_unit /= np.maximum(np.linalg.norm(v_unit, axis=1, keepdims=True), 1e-9)
            half_vec = v_unit + light_dir[None, :]
            half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-9)
            spec_lobe = np.power(np.maximum(0.0, np.sum(nrm * half_vec, axis=1)), 4.0)
            is_spec = (ch.photometric_stationarity < 0.72) | (blum > 0.48) | (spec_lobe > 0.42)
            if ch.cole_category == "SHADING_DETAIL_LINE":
                if ch.detail_subrole == "MICRO_TEXTURE_SHADING":
                    continue
                if ch.detail_subrole == "SPECULAR_GLINT":
                    is_spec = True
                    alpha_s = np.minimum(1., alpha_s * 1.15)
            active_mask = (alpha_s > 0.12) & in_frustum & is_spec
            target_list = plan.glint_ribbons
            layer_tag = "C6_GLINT"
        elif rule.stroke_mode == "dashed":
            dash_mask = np.mod(s_norm, rule.dash_period_p) < (rule.dash_duty * rule.dash_period_p)
            active_mask = (alpha_s > 0.08) & in_frustum & dash_mask
            target_list = plan.ribbons_by_category[ch.cole_category]
            layer_tag = ch.cole_category
        else:
            active_mask = (alpha_s > 0.08) & in_frustum
            target_list = plan.ribbons_by_category[ch.cole_category]
            layer_tag = ch.cole_category

        fade_op = None
        # A surviving isolated vertex cannot emit a ribbon either.
        if can_fade and (disappeared or not np.any(active_mask[:-1] & active_mask[1:])):
            fade_op = max(0., prev_op - .20)
            if fade_op < .04 or in_frustum.sum() < 2:
                continue
            active_mask = in_frustum
            if margin is not None:
                local_margin = margin[s0_b:s1_b]
                near_mask = in_frustum & (local_margin <= 12.)
                if np.percentile(local_margin[in_frustum], 25) <= 10. and np.any(near_mask[:-1] & near_mask[1:]):
                    active_mask = near_mask
                elif prev_op < .26:
                    continue
        if expressive and ch.cole_category in ("OCCLUDING_CONTOUR", "SHARP_CREASE"):
            active_mask &= ~occupied[vi, ui]
            if owner.isolated:
                active_mask &= owner.paint_fg[vi, ui]
            elif core is not None:
                active_mask &= core[vi, ui]
        idx_vis = np.flatnonzero(active_mask)
        if len(idx_vis) < 2:
            continue

        # A newly visible observed span must survive a second frame before
        # fading in. Zero records a pending sighting, never a drawable ribbon.
        # Existing chains and the initial frame keep their normal visibility.
        if static_temporal and has_prev and ch.role == "H12_OBSERVED" and ch.chain_id not in prev_alpha_map:
            if np.any(active_mask[:-1] & active_mask[1:]):
                next_alpha_map[ch.chain_id] = 0.
            continue
        splits = np.where(np.diff(idx_vis) > 1)[0] + 1
        runs = np.split(idx_vis, splits)
        full_closed = ch.is_closed_loop and len(runs) == 1 and len(runs[0]) == len(pts)

        if w_sil > 0.01 and any(len(run) >= 2 for run in runs):
            promotion_weights.append(w_sil)
        ribbon_alpha = alpha_s * ch.ink_weight
        if fade_op is not None:
            ribbon_alpha = np.full(len(pts), fade_op)
            fading_ids.add(ch.chain_id)
        for run in runs:
            if len(run) < 2:
                continue
            if expressive and not _long_enough(uv_shifted[run], rule, viewport_scale):
                continue
            w_run = w_px[run].copy()
            # Soft micro-taper at visibility break ends when a chain splits mid-way
            if not full_closed and len(run) >= 5 and rule.taper_in_p > 0.0:
                if run[0] > 0:
                    w_run[:2] *= np.array([0.55, 0.82])
                if run[-1] < len(pts) - 1:
                    w_run[-2:] *= np.array([0.82, 0.55])

            if expressive:
                w_run = np.clip(w_run, *style_spec.width_limits(rule, viewport_scale))
            rib = VisibleStrokeRibbon(
                boundary_role="INTERIOR" if expressive and ch.cole_category == "OCCLUDING_CONTOUR" else "",
                chain_id=ch.chain_id,
                cole_category=ch.cole_category,
                role=ch.role,
                layer_tag=layer_tag,
                uv=uv_shifted[run],
                width_px=w_run,
                rgb=col_rgb[run],
                alpha=ribbon_alpha[run],
                depth=zc[run],
                halo_width_px=halo * viewport_scale * ch.ink_weight,
                is_closed=full_closed,
                view_silhouette=w_sil > .01,
            )
            if bg_dt is not None and _on_backdrop(rib, bg_dt, viewport_scale):
                continue
            if expressive and rule.overstroke_p > 0 and _architectural_run(ch, p_med):
                extension = _extension_length(ch, rule, p_med)
                distance = np.minimum(arc_s[run], arc_s[-1]-arc_s[run])
                if distance.min() < extension:
                    rib.width_px *= .25 + .75*np.clip(distance/extension, 0., 1.)
                    plan.overstroke_count += 1
            if expressive and ch.cole_category == "SHARP_CREASE" and plan.surface_paint_plan is not None:
                rib.surface_sign = float(np.where(ao[run] > .45, -1., min(1., ch.dihedral_deg/60.)).mean())
            target_list.append(rib)
            if halo > 0.0 and (w_sil > 0.01 or layer_tag in {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"}):
                plan.halo_ribbons.append(rib)

    if not expressive:
        _indicate_secondary_ribbons(plan, image_space_strokes, fading_ids)
    elif len(plan.xray_ribbons) > 420:
        plan.xray_ribbons.sort(key=lambda r: -cv2.arcLength(r.uv.astype(np.float32), False))
        del plan.xray_ribbons[420:]
    if temporal_state is not None:
        by_chain = {}
        for ribbons in plan.ribbons_by_category.values():
            for ribbon in ribbons:
                if ribbon.role.startswith("IMAGE_SPACE_") or ribbon.role in ("DYNAMIC_HORIZON", "DYNAMIC_SUGGESTIVE"):
                    continue
                by_chain.setdefault(ribbon.chain_id, []).append(ribbon)
        for cid, ribs in by_chain.items():
            curr_op = float(np.mean(np.concatenate([r.alpha for r in ribs])))
            if has_prev and cid not in fading_ids:
                prev_op = float(prev_alpha_map.get(cid, 0.))
                ema_op = .35 * curr_op + .65 * prev_op
                target_op = float(np.clip(ema_op, max(0., prev_op - .20), min(1., prev_op + .20)))
                gain = target_op / max(curr_op, 1e-6)
                for ribbon in ribs:
                    ribbon.alpha = np.clip(ribbon.alpha * gain, 0., 1.)
                curr_op = float(np.mean(np.concatenate([r.alpha for r in ribs])))
            next_alpha_map[cid] = curr_op
        temporal_state.prev_3d_alpha = next_alpha_map
        temporal_state.prev_3d_initialized = True
    plan.view_promoted_chain_count = sum(w >= 0.50 for w in promotion_weights)
    plan.mean_view_promotion_weight = float(np.mean(promotion_weights)) if promotion_weights else 0.0
    return _finish_expressive(plan, style_spec, image_space_result, viewport_scale, lighting)
