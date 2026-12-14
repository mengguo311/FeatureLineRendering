"""Shared Stage 6 identity, topology and observation certificate accounting."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

ARCHITECTURAL_APERTURE = "ARCHITECTURAL_APERTURE"
SOLID_BOX_FACE = "SOLID_BOX_FACE"
PLANAR_FRAME = "PLANAR_FRAME"
OPEN_FRAME = "OPEN_FRAME"
REPEATED_GRID = "REPEATED_GRID"
COAXIAL_REVOLUTION_RIM = "COAXIAL_REVOLUTION_RIM"
STANDALONE_CIRCLE_ARC = "STANDALONE_CIRCLE_ARC"
PARALLEL_BEAM_RAIL = "PARALLEL_BEAM_RAIL"

ANCHOR_ROLES = frozenset({
    "CANONICAL_COAXIAL_ARC", "CANONICAL_CIRCLE_ARC", "CANONICAL_RECTANGLE_EDGE",
    "CANONICAL_MUNTIN", "CANONICAL_WINDOW_MUNTIN", "CANONICAL_ARCH",
    "CANONICAL_PLANAR_ARC", "CANONICAL_FRAME_EDGE", "CANONICAL_BEAM_RAIL",
})


def is_certified_structural_anchor(curve, net=None) -> bool:
    """Legacy packages encode certification in the installed role alone."""
    return curve.role in ANCHOR_ROLES


def subtype(curve) -> str:
    return curve.metadata.get("canonical_subtype") or curve.canonical_subtype


def remap_members(records, old_to_new):
    """A guide may produce zero, one or several finite fitted intervals."""
    result = []
    for record in records:
        item = deepcopy(record)
        if isinstance(item, dict) and "member_curve_ids" in item:
            ids = [cid for old in item["member_curve_ids"] for cid in old_to_new.get(int(old), ())]
            if not ids:
                continue
            item["member_curve_ids"] = list(dict.fromkeys(ids))
        result.append(item)
    return result


def validate_canonical_integrity(net) -> dict[str, Any]:
    """Audit live IDs (including ID reuse), actual incidence and worst per-run bounds."""
    anchors = {i: c for i, c in net.curves.items() if is_certified_structural_anchor(c)}
    stale = 0
    for records, rings in ((net.coaxial_families, True), (net.planar_patches, False)):
        for rec in records:
            if not isinstance(rec, dict):
                continue
            for i in rec.get("member_curve_ids", ()):
                c = net.curves.get(int(i))
                if c is None:
                    stale += 1
                    continue
                if rings:
                    wrong_type = c.role != "CANONICAL_COAXIAL_ARC" or subtype(c) not in ("", COAXIAL_REVOLUTION_RIM)
                    wrong_family = ("family_id" in rec and "canonical_family_id" in c.metadata
                                    and c.metadata["canonical_family_id"] != rec["family_id"])
                    stale += int(wrong_type or wrong_family)
                elif "plane_id" in rec and "plane_id" in c.metadata:
                    stale += int(c.metadata["plane_id"] != rec["plane_id"])
    incidence = {}
    for i, c in net.curves.items():
        for nid in (c.start_node_id, c.end_node_id):
            if nid in net.nodes:
                incidence.setdefault(nid, []).append(i in anchors)
    metrics = [c.metadata.get("canonical_fit_metrics", {}) for c in anchors.values()]
    fitted = sum(c.canonical_fit_mode == "observation_fitted" for c in anchors.values())
    varied = sum(bool(np.max(np.linalg.norm(c.ribbon.control_normals - c.ribbon.control_normals[:1], axis=1)) > 1e-4)
                 for c in anchors.values() if c.ribbon is not None and len(c.ribbon.control_normals))
    return {
        "canonical_curves": len(anchors),
        "stale_family_ids": stale,
        "shared_canonical_noncanonical_junctions": sum(any(v) and not all(v) for v in incidence.values()),
        "degree_1_junction_t": sum(len(v) == 1 and net.nodes[i].kind == "JUNCTION_T" for i, v in incidence.items()),
        "deformed_count": fitted, "preserved_count": len(anchors) - fitted,
        "deformed_ratio": fitted / max(len(anchors), 1),
        "max_disp_p": max((m.get("max_disp_p", 0.) for m in metrics), default=0.),
        "p95_disp_p": max((m.get("p95_disp_p", 0.) for m in metrics), default=0.),
        "normal_diversity_ratio": varied / max(len(anchors), 1),
    }
