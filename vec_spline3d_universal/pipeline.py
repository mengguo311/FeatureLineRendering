"""Top-level zero-tuning universal 4-stage 3D curve-network reconstruction pipeline."""

from __future__ import annotations

import time
from typing import Any

import torch

from .multimodal_data import MultiModalSceneBundle
from .radegs_backend import IS_NATIVE_RADEGS
from .schema import CurveNetwork3D
from .stage1_epipolar_triangulate import run_stage1_epipolar_triangulate
from .stage2_mdl_carrier_cover import run_stage2_mdl_carrier_cover
from .stage3_carrier_topology import run_stage3_carrier_topology
from .stage4_carrier_ba import run_stage4_carrier_ba


def run_universal_pipeline(
    bundle: MultiModalSceneBundle,
    device: torch.device,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Run the identical scene-agnostic 4-stage pipeline on any MultiModalSceneBundle."""
    t0 = time.time()

    t1 = time.time()
    ridges, evaluator, s1_stats = run_stage1_epipolar_triangulate(bundle, device=device)
    s1_stats["wall_seconds"] = round(time.time() - t1, 2)

    t2 = time.time()
    curves_s2, carriers_s2, s2_stats = run_stage2_mdl_carrier_cover(ridges, bundle, evaluator)
    s2_stats["wall_seconds"] = round(time.time() - t2, 2)

    t3 = time.time()
    net_s3, s3_stats = run_stage3_carrier_topology(curves_s2, carriers_s2, bundle, evaluator)
    s3_stats["wall_seconds"] = round(time.time() - t3, 2)

    t4 = time.time()
    net_final, s4_stats = run_stage4_carrier_ba(net_s3, bundle, evaluator, device=device)
    s4_stats["wall_seconds"] = round(time.time() - t4, 2)

    diagnostics = {
        "total_wall_seconds": round(time.time() - t0, 2),
        "radegs_backend": {"is_native_cuda_radegs": bool(IS_NATIVE_RADEGS)},
        "stage1_epipolar_triangulation": s1_stats,
        "stage2_mdl_carrier_cover": s2_stats,
        "stage3_carrier_topology": s3_stats,
        "stage4_carrier_ba": s4_stats,
        "final_summary": net_final.summary_stats(),
    }
    net_final.metadata["pipeline_diagnostics"] = diagnostics
    return net_final, diagnostics
