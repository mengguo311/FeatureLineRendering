"""Run fresh stock-renderer alignment and object-space perception on real inputs."""

from collections import Counter
import json
import sys
import cv2
import numpy as np
from brep_unified import BRepConfig, disentangle_object_space_edges, perceive_brep_entities
from brep_unified.scene_loader import load_scene_bundle, render_gaussian_cloud_gpu
from brep_unified.schema_and_io import ROOT, resolve_write_path


def run(scene):
    b = load_scene_bundle(scene, 3, 2)
    shifts = {}
    windowed_shifts = {}
    for v in b.eval_views:
        pred, _ = render_gaussian_cloud_gpu(b.cloud, v)
        shift, _ = cv2.phaseCorrelate(v.rgb.mean(2).astype("f"), pred.mean(2).astype("f"))
        shifts[v.view_name] = float(np.linalg.norm(shift))
        window = cv2.createHanningWindow((v.width, v.height), cv2.CV_32F)
        gray = lambda x: cv2.cvtColor(x.astype("f"), cv2.COLOR_RGB2GRAY)
        offset, _ = cv2.phaseCorrelate(gray(v.rgb), gray(pred), window)
        windowed_shifts[v.view_name] = float(np.linalg.norm(offset))
    config = BRepConfig()
    curves = disentangle_object_space_edges(b.cloud, b.v05_network, b.train_views, config)
    graph = perceive_brep_entities(b.cloud, curves, b.v05_network, b.train_views, config, b.stem_graph)
    counts = Counter(e.archetype for e in graph.entities)
    report = dict(
        scene=scene,
        train=[v.view_name for v in b.train_views],
        shifts_px=shifts,
        windowed_shifts_px=windowed_shifts,
        rows=len(b.cloud.means),
        curves=len(curves),
        entities=counts,
        attachments=len(graph.petiole_attachments),
        shared_creases=len(graph.shared_creases),
    )
    print(json.dumps(report), flush=True)
    resolve_write_path(ROOT / "outputs" / (scene + "_smoke.json")).write_text(
        json.dumps(report, indent=2)
    )
    assert max(*shifts.values(), *windowed_shifts.values()) <= 0.20
    assert counts["FREEFORM_CURVE_PATCH"]
    if b.stem_graph is not None:
        assert (
            counts["BRANCHING_STEM_GRAPH"] == 1
            and len(graph.petiole_attachments) == counts["FREEFORM_CURVE_PATCH"]
        )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["ficus", "cotton_rose", "scan24"]:
        run(name)
