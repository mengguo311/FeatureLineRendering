"""Paired projections on frozen v04 stations, rays and measured left/right boundaries."""

import numpy as np


def score(m, xyz, radius, obs, cameras):
    es, t = obs["edge"], obs["t"][:, None]
    nodes = m["edge_nodes"][es]
    delta = xyz[nodes] - m["node_xyz"][nodes]
    pred = obs["xyz"] + (1 - t) * delta[:, 0] + t * delta[:, 1]
    cx = np.zeros(len(es))
    scale = obs["px_per_world"].copy()
    for i, c in enumerate(cameras):
        mask = obs["cam"] == i
        rot = c.world_to_camera[:3, :3]
        X = pred[mask] @ rot.T + c.world_to_camera[:3, 3]
        uv = X[:, :2] / X[:, 2:] * c.focal + c.principal
        n = obs["n2d"][mask]
        cx[mask] = ((uv - obs["uv"][mask]) * n).sum(1)
        # Project a circular section onto the original measured scanline normal.
        perp = obs["world_perp_dir"][mask] @ rot.T
        if not np.any(delta[mask]):
            continue
        scale[mask] = abs(
            (c.focal * (perp[:, :2] - X[:, :2] / X[:, 2:] * perp[:, 2:]) / X[:, 2:] * n).sum(1)
        )
    error = (radius[es, 0] * (1 - t[:, 0]) + radius[es, 1] * t[:, 0]) * scale - obs["target_radius_px"]
    off = cx - obs["center_offset_px"]
    residuals = dict(width=abs(error), center=abs(off), edge=(abs(off - error) + abs(off + error)) / 2)
    result = {k: float(x.mean()) for k, x in residuals.items()}
    result.update(
        {
            "equal_camera_"
            + k: float(np.mean([x[obs["cam"] == c].mean() for c in np.unique(obs["cam"])]))
            for k, x in residuals.items()
        }
    )
    result["profiles"] = len(es)
    return result


def projected_mesh_boundaries(vertices, faces, obs, cameras):
    """Supplementary exterior contour check, including contact-flattened rings.

    Intersect every projected triangle with each original cross-section scanline.
    Merge overlapping intervals, then measure the silhouette interval containing
    the station. Merged branches can extend beyond the original sampling window.
    """
    errors = np.full(len(obs["station"]), np.nan)
    missing = 0
    clipped = 0
    for j, view in enumerate(cameras):
        cam = vertices @ view.world_to_camera[:3, :3].T + view.world_to_camera[:3, 3]
        if (cam[:, 2] <= 0).any():
            raise ValueError("Cannot project a mesh crossing the camera plane")
        tri = (cam[:, :2] / cam[:, 2:] * view.focal + view.principal)[faces]
        lo, hi = tri.min(1), tri.max(1)
        for i in np.flatnonzero(obs["cam"] == j):
            center = obs["uv"][i]
            axis = obs["n2d"][i]
            extent = 24 * np.abs(axis)
            use = ((hi >= center - extent) & (lo <= center + extent)).all(1)
            pts = tri[use] - center
            along = pts @ axis
            height = pts @ np.array([-axis[1], axis[0]])
            ha = np.roll(height, -1, axis=1)
            xa = np.roll(along, -1, axis=1)
            cross = (height >= 0) != (ha >= 0)
            u = np.divide(height, height - ha, out=np.zeros_like(height), where=cross)
            cut = along + u * (xa - along)
            begins = np.where(cross, cut, np.inf).min(1)
            ends = np.where(cross, cut, -np.inf).max(1)
            merged = []
            for k in np.argsort(begins):
                if begins[k] > ends[k] or begins[k] > 24:
                    break
                if not merged or merged[-1][1] + 1e-8 < begins[k]:
                    merged.append([begins[k], ends[k]])
                else:
                    merged[-1][1] = max(merged[-1][1], ends[k])
            interval = next((ab for ab in merged if ab[0] <= 0 <= ab[1]), None)
            if interval is None:
                missing += 1
                continue
            clipped += int(interval[0] < -24 or interval[1] > 24)
            left = abs(max(-24, interval[0]) + obs["d_minus_px"][i])
            right = abs(min(24, interval[1]) - obs["d_plus_px"][i])
            errors[i] = (left + right) * 0.5
    covered = np.isfinite(errors)
    return (
        dict(
            center_covered=int(covered.sum()),
            center_missed=missing,
            window_clipped=clipped,
            edge_mae_on_covered_px=float(errors[covered].mean()) if covered.any() else None,
        ),
        errors,
    )
