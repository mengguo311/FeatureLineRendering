"""Frozen station selection and alpha sampling from the retained tubes protocol."""

import numpy as np
from scipy.ndimage import map_coordinates


def runs(data):
    """Ordered physical polylines, splitting where the source provenance switches."""
    edges = data["edge_nodes"]
    path_ids, link_ids = data["edge_path_id"], data["edge_link_id"]
    keys = np.where(path_ids >= 0, path_ids, -2 - link_ids)
    for k in np.unique(keys):
        ids = np.flatnonzero(keys == k)
        ids = ids[np.argsort(data["edge_vertex_index"][ids], kind="stable")]
        separate = (edges[ids[:-1], 1] != edges[ids[1:], 0]) | (
            data["edge_kind"][ids[:-1]] != data["edge_kind"][ids[1:]]
        )
        yield from np.split(ids, 1 + np.flatnonzero(separate))


def candidate_cross_sections(data, spacing=5.0):
    """Sample an axis every 5p. Include a flank 2p along the same run on each side for consistency."""
    prior_xyz = data["edge_rest_xyz"]
    p = data["p_med"]
    edges, values, centers, tangents = [], [], [], []
    for ids in runs(data):
        if data["edge_group"][ids[0]] != 1 or data["edge_kind"][ids[0]] != 0:
            continue
        delta = prior_xyz[ids, 1] - prior_xyz[ids, 0]
        lengths = np.linalg.norm(delta, axis=1)
        arc = np.r_[0.0, lengths.cumsum()]
        stations = np.arange(2.5 * p, arc[-1] - 2.1 * p, spacing * p)
        if not len(stations):
            continue
        xs = (stations[:, None] + np.array([-2.0, 0.0, 2.0]) * p).ravel()
        i = np.searchsorted(arc, xs, side="right") - 1
        t = (xs - arc[i]) / lengths[i]
        centers.extend((prior_xyz[ids[i], 0] + t[:, None] * delta[i]).reshape(-1, 3, 3))
        # Estimate tangents over a 2p support to avoid instability at tiny attachment subedges.
        axis = np.r_[prior_xyz[ids, 0], prior_xyz[ids[-1], 1:2]]
        chords = np.stack(
            [np.interp(xs + p, arc, c) - np.interp(xs - p, arc, c) for c in axis.T], axis=1
        )
        tangents.extend(
            (chords / np.maximum(np.linalg.norm(chords, axis=1, keepdims=True), 1.0e-12)).reshape(
                -1, 3, 3
            )
        )
        edges.extend(ids[i].reshape(-1, 3)[:, 1])
        values.extend(t.reshape(-1, 3)[:, 1])
    return np.asarray(edges), np.asarray(values), np.asarray(centers), np.asarray(tangents)


def crossing(alpha, offsets):
    """Subpixel half-alpha crossing followed by two clear background pixels."""
    low = alpha < 0.5
    j = low.argmax(axis=1)
    row = np.arange(len(j))
    j = np.clip(j, 1, len(offsets) - 5)
    interp = (alpha[row, j - 1] - 0.5) / np.maximum(alpha[row, j - 1] - alpha[row, j], 1.0e-8)
    radius_px = offsets[j - 1] + np.clip(interp, 0.0, 1.0) * (offsets[j] - offsets[j - 1])
    # The closest opaque point lies no more than 1 px inside the boundary. The background
    # must reach .18 within 1 px, then remain clear for at least one more pixel.
    clear = np.max(np.stack([alpha[row, j + k] for k in (2, 3, 4)], axis=1), axis=1) <= 0.18
    valid = (
        low.any(axis=1)
        & (j > 1)
        & (j < len(offsets) - 5)
        & (alpha[row, np.maximum(j - 2, 0)] >= 0.65)
        & clear
    )
    return radius_px, valid


def measure_two_sided_profiles(view, data, centers, tangents, symmetric=True):
    n = len(centers)
    xyz = centers.reshape(-1, 3)
    tangent = tangents.reshape(-1, 3)
    rot = view.world_to_camera[:3, :3]
    cam = xyz @ rot.T + view.world_to_camera[:3, 3]
    cam_dir = cam / np.maximum(np.linalg.norm(cam, axis=1, keepdims=True), 1.0e-12)
    tangent_cam = tangent @ rot.T
    side = abs((cam_dir * tangent_cam).sum(axis=1)) <= 0.70
    normal = np.cross(cam_dir, tangent_cam)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-12)
    z = np.maximum(cam[:, 2], 0.05)
    uv = cam[:, :2] / z[:, None] * view.focal + view.principal
    # Project the differential of a true 3D tube radius. The normal to both ray and tangent
    # gives the silhouette direction; only its component perpendicular to the projected axis
    # contributes to the screen cross-section when focal lengths differ.
    tangent_proj = (
        view.focal * (tangent_cam[:, :2] - cam[:, :2] / z[:, None] * tangent_cam[:, 2:3]) / z[:, None]
    )
    cross_uv = np.stack([-tangent_proj[:, 1], tangent_proj[:, 0]], axis=1)
    cross_uv /= np.maximum(np.linalg.norm(cross_uv, axis=1, keepdims=True), 1.0e-12)
    normal_proj = view.focal * (normal[:, :2] - cam[:, :2] / z[:, None] * normal[:, 2:3]) / z[:, None]
    scale = abs((normal_proj * cross_uv).sum(axis=1))

    offsets = np.arange(0.0, 24.1, 0.5)
    hw = np.array(view.alpha.shape)[::-1]
    ends = np.stack((uv - offsets[-1] * cross_uv, uv + offsets[-1] * cross_uv), axis=1)
    in_frame = ((ends >= 0) & (ends <= hw - 1)).all(axis=(1, 2)) & (cam[:, 2] > 0.15)
    safe = np.rint(uv).astype(int).clip(0, hw - 1)
    depth = view.depth[safe[:, 1], safe[:, 0]]
    depth_match = np.isfinite(depth) & (depth > 0.15) & (abs(depth - z) <= 8 * data["p_med"])
    candidates = in_frame & side & depth_match & (view.alpha[safe[:, 1], safe[:, 0]] >= 0.8)
    # Crop the profiles before sampling; the other axes need no silhouette evaluation.
    rid = np.flatnonzero(candidates)
    radii, good = np.zeros(len(xyz)), np.zeros(len(xyz), bool)
    both = np.zeros((len(xyz), 2))
    if len(rid):
        x0, y0 = uv[rid].T
        dx, dy = cross_uv[rid].T
        sides, valid = [], np.ones(len(rid), bool)
        for sign in (-1, 1):
            y = y0[:, None] + sign * dy[:, None] * offsets
            x = x0[:, None] + sign * dx[:, None] * offsets
            a = map_coordinates(view.alpha, [y, x], order=1, mode="nearest", prefilter=False)
            half, clear = crossing(a, offsets)
            valid &= clear
            sides.append(half)
        left, right = sides
        both[rid] = np.column_stack((left, right))
        mean_r = 0.5 * (left + right)
        if symmetric:
            valid &= abs(left - right) <= np.maximum(0.75, 0.35 * mean_r)
        valid &= mean_r >= 1.25
        good[rid] = valid
        radii[rid] = mean_r
    rr = radii.reshape(n, 3)
    triplet = good.reshape(n, 3).all(axis=1)
    consistent = np.all(abs(rr[:, [0, 2]] - rr[:, 1:2]) <= np.maximum(0.8, 0.25 * rr[:, 1:2]), axis=1)
    ok = np.flatnonzero(triplet & consistent)
    # Count one radius per camera/center pixel if multiple paths overlap in projection.
    pix = safe.reshape(n, 3, 2)[:, 1]
    key = pix[ok, 1] * hw[0] + pix[ok, 0]
    order = np.lexsort((ok, abs(depth - z).reshape(n, 3)[ok, 1], key))
    picked = ok[order[np.unique(key[order], return_index=True)[1]]]
    selected = 3 * picked + 1
    minus, plus = both[selected].T
    orientation = np.sign((normal_proj * cross_uv).sum(axis=1))
    return dict(
        station=picked,
        d_minus_px=minus,
        d_plus_px=plus,
        target_radius_px=rr[picked, 1],
        center_offset_px=0.5 * (plus - minus),
        world_perp_dir=(normal @ rot * orientation[:, None])[selected],
        px_per_world=scale[selected],
        xyz=xyz[selected],
        n2d=cross_uv[selected],
        uv=uv[selected],
        tangent=tangent[selected],
        depth_world=z[selected],
        view_z=np.broadcast_to(rot[2], (len(selected), 3)),
    )


def observations(data, views, spacing=5.0, symmetric=True):
    edges, fractions, centers, tangents = candidate_cross_sections(data, spacing)
    chunks = []
    for i, view in enumerate(views):
        obs = measure_two_sided_profiles(view, data, centers, tangents, symmetric)
        selected = obs["station"]
        obs.update(edge=edges[selected], t=fractions[selected], cam=np.full(len(selected), i))
        chunks.append(obs)
    return {key: np.concatenate([obs[key] for obs in chunks]) for key in chunks[0]}
