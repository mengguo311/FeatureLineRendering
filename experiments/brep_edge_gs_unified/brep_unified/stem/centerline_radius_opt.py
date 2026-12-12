"""Train-camera joint axis and caliber fit in median-pixel world units."""

import time
import numpy as np
import torch
import torch.nn.functional as F
from .contacts import nonlocal_candidates, active_contacts
from .geometry import limbs
from .profiles import runs, observations, measure_two_sided_profiles
from .metrics import score
from .separation import separate


def neighborhood_rows(m, obs, h):
    """Pool observations only within a single measured run with independent normals."""
    nodes = []
    rows = []
    weights = []
    for es in runs(m):
        chosen = np.flatnonzero(np.isin(obs["edge"], es))
        if len(chosen) < 2:
            continue
        lengths = np.linalg.norm(np.diff(m["edge_rest_xyz"][es], axis=1)[:, 0], axis=1) / m["p_med"]
        arc = np.r_[0, lengths.cumsum()]
        index = {e: i for i, e in enumerate(es)}
        idx = np.array([index[e] for e in obs["edge"][chosen]])
        loc = arc[idx] + obs["t"][chosen] * lengths[idx]
        for node, position in zip(np.r_[m["edge_nodes"][es, 0], m["edge_nodes"][es[-1], 1]], arc):
            signed = (loc - position) / h
            ix = np.flatnonzero(abs(signed) < 1)
            rr = chosen[ix]
            cams, first, count = np.unique(obs["cam"][rr], return_index=True, return_counts=True)
            if len(cams) < 2:
                continue
            dirs = obs["world_perp_dir"][rr[first]]
            if np.min(abs(dirs @ dirs.T)) > np.cos(np.deg2rad(20)):
                continue
            w = (1 - signed[ix] ** 2) ** 2 / count[np.searchsorted(cams, obs["cam"][rr])]
            nodes.extend([node] * len(rr))
            rows.extend(rr)
            weights.extend(w)
    return np.asarray(nodes, int), np.asarray(rows, int), np.asarray(weights)


def fit(m, obs, h, geom_strength, steps):
    p = float(m["p_med"])
    xyz = m["node_xyz"] / p
    primary = m["edge_group"] == 1
    edges = m["edge_nodes"][primary]
    rad = m["edge_radius"][primary] / p
    er = rad.mean(1)
    local = np.zeros(len(xyz))
    np.maximum.at(local, edges.ravel(), rad.ravel())
    triplets = []
    for ns, _ in limbs(dict(edge_nodes=edges)):
        triplets.extend(zip(ns[:-2], ns[1:-1], ns[2:]))
    triples = np.asarray(triplets, int).reshape(-1, 3)
    a, b = nonlocal_candidates(xyz, edges, er, 1)
    node, row, w = neighborhood_rows(m, obs, h)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(x):
        return torch.as_tensor(
            x, device=device, dtype=torch.long if np.asarray(x).dtype.kind in "iu" else torch.float32
        )

    X, R, E, N, J, W = tensor(xyz), tensor(rad), tensor(edges), tensor(node), tensor(triples), tensor(w)
    ca, cb, edge_mean = tensor(a), tensor(b), tensor(er)
    norm = lambda x: torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-6)
    local_t = tensor(local)
    dobs = tensor(obs["world_perp_dir"][row] * obs["px_per_world"][row, None] * p)
    target = tensor(obs["center_offset_px"][row])
    radius = m["edge_radius"][obs["edge"]]
    rp = (radius[:, 0] * (1 - obs["t"]) + radius[:, 1] * obs["t"]) * obs["px_per_world"]
    nominal = tensor(rp[row])
    width = tensor(obs["target_radius_px"][row])
    total_w = W.sum().clamp_min(1)
    # Direct station terms use the interpolated endpoint displacement. Local
    # replicates above regularize weakly sampled neighboring nodes on this run.
    diverse = np.isin(m["edge_nodes"][obs["edge"]], node).all(axis=1)
    rows = np.flatnonzero(diverse)
    ends = tensor(m["edge_nodes"][obs["edge"][rows]])
    fraction = tensor(obs["t"][rows, None])
    scale_dir = tensor(obs["world_perp_dir"][rows] * obs["px_per_world"][rows, None] * p)
    observed_mid = tensor(obs["center_offset_px"][rows])
    observed_width = tensor(obs["target_radius_px"][rows])
    base_width = tensor(m["edge_radius"][obs["edge"][rows]] * obs["px_per_world"][rows, None])
    z = tensor(obs["depth_world"][rows])
    view_z = tensor(obs["view_z"][rows] * p)

    disp = torch.zeros_like(X, requires_grad=True)
    logscale = torch.zeros(len(X), device=device, requires_grad=True)
    opt = torch.optim.Adam([disp, logscale], lr=0.035)
    lnode = torch.zeros_like(local_t)
    lnode.scatter_reduce_(0, E.flatten(), R.log().flatten(), reduce="mean", include_self=False)
    anchors = tensor(m.get("anchor_node", np.empty(0, int)))
    for it in range(steps):
        d = disp * (2.2 * local_t / norm(disp)).clamp(max=1)[:, None]
        x = X + d
        scale = logscale.clamp(np.log(0.72), np.log(1.30))
        r = R * scale[E].exp()
        loss = d.square().sum(1).mean() * 0.025 + scale.square().mean() * 0.25
        if len(row):
            mid = (d[N] * dobs).sum(1)
            huber = lambda err: F.smooth_l1_loss(
                err, torch.zeros_like(err), reduction="none", beta=0.20
            )
            loss += (
                (huber(mid - target) + huber(nominal * scale[N].exp() - width)) * W
            ).sum() / total_w
        if len(rows):
            dx = torch.lerp(d[ends[:, 0]], d[ends[:, 1]], fraction)
            perspective = z / (z + (dx * view_z).sum(1)).clamp_min(0.05)
            pred_center = (dx * scale_dir).sum(1) * perspective
            widths = base_width * scale[ends].exp()
            pred_width = torch.lerp(widths[:, 0], widths[:, 1], fraction[:, 0]) * perspective
            loss += (
                0.24 * (huber(pred_center - observed_mid) + huber(pred_width - observed_width)).mean()
            )
        if len(triples):
            left = x[J[:, 1]] - x[J[:, 0]]
            right = x[J[:, 2]] - x[J[:, 1]]
            l, rlen = norm(left).clamp_min(0.25), norm(right).clamp_min(0.25)
            lap = (right / rlen[:, None] - left / l[:, None]) * 2 / (l + rlen)[:, None]
            lr = lnode + scale
            rlap = (
                ((lr[J[:, 2]] - lr[J[:, 1]]) / rlen - (lr[J[:, 1]] - lr[J[:, 0]]) / l) * 2 / (l + rlen)
            )
            curvature = norm(lap) * (lr[J[:, 1]].exp())
            loss += geom_strength * (
                lap.square().sum(1).mean()
                + F.relu(curvature - 0.68).square().mean()
                + rlap.square().mean()
            )
        if len(a):
            if it % 8 == 0:
                A, B, S, T = active_contacts(x, E, ca, cb, edge_mean, 1.6)
            if len(A):
                pa = torch.lerp(x[E[A, 0]], x[E[A, 1]], S)
                pb = torch.lerp(x[E[B, 0]], x[E[B, 1]], T)
                gap = 1.08 * (r[A].mean(1) + r[B].mean(1)) - norm(pa - pb)
                loss += geom_strength * F.relu(gap).square().mean()
        if len(anchors):
            loss += 0.12 * d[anchors].square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    delta = disp.detach().cpu().numpy()
    delta *= np.minimum(1, 2.2 * local / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]
    factor = np.exp(np.clip(logscale.detach().cpu().numpy().astype(float), np.log(0.72), np.log(1.30)))
    rr = m["edge_radius"].copy()
    rr[primary] *= factor[edges]
    return m["node_xyz"] + delta * p, rr


def optimize_centerlines_and_radii(model, train_views, config=None):
    config = config or {}
    if "source_graph" in config:
        from .canonical_fit import fit_consolidated

        return fit_consolidated(model, train_views, config["source_graph"])
    start = time.monotonic()
    views = sorted(train_views, key=lambda v: v.name)
    from ..schema_and_io import require_camera_split

    require_camera_split(views, "train")
    val = views[3::4]
    train = [v for i, v in enumerate(views) if i % 4 != 3]
    all_obs = observations(model, views)

    def split(ids):
        mask = np.isin(all_obs["cam"], ids)
        out = {k: v[mask] for k, v in all_obs.items()}
        out["cam"] = np.searchsorted(ids, out["cam"])
        return out

    index = np.arange(len(views))
    o = split(index[index % 4 != 3])
    valid = split(index[index % 4 == 3])
    old = model["node_xyz"], model["edge_radius"]
    if len(valid["t"]) == 0:
        raise ValueError("Empty training validation split")
    base = score(model, *old, valid, val)
    trials = []
    best = None
    for h, g in config.get("candidates", [(6, 0.0001), (8, 0.002)]):
        x, r = fit(model, o, h, g, config.get("steps", 64))
        s = score(model, x, r, valid, val)
        passed = all(
            s[k] < base[k] for k in ("center", "edge", "equal_camera_center", "equal_camera_edge")
        )
        trials.append(dict(bandwidth=h, geometry_weight=g, validation=s, passed=passed))
        if passed and (best is None or s["edge"] + s["center"] < best[0]):
            best = s["edge"] + s["center"], h, g
            best_fit = (x, r)
    relaxation = []
    fraction = 0.0
    if best is not None:
        x, r = best_fit
        separated = separate(model, x, r, o)
        for f in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
            s = score(model, x + f * (separated - x), r, valid, val)
            passed = all(
                s[k] < base[k] for k in ("center", "edge", "equal_camera_center", "equal_camera_edge")
            )
            relaxation.append(dict(fraction=f, validation=s, passed=passed))
            if passed:
                fraction = f
                break
        x, r = fit(model, all_obs, *best[1:], config.get("steps", 64))
        if fraction:
            x += fraction * (separate(model, x, r, all_obs) - x)
    else:
        x, r = old
    primary = model["edge_group"] == 1
    local = np.zeros(len(x))
    np.maximum.at(local, model["edge_nodes"][primary].ravel(), model["edge_radius"][primary].ravel())
    dx = x - old[0]
    x = (
        old[0]
        + dx * np.minimum(1, 2.2 * local / np.maximum(1e-16, np.linalg.norm(dx, axis=1)))[:, None]
    )
    out = dict(
        model,
        node_xyz=x,
        edge_radius=r,
        node_xyz_v04=old[0],
        node_xyz_v05=x,
        edge_radius_v04=old[1],
        edge_radius_v05=r,
        edge_rest_xyz=x[model["edge_nodes"]],
        radius_estimator=np.array("joint_train_silhouette_v05"),
        revision=np.array("v05"),
        v05_training_cameras=np.array([v.name for v in views]),
        v05_validation_cameras=np.array([v.name for v in val]),
    )
    if "edge_radius_v04" in model:
        out["edge_radius_pre_contour_v04"] = model["edge_radius_v04"]
    return out, dict(
        validation_names=[v.name for v in val],
        train_names=[v.name for v in views],
        baseline=base,
        relaxation=relaxation,
        separation_fraction=fraction,
        trials=trials,
        selected=best,
        seconds=time.monotonic() - start,
    )
