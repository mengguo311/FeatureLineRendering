"""Robust multiview normal equations for a graph with consolidated stations."""

import time
from itertools import product
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .geometry import limbs
from .profiles import observations
from .skeleton_consolidator import project
from .metrics import score
from .separation import separate


def bind(model, obs):
    e = model["source_edge_to_canonical"][obs["edge"]]
    seg = model["edge_rest_xyz"][e]
    t, _ = project(obs["xyz"], seg)
    return dict(obs, edge=e, t=t)


def paired_score(model, x, r, obs, views):
    t = obs["t"]
    e = obs["edge"]
    seg = x[model["edge_nodes"][e]]
    centers = seg[:, 0] + t[:, None] * (seg[:, 1] - seg[:, 0])
    original = np.repeat(obs["xyz"], 2, axis=0)
    virtual = dict(node_xyz=original, edge_nodes=np.arange(len(original)).reshape(-1, 2))
    return score(virtual, np.repeat(centers, 2, axis=0), r[e], dict(obs, edge=np.arange(len(e))), views)


def solve(m, obs, views, smoothing, asymmetric_weight):
    p = m["p_med"]
    pos = m["node_xyz"] / p
    e = m["edge_nodes"]
    n = len(pos)
    old = np.zeros(n)
    np.add.at(old, e.ravel(), m["edge_radius"].ravel() / p)
    old /= np.bincount(e.ravel(), minlength=n)
    ends = e[obs["edge"]]
    t = obs["t"]
    xyz = (1 - t[:, None]) * pos[ends[:, 0]] + t[:, None] * pos[ends[:, 1]]
    deriv = np.zeros_like(xyz)
    offset = np.zeros(len(t))
    for j, v in enumerate(views):
        use = obs["cam"] == j
        rot = v.world_to_camera[:3, :3]
        X = xyz[use] * p @ rot.T + v.world_to_camera[:3, 3]
        n2 = obs["n2d"][use] * v.focal
        uv = X[:, :2] / X[:, 2:] * v.focal + v.principal
        offset[use] = ((uv - obs["uv"][use]) * obs["n2d"][use]).sum(1)
        deriv[use] = np.column_stack((n2, -(n2 * X[:, :2]).sum(1) / X[:, 2])) @ rot * p / X[:, 2:]

    def interp_matrix(a):
        rows = np.arange(len(ends))[:, None, None]
        index = 4 * ends[:, :, None] + np.arange(4)
        vals = np.stack((1 - t, t), axis=1)[:, :, None] * a[:, None, :]
        return sparse.coo_matrix(
            (vals.ravel(), (np.broadcast_to(rows, index.shape).ravel(), index.ravel())),
            shape=(len(t), 4 * n),
        ).tocsr()

    A = sparse.vstack(
        [
            interp_matrix(np.c_[deriv, np.zeros(len(t))]),
            interp_matrix(np.c_[np.zeros_like(deriv), obs["px_per_world"] * p]),
        ]
    ).tocsr()
    y = np.r_[
        obs["center_offset_px"] - offset,
        obs["target_radius_px"]
        - ((1 - t) * old[ends[:, 0]] + t * old[ends[:, 1]]) * obs["px_per_world"] * p,
    ]
    # Penalize curvature of the resulting axes and radii, including inherited zigzags.
    ns = np.concatenate([np.column_stack((seq[:-2], seq[1:-1], seq[2:])) for seq, _ in limbs(m)])
    d1 = np.linalg.norm(pos[ns[:, 1]] - pos[ns[:, 0]], axis=1).clip(0.25)
    d2 = np.linalg.norm(pos[ns[:, 2]] - pos[ns[:, 1]], axis=1).clip(0.25)
    coef = np.c_[1 / d1, -1 / d1 - 1 / d2, 1 / d2] / np.sqrt(0.5 * (d1 + d2))[:, None]
    L = sparse.coo_matrix(
        (coef.ravel(), (np.repeat(np.arange(len(ns)), 3), ns.ravel())), shape=(len(ns), n)
    )
    L = sparse.kron(L, sparse.eye(4)).tocsr()
    absolute = np.column_stack((pos, old)).ravel()
    penalty = (smoothing * (L.T @ L)).tocsc()
    prior = np.tile([0.035, 0.035, 0.035, 0.05], n)
    prior.reshape(-1, 4)[m["anchor_node"], :3] += 0.3
    regular = penalty + sparse.diags(prior)
    rhs = -(penalty @ absolute)
    confidence = np.tile(np.where(obs["symmetric"], 1.0, asymmetric_weight), 2)
    weights = confidence.copy()
    # A local quadratic majorizer of the radius-scaled curvature hinge.
    # L stores tangent differences divided by sqrt(dual edge length).
    dual = 0.5 * (d1 + d2)
    current = absolute
    curvature_rows = L.tocsr()
    radii = old[ns[:, 1]]
    for _ in range(6):
        W = A.T.multiply(weights)
        bend = (curvature_rows @ current).reshape(-1, 4)[:, :3]
        kr = np.linalg.norm(bend, axis=1) * radii / np.sqrt(dual)
        excess = np.maximum(0.0, 1.0 - 0.68 / np.maximum(kr, 1e-12))
        hinge = np.repeat(excess[:, None], 4, axis=1)
        hinge[:, 3] = 0
        cap = curvature_rows.T @ curvature_rows.multiply(hinge.ravel()[:, None])
        dx = spsolve((W @ A + regular + cap).tocsc(), W @ y + rhs - cap @ absolute)
        current = absolute + dx
        weights = confidence / np.maximum(1, abs(A @ dx - y) / 0.3)
    update = dx.reshape(-1, 4)
    active = m["edge_group"] == 1
    keep = np.unique(e[active])
    result = m["node_xyz"].copy()
    result[keep] += p * update[keep, :3]
    radius = m["edge_radius"].copy()
    radius[active] = p * (old + update[:, 3]).clip(0.5 * old, 1.8 * old)[e[active]]
    # A synthetic span was verified at these exact positions and calibers.
    lock = m.get("edge_bridge_id", np.full(len(e), -1)) >= 0
    if lock.any():
        nodes = np.unique(e[lock])
        result[nodes] = m["node_xyz"][nodes]
        radius[lock] = m["edge_radius"][lock]
    return result, radius


def fit_consolidated(model, views, source):
    start = time.monotonic()
    from ..schema_and_io import require_camera_split

    require_camera_split(views, "train")
    views = sorted(views, key=lambda v: v.name)
    frozen = bind(model, observations(source, views))
    local = observations(model, views, spacing=1.75, symmetric=False)
    pooled = {k: np.concatenate((frozen[k], local[k])) for k in frozen}
    pooled["symmetric"] = np.arange(len(pooled["t"])) < len(frozen["t"])

    def subset(o, mask):
        return {k: v[mask] for k, v in o.items()}

    phase = 3
    if not np.any(frozen["cam"] % 4 == phase):
        # For sparse scans, choose the first fold with eligible observations
        # on both sides. Inspect only eligibility, never the residuals.
        phase = next(
            (j for j in range(3) if np.any(frozen["cam"] % 4 == j) and np.any(frozen["cam"] % 4 != j)),
            phase,
        )
    train = subset(pooled, pooled["cam"] % 4 != phase)
    valid = subset(frozen, frozen["cam"] % 4 == phase)
    base = (
        paired_score(model, model["node_xyz"], model["edge_radius"], valid, views)
        if len(valid["t"])
        else None
    )
    trials = []
    best = None
    for smooth, weight in product((1.0, 16.0), (0.0, 0.05, 0.5)) if base else ():
        x, r = solve(model, train, views, smooth, weight)
        s = paired_score(model, x, r, valid, views)
        passed = all(
            s[k] < base[k] for k in ("center", "equal_camera_center", "edge", "equal_camera_edge")
        )
        trials.append(dict(smoothing=smooth, asymmetric_weight=weight, validation=s, passed=passed))
        value = s["center"] + s["edge"]
        if passed and (best is None or value < best[0]):
            best = (value, smooth, weight)
            best_fit = (x, r)
    fraction = 0.0
    if best:
        x, r = best_fit
        locks = np.unique(
            model["edge_nodes"][model.get("edge_bridge_id", np.full(len(model["edge_nodes"]), -1)) >= 0]
        )
        relaxed = separate(model, x, r, train)
        relaxed[locks] = x[locks]
        for f in (1.0, 0.5, 0.125):
            s = paired_score(model, x + f * (relaxed - x), r, valid, views)
            if all(
                s[k] < base[k] for k in ("center", "equal_camera_center", "edge", "equal_camera_edge")
            ):
                fraction = f
                break
        x, r = solve(model, pooled, views, *best[1:])
        if fraction:
            relaxed = separate(model, x, r, pooled)
            relaxed[locks] = x[locks]
            x += fraction * (relaxed - x)
    else:
        x, r = model["node_xyz"], model["edge_radius"]
    names = [v.name for v in views]
    return dict(
        model,
        node_xyz=x,
        edge_rest_xyz=x[model["edge_nodes"]],
        edge_radius=r,
        node_xyz_v04=model["node_xyz"],
        node_xyz_v05=x,
        edge_radius_v04=model["edge_radius"],
        edge_radius_v05=r,
        v05_training_cameras=np.array(names),
        v05_validation_cameras=np.array(names[phase::4]),
        radius_estimator=np.array("joint_train_silhouette_v05"),
        revision=np.array("v05"),
    ), dict(
        train_names=names,
        validation_names=names[phase::4],
        validation_profiles=len(valid["t"]),
        baseline=base,
        trials=trials,
        selected=best,
        separation_fraction=fraction,
        seconds=time.monotonic() - start,
    )
