"""Coherent narrow-phase relaxation for branches that trace the same volume."""

import numpy as np
import torch
from .contacts import active_contacts, nonlocal_candidates
from .geometry import limbs, normalize


def separate(model, initial, radius, obs, steps=110):
    p = float(model["p_med"])
    primary = model["edge_group"] == 1
    e = model["edge_nodes"][primary]
    x0 = model["node_xyz"] / p
    start = initial / p
    rad = radius[primary].mean(1) / p
    a, b = nonlocal_candidates(x0, e, rad, 1)
    if not len(a):
        return initial
    # Break symmetry consistently along each limb, including coincident axes.
    rng = np.random.default_rng(84291)
    perturb = np.zeros_like(start)
    for ns, es in limbs({"edge_nodes": e}):
        direction = rng.normal(size=3)
        axis = normalize(np.gradient(start[ns], axis=0))
        perturb[ns] = (
            normalize(direction - axis * (axis @ direction)[:, None]) * 0.18 * np.mean(rad[es])
        )
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(x):
        return torch.as_tensor(
            x, dtype=torch.long if x.dtype.kind in "iu" else torch.float32, device=dev
        )

    # Neighborhood normal matrices constrain displacement even between observed stations.
    # Null directions stay free for contact resolution. In data-poor runs the pure
    # geometry solve remains active.
    from .profiles import runs

    confidence = np.zeros((len(start), 3, 3))
    for ids in runs(model):
        rows = np.flatnonzero(np.isin(obs["edge"], ids))
        if not len(rows):
            continue
        ns = np.r_[model["edge_nodes"][ids, 0], model["edge_nodes"][ids[-1], 1]]
        arc = np.r_[0, np.linalg.norm(np.diff(start[ns], axis=0), axis=1).cumsum()]
        index = {e: i for i, e in enumerate(ids)}
        j = np.array([index[e] for e in obs["edge"][rows]])
        position = arc[j] + obs["t"][rows] * np.diff(arc)[j]
        dirs = obs["world_perp_dir"][rows]
        for n, l in zip(ns, arc):
            w = np.maximum(0, 1 - ((position - l) / 12.0) ** 2) ** 2
            confidence[n] += (dirs * w[:, None]).T @ dirs
    # Normalize neighborhood density: strong evidence anchors each transverse
    # direction independently. Otherwise densely sampled sections get an
    # arbitrarily large stiffness and coincident branches cannot separate.
    vals, vec = np.linalg.eigh(confidence)
    confidence = (vec * np.minimum(vals, 3)[:, None, :]) @ vec.transpose(0, 2, 1)
    constraint = tensor(confidence)
    xref = tensor(start)
    rest = tensor(x0)
    delta = tensor(perturb).requires_grad_()
    E = tensor(e)
    W = tensor(rad)
    ca, cb = tensor(a), tensor(b)
    limit = np.zeros(len(start))
    np.maximum.at(limit, e.flatten(), model["edge_radius"][primary].flatten() / p)
    limit = tensor(2.2 * limit)
    opt = torch.optim.Adam([delta], lr=0.09)
    # Preserve train-constrained projections during geometric relaxation.
    N = tensor(model["edge_nodes"][obs["edge"]])
    T = tensor(obs["t"][:, None])
    D = tensor(obs["world_perp_dir"] * obs["px_per_world"][:, None] * p)
    anchors = tensor(model["anchor_node"])
    base_len = torch.linalg.vector_norm(xref[E[:, 1]] - xref[E[:, 0]], dim=1).clamp_min(0.4)
    for it in range(steps):
        X = xref + delta
        if it % 6 == 0:
            A, B, S, U = active_contacts(X, E, ca, cb, W, 1.18)
            if not len(A):
                break
        xa = torch.lerp(X[E[A, 0]], X[E[A, 1]], S)
        xb = torch.lerp(X[E[B, 0]], X[E[B, 1]], U)
        gap = torch.relu(1.08 * (W[A] + W[B]) - torch.linalg.vector_norm(xa - xb, dim=1))
        # Normalize penetration by local caliber so fine twigs contribute equally.
        normalized = gap / (W[A] + W[B])
        # Give priority to pairs that would overlap even at the radial scale floor.
        barrier = (0.12 * normalized.square() + 12 * torch.relu(normalized - 0.68).square()).mean()
        change = delta[E[:, 0]] - delta[E[:, 1]]
        loss = (
            barrier
            + 0.6 * torch.einsum("ni,nij,nj->n", delta, constraint, delta).mean()
            + 0.023 * (change.square().sum(1) / base_len).mean()
            + 0.0004 * delta.square().mean()
        )
        if len(N):
            shift = (D * torch.lerp(delta[N[:, 0]], delta[N[:, 1]], T)).sum(1)
            loss += 1.25 * shift.abs().mean()
        if len(anchors):
            loss += 0.02 * delta[anchors].square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            total = xref + delta - rest
            delta.copy_(
                rest
                + total
                * (limit / torch.linalg.vector_norm(total, dim=1).clamp_min(1e-9)).clamp(max=1)[:, None]
                - xref
            )
    result = delta.detach().cpu().numpy().astype(float)
    # Outside observed neighborhoods the geometry solve may use the full trust
    # radius. Within them, cap movement along the measured normal eigendirections.
    # This caps shifts, independently of the number of stations in a camera.
    basis = (vec.transpose(0, 2, 1) @ result[:, :, None])[:, :, 0]
    cap = 0.16 / np.sqrt(np.maximum(vals, 1e-6))
    basis = np.clip(basis, -cap, cap)
    return initial + (vec @ basis[:, :, None])[:, :, 0] * p
