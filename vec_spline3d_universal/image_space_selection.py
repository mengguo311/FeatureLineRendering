"""H8-A. Resolve finite runs of independent, calibrated screen-space lines."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .image_space_line_layer import ImageSpaceLineConfig


SELECTION_MODES = ("h7", "no_suggestive", "competitive", "verified", "expressive")
SEGMENT_MODES = frozenset(("competitive", "verified", "expressive"))


@dataclass(frozen=True)
class SpanOrigin:
    """Indices refer to the original sampled path, before splitting and welding."""
    source: str
    parent: int
    start: int
    stop: int
    size: int
    decision: str


@dataclass
class StrokePath:
    uv: np.ndarray
    depth: np.ndarray
    direction: np.ndarray
    layer: str
    salience: float
    is_depth_cliff: bool = False
    source: str = ""
    origin: SpanOrigin | None = None
    geometry_support: np.ndarray | None = None


def _sample(field, xy):
    # Remap accepts at most SHRT_MAX rows. Each row is one cross-section.
    if len(xy) >= 32767:
        return np.concatenate([_sample(field, xy[i:i + 16384]) for i in range(0, len(xy), 16384)])
    return cv2.remap(field, xy.astype(np.float32, copy=False), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-8)


def _sections(paths):
    """Local chords never cross a parent boundary, even at coincident endpoints."""
    sizes = np.array([len(path.uv) for path in paths])
    ends = sizes.cumsum()
    uv = np.concatenate([path.uv for path in paths]).astype(np.float32)
    i = np.arange(len(uv))
    a = np.maximum(i - 2, np.repeat(ends - sizes, sizes))
    b = np.minimum(i + 2, np.repeat(ends - 1, sizes))
    tangent = _unit(uv[b] - uv[a])
    normal = tangent[:, ::-1] * np.array([-1., 1.], np.float32)
    offsets = np.array([-3., -1.5, 1.5, 3.], np.float32)
    return ends, uv, tangent, uv[:, None] + offsets[None, :, None] * normal[:, None]


def _witnesses(paths, ends, uv, tangent, xy, geom, rgb, cfg):
    """Check near and far sides at two scales in the current rendered view."""
    z = np.concatenate([path.depth for path in paths])
    ds = _sample(geom.depth, xy)
    valid = (_sample(geom.alpha, xy) > .70) & np.isfinite(ds) & (ds > .15)
    # A signed depth step should have the same near side across both baselines.
    rel = np.where(valid, (ds - z[:, None]) / np.maximum(z[:, None], .25), np.inf)
    near_left = (rel[:, 1] < rel[:, 2])
    near = np.where(near_left, rel[:, 1], rel[:, 2])
    far = np.where(near_left, rel[:, 2], rel[:, 1])
    outer_near = np.where(near_left, rel[:, 0], rel[:, 3])
    outer_far = np.where(near_left, rel[:, 3], rel[:, 0])
    jump = cfg.depth_jump_weak
    cliff = ((np.abs(near) <= 2 * jump) & (far >= near + 1.5 * jump)
             & (np.abs(outer_near) <= 3 * jump) & (outer_far >= outer_near + jump))

    # Compare rotations across the two sides. Align unoriented normals before
    # differencing, so flipping a normal does not create a false crease.
    n = _unit(_sample(geom.normal_world, xy))
    n *= np.where(_dot(n, n[:, 1:2]) < 0, -1., 1.)[..., None]
    inner, outer = n[:, 2] - n[:, 1], n[:, 3] - n[:, 0]
    turn = np.linalg.norm(inner, axis=1)
    weak = 2 * np.sin(np.deg2rad(cfg.normal_fold_weak_deg) / 2.)
    strong = 2 * np.sin(np.deg2rad(cfg.normal_fold_strong_deg) / 2.)
    sheet = (np.max(np.abs(rel), axis=1) < cfg.depth_split_rel_dz * 1.5)
    known = (_dot(n, n) > .5)
    stable = (sheet & known.all(axis=1) & (_dot(_unit(inner), _unit(outer)) > .65)
              & (np.linalg.norm(outer, axis=1) > .8 * turn))
    fold = stable & (turn >= weak)
    # A valid discontinuity is sometimes classified as a fold by a chain
    # median. Re-evaluate the support at every sample of a mixed chain.
    rotation = stable & (turn >= .20 * weak)
    if rgb is None:
        color = np.zeros((len(uv), 3), np.float32)
        contrast = np.ones(len(uv), bool)
        ridge = np.zeros(len(uv), bool)
    else:
        sides = _sample(rgb, xy)
        color = sides[:, 2] - sides[:, 1]
        outer_color = sides[:, 3] - sides[:, 0]
        cross = np.linalg.norm(color, axis=1)
        along = _sample(rgb, uv[:, None] + np.array([-1., 1.], np.float32)[None, :, None] * tangent[:, None])
        drift = np.linalg.norm(along[:, 1] - along[:, 0], axis=1)
        # Reject isotropic grain and along-edge contrast. Narrow strips may
        # reverse polarity on the outer pair, so also accept a strong inner step.
        coherent = _dot(_unit(color), _unit(outer_color)) > .45
        contrast = ((cross > .72 * cfg.lab_grad_weak) & (cross > .7 * drift)
                    & (coherent | (cross > cfg.lab_grad_strong)))
        ridge = contrast & (cross >= cfg.lab_grad_strong)
    source = np.repeat([p.source for p in paths], np.diff(np.r_[0, ends]))
    geometry = (source == "cliff") | (source == "fold")
    # A sharp, stable geometric bend can survive without a color change.
    physical = (cliff & (contrast | (far > near + 4 * jump))) | (fold & (contrast | (turn >= 2 * strong)))
    # A narrow foreground strip may end before the outer probe on either
    # side. Check a closer pair against the same front depth and require a
    # co-located, directionally consistent radiance step. Never relax depth
    # to rescue a line on the background side of an occlusion.
    if rgb is not None:
        small = .5 * (xy[:, 1:3] + uv[:, None])
        nearby = _sample(rgb, small)
        fine = nearby[:, 1] - nearby[:, 0]
        sharp = (ridge & (_dot(fine, color) > .25 * _dot(color, color))
                 & (cross > drift))
        z_small = _sample(geom.depth, small)
        valid_small = (_sample(geom.alpha, small) > .7) & (z_small > .15) & np.isfinite(z_small)
        fine_z = np.where(valid_small, (z_small - z[:, None]) / np.maximum(z[:, None], .25), np.inf)
        front = np.minimum(near, fine_z.min(axis=1))
        contact = np.abs(front) <= 2 * jump
        thin_step = (far > front + jump) | (fine_z.max(axis=1) > front + jump)
        thin_fold = (known[:, 1:3].all(axis=1) & (turn > weak)
                     & (np.abs(near) < cfg.depth_split_rel_dz))
        physical |= sharp & contact & (thin_step | thin_fold)
    good = np.where(geometry, physical, contrast)
    good[source == "suggestive"] = (rotation & ridge)[source == "suggestive"]
    return good, color


def _shared_peak(uv, tangent, depth, color, owners, candidates, energy, cfg, ends, weights, reinforcement):
    """Only suppress a same-sheet, parallel copy with no distinct intervening valley."""
    shared = np.zeros(len(uv), bool)
    left, right = np.flatnonzero(owners), np.flatnonzero(candidates)
    if not len(left) or not len(right):
        return shared
    # Probe all near samples. The nearest one alone can belong to a crossing.
    pairs = cKDTree(uv[right]).sparse_distance_matrix(cKDTree(uv[left]), 2.2, output_type="coo_matrix")
    i, j = right[pairs.row], left[pairs.col]
    cos = _dot(tangent[i], tangent[j])
    aligned = np.abs(cos) >= np.cos(np.deg2rad(25.))
    same_z = np.abs(depth[i] - depth[j]) <= min(.012, cfg.mutual_excl_rel_dz) * np.maximum(
        np.minimum(depth[i], depth[j]), .25)
    across = np.abs(_dot(uv[i] - uv[j], tangent[i])) <= 1.1
    keep = aligned & same_z & across
    i, j = i[keep], j[keep]
    if not len(i):
        return shared
    # Opposite sides of a thin strip have opposite contrast in a common frame.
    opposite = (_dot(color[i], color[j]) * np.sign(cos[keep]) < -.5 *
                np.linalg.norm(color[i], axis=1) * np.linalg.norm(color[j], axis=1))
    separate = opposite & (pairs.data[keep] > .75)
    if energy is not None:
        ab = np.stack([uv[i], .5 * (uv[i] + uv[j]), uv[j]], axis=1)
        a, mid, b = _sample(energy, ab).T
        separate |= (mid < .78 * np.minimum(a, b)) & (pairs.data[keep] > 1.)
    i, j = i[~separate], j[~separate]
    shared[i] = True
    # An isolated coincidence cannot take ownership or add weight. Adjacent
    # samples must lie on the same parent path, including at the two tips.
    paired = shared[:-1] & shared[1:]
    paired[ends[:-1] - 1] = False
    shared[:] = False
    shared[:-1] |= paired
    shared[1:] |= paired
    if reinforcement is not None:
        # The winning appearance stroke can carry a verified crease. Transfer
        # its weight only along matching samples, never to the complete path.
        np.maximum.at(reinforcement, j[shared[i]], weights[i[shared[i]]])
    return shared


def _supported_runs(mask):
    """Permit a single missed station between witnesses. Never extend a free tip."""
    ok = mask.copy()
    ok[1:-1] |= mask[:-2] & mask[2:]
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False]))
    return [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 3 and mask[a:b].mean() >= .6]


def select_line_spans(paths: list[StrokePath], geom, rgb, energy, cfg: ImageSpaceLineConfig, stats):
    """Resolve overlap after tracing, preserving the observed coordinates of each winner."""
    stats.update(candidate_paths=len(paths), split_paths=0, rejected_paths=0,
                 duplicate_samples=0, unsupported_samples=0)
    if not paths:
        return []
    ends, uv, tangent, xy = _sections(paths)
    depth = np.concatenate([p.depth for p in paths])
    good, color = _witnesses(paths, ends, uv, tangent, xy, geom, rgb, cfg)
    if cfg.selection_mode == "competitive":
        good[:] = True
    stats["unsupported_samples"] = int((~good).sum())
    # Select in descending order of positional certainty. Only surviving spans
    # compete with the next source. Style-only suggestions never veto structure.
    owners = np.zeros(len(uv), bool)
    chosen = [[] for _ in paths]
    ranks = {"appearance": 0, "cliff": 1, "fold": 1, "specular": 2, "suggestive": 3}
    rank = np.array([ranks[p.source] for p in paths])
    weights = np.repeat(np.array([p.salience for p in paths], np.float32), np.diff(np.r_[0, ends]))
    reinforcement = np.zeros(len(uv), np.float32)
    samples = np.repeat(rank, np.diff(np.r_[0, ends]))
    for level in np.unique(rank):
        shared = _shared_peak(uv, tangent, depth, color, owners, (samples == level) & good,
                              energy, cfg, ends, weights,
                              reinforcement if level == 1 and cfg.selection_mode != "competitive" else None)
        stats["duplicate_samples"] += int(shared.sum())
        for parent in np.flatnonzero(rank == level):
            path = paths[parent]
            stop = ends[parent]
            start = stop - len(path.uv)
            support = good[start:stop]
            matched = shared[start:stop]
            runs = _supported_runs(support & ~matched)
            if not runs:
                stats["rejected_paths"] += 1
                continue
            if len(runs) > 1:
                stats["split_paths"] += 1
            decision = "unique" if cfg.selection_mode == "competitive" else "verified"
            if matched.any():
                decision += "_overlap_trim"
            if not support.all():
                decision += "_support_trim"
            for a, b in runs:
                origin = SpanOrigin(path.source, int(parent), int(a), int(b), len(path.uv), decision)
                owners[start + a:start + b] = True
                # These slices are views. Later ranks can update the weights
                # of surviving appearance spans without changing their geometry.
                strength = reinforcement[start + a:start + b] if path.source == "appearance" else None
                chosen[parent].append(replace(path, uv=path.uv[a:b], depth=path.depth[a:b],
                                               direction=path.direction[a:b], origin=origin,
                                               geometry_support=strength))
    return [p for spans in chosen for p in spans]
