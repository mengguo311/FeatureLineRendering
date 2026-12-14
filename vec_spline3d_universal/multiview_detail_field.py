"""Train-only, oriented surface samples with independent visibility receipts."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import c2l50_boundary as boundary
from .image_space_line_layer import _lift, _surface_profiles
from .oriented_detail_tracer import trace_oriented_ridges
from .radegs_backend import RaDeGSSurfaceModel
from .schema import _atomic_output, _atomic_save_npz, resolve_safe_path
from .surface_detail_cues import surface_geometry, fuse_detail


def training_hash(views):
    if not views or any(v.split != "train" for v in views):
        raise ValueError("Only training cameras are allowed")
    records = [(v.view_name, v.split, int(v.width), int(v.height),
                *map(float, (v.fx, v.fy, v.cx, v.cy)),
                np.asarray(v.w2c).tolist(), np.asarray(v.c2w).tolist(),
                np.asarray(v.cam_center).tolist()) for v in views]
    return hashlib.sha256(json.dumps(records, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class MultiviewDetailField:
    training_camera_hash: str
    training_camera_count: int
    p_med: float
    position_xyz: np.ndarray
    surface_normal_xyz: np.ndarray
    edge_tangent_xyz: np.ndarray
    tangent_coherence: np.ndarray
    is_junction: np.ndarray
    geom_conf: np.ndarray
    dark_rgb: np.ndarray
    crease: np.ndarray
    valley: np.ndarray
    groove: np.ndarray
    albedo: np.ndarray
    contour: np.ndarray
    visible_views: np.ndarray
    supporting_views: np.ndarray
    observable_contradictions: np.ndarray
    independent_view_count: np.ndarray
    support_ratio: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.p_med) or self.p_med <= 0 or self.training_camera_count < 2:
            raise ValueError("Invalid field calibration")
        n = len(self.position_xyz)
        for name, a in self.arrays().items():
            shape = (n, 3) if name.endswith(('_xyz', '_rgb')) else (n,)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name}")
            a.setflags(write=False)

    def arrays(self):
        return {f.name: getattr(self, f.name) for f in fields(self)[3:]}

    def save(self, dir_path):
        root = resolve_safe_path(dir_path)
        root.mkdir(parents=True, exist_ok=True)
        path = resolve_safe_path(root / "detail_surfels.npz", [root])
        _atomic_save_npz(path, **self.arrays())
        manifest = dict(training_camera_hash=self.training_camera_hash,
                        training_camera_count=self.training_camera_count, eval_camera_count=0,
                        training_only=True, p_med=self.p_med, surfel_count=len(self.position_xyz),
                        junctions=int(self.is_junction.sum()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with _atomic_output(resolve_safe_path(root / "manifest.json", [root])) as f:
            f.write(json.dumps(manifest, indent=2, allow_nan=False).encode())

    @classmethod
    def load(cls, dir_path):
        root = resolve_safe_path(dir_path)
        meta = json.loads(resolve_safe_path(root / "manifest.json", [root]).read_text())
        path = resolve_safe_path(root / "detail_surfels.npz", [root])
        if (meta["eval_camera_count"] or not meta["training_only"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]):
            raise ValueError("Unverified field")
        with np.load(path, allow_pickle=False) as data:
            return cls(meta["training_camera_hash"], meta["training_camera_count"], meta["p_med"], **data)

    @classmethod
    def build(cls, bundle, device, *, training_only=True):
        if not training_only or bundle.eval_views:
            raise ValueError("Expected training-only bundle with no eval views")
        views = tuple(bundle.train_views)
        digest = training_hash(views)
        model = RaDeGSSurfaceModel(bundle.surface_ply_path, device, include_sh=True,
                                   orientation_cam_centers=np.stack([v.cam_center for v in views]))
        observations, samples = [], []
        for i, v in enumerate(views):
            rgb, geom = model.render_rgb_and_geometry(v.w2c, v.fx, v.fy, v.cx, v.cy, v.width, v.height, .97)
            obs, lifted = extract_observation(v, i, geom, rgb, model.render_dc_rgb(v, .97))
            observations.append(obs)
            samples.extend(lifted)
        if training_hash(views) != digest:
            raise ValueError("Camera calibration changed during extraction")
        return certify(views, observations, samples, float(bundle.median_pixel_scale), device)


@dataclass
class Observation:
    depth: np.ndarray
    alpha: np.ndarray
    ink: np.ndarray
    tangent: np.ndarray
    contour: np.ndarray
    geom_conf: np.ndarray


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-9)


def extract_observation(v, index, geom, rgb, dc):
    g = surface_geometry(v, geom)
    step, dark, normal = _surface_profiles(boundary, rgb, *boundary.grid(geom.depth.shape))
    detail = fuse_detail(rgb, dc, step, normal, g)
    z = geom.depth
    valid = (geom.alpha > .70) & np.isfinite(z) & (z > .15)
    depth = np.where(valid, z, 0.)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # Only the near bank of a discontinuity is a contour seed.
    outer = valid & (cv2.erode(valid.astype(np.uint8), kernel) == 0)
    cliff = valid & (cv2.dilate(depth, kernel) > 1.025*depth)
    contour = outer | cliff
    obs = Observation(depth, geom.alpha.astype(np.float16), detail.fused_ink.astype(np.float16),
                      detail.tangent_xy.astype(np.float16), contour, g.confidence.astype(np.float16))
    paths = [trace_oriented_ridges(detail.fused_ink, depth, tangent_xy=detail.tangent_xy,
                                   detail_confidence=detail.detail_confidence),
             trace_oriented_ridges(contour.astype(np.float32), depth)]
    channels = list(detail.detail_kind.values()) + [contour]
    samples = []
    for path in paths:
        if path is None:
            continue
        uv = path["uv"]
        x, y = np.rint(uv).astype(int).T
        x, y = x.clip(0, v.width-1), y.clip(0, v.height-1)
        idx = np.arange(len(x))
        prev, nxt = idx-1, idx+1
        prev[path["starts"]] += 1
        nxt[path["ends"]] -= 1
        # A fringe sample may be on the far side. Move the depth AND ray
        # together, and only on a discontinuity, by at most one pixel.
        u, w = uv.T.copy()
        nearest = np.where(valid[y, x], z[y, x], np.inf)
        ox, oy = x, y
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = (ox+dx).clip(0, v.width-1), (oy+dy).clip(0, v.height-1)
            move = valid[b, a] & (1.025*z[b, a] < nearest)
            nearest = np.where(move, z[b, a], nearest)
            x, y = np.where(move, a, x), np.where(move, b, y)
        moved = (x != ox) | (y != oy)
        u[moved], w[moved] = x[moved], y[moved]
        d = depth[y, x]
        point = _lift(v, u, w, d)
        n = unit(geom.normal_world[y, x])
        n *= np.where(((v.cam_center-point)*n).sum(1) < 0, -1., 1.)[:, None]
        # Intersection of the image-line backprojection plane and the sheet.
        dx, dy = (uv[nxt]-uv[prev]).T
        line = np.column_stack((-dy*v.fx, dx*v.fy, dy*(u-v.cx)-dx*(w-v.cy)))
        t = np.cross(line @ v.w2c[:3, :3], n)
        delta = point[nxt]-point[prev]
        delta -= n*(n*delta).sum(1, keepdims=True)
        same = np.maximum(abs(d[nxt]-d), abs(d[prev]-d)) <= .02*d
        t = unit(np.where((same & (np.linalg.norm(delta, axis=1) > 1.e-9))[:, None], delta, t))
        good = valid[y, x] & ((t*t).sum(1) > .9) & ((n*n).sum(1) > .9)
        samples.append(dict(position_xyz=point[good], surface_normal_xyz=n[good], edge_tangent_xyz=t[good],
                            dark_rgb=dark[y, x][good], geom_conf=g.confidence[y, x][good],
                            scores=np.stack([c[y, x][good] for c in channels], 1),
                            view_idx=np.full(good.sum(), index, np.int32)))
    return obs, samples


def aggregate(samples, p):
    def cat(key):
        return np.concatenate([s[key] for s in samples]).astype(np.float32)

    xyz = cat("position_xyz")
    _, group = np.unique(np.floor(xyz/(1.2*p)).astype(np.int64), axis=0, return_inverse=True)
    group = group.ravel()
    scores, conf = cat("scores"), cat("geom_conf")
    weights = (.15 + conf) * (.1 + scores.max(1))
    total = np.bincount(group, weights)

    def mean(a):
        return np.stack([np.bincount(group, weights*x)/total for x in a.T], 1).astype(np.float32)

    t = cat("edge_tangent_xyz")
    tensor = mean((t[:, :, None]*t[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
    ev, axes = np.linalg.eigh(tensor)
    coherence = ev[:, 2] / np.maximum(ev[:, 2]+ev[:, 1], 1.e-8)
    return dict(position_xyz=mean(xyz), surface_normal_xyz=unit(mean(cat("surface_normal_xyz"))),
                edge_tangent_xyz=axes[:, :, 2], tangent_coherence=coherence, is_junction=coherence < .74,
                dark_rgb=mean(cat("dark_rgb")), geom_conf=mean(conf[:, None])[:, 0],
                **dict(zip(("crease", "valley", "groove", "albedo", "contour"), mean(scores).T)))


@torch.no_grad()
def verify(data, views, observations, p, device):
    """Batch candidates on device. Count a camera once, regardless of seed multiplicity."""
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    xyz, t, n, contour = [tensor(data[k]) for k in
                          ("position_xyz", "edge_tangent_xyz", "surface_normal_xyz", "contour")]
    visible, support, independent, grazing = torch.zeros((4, len(t)), dtype=torch.int32, device=device)
    directions, selected, selected_grazing = [], [], []
    offsets = torch.cartesian_prod(*[torch.arange(-2, 3, device=device)]*2)
    for v, obs in zip(views, observations):
        pose = tensor(v.w2c)
        cam = xyz @ pose[:3, :3].T + pose[:3, 3]
        delta = t @ pose[:3, :3].T
        z = cam[:, 2]
        xy = cam[:, :2]/z[:, None].clamp_min(1.e-8)
        f = tensor([v.fx, v.fy])
        uv = xy*f + tensor([v.cx, v.cy])
        x, y = uv.round().long().T
        valid = (z > .15) & (x >= 0) & (y >= 0) & (x < v.width) & (y < v.height)
        x, y = x.clamp(0, v.width-1), y.clamp(0, v.height-1)
        depth = tensor(obs.depth)
        margin = (.015*z).clamp_min(2.5*p)
        seen = valid & (tensor(obs.alpha)[y, x] > .70) & ((depth[y, x]-z).abs() <= margin)
        visible += seen
        ids = torch.where(seen)[0]
        tangent = torch.nn.functional.normalize((delta[:, :2]-xy*delta[:, 2:])*f, dim=1)
        ink, axis, cliff = tensor(obs.ink), tensor(obs.tangent), tensor(obs.contour)
        hit, rim = torch.zeros((2, len(t)), dtype=torch.bool, device=device)
        for i in ids.split(65536):
            coords = uv[i, None].round().long() + offsets
            a, b = coords.unbind(-1)
            near = ((coords-uv[i, None]).square().sum(-1) <= 4.)
            a, b = a.clamp(0, v.width-1), b.clamp(0, v.height-1)
            near &= (depth[b, a]-z[i, None]).abs() <= margin[i, None]
            aligned = (axis[b, a]*tangent[i, None]).sum(-1).abs() >= np.cos(np.deg2rad(28))
            rim[i] = (contour[i] >= .4) & ((cliff[b, a] > .5) & near).any(1)
            hit[i] = rim[i] | (near & (ink[b, a] >= .21) & aligned).any(1)
        support += hit
        direction = torch.nn.functional.normalize(tensor(v.cam_center)-xyz, dim=1)
        grazes = rim & ((direction*n).sum(1).abs() < .58)
        for old, old_hit, old_graze in zip(directions, selected, selected_grazing):
            close = (old*direction).sum(1) > np.cos(np.deg2rad(8))
            hit &= ~(close & old_hit)
            grazes &= ~(close & old_graze)
        directions.append(direction)
        selected.append(hit)
        selected_grazing.append(grazes)
        independent += hit
        grazing += grazes
    ratio = support/visible.clamp_min(1)
    keep = ((independent >= 3) & (ratio >= .35)) | ((grazing >= 2) & (contour >= .6))
    data.update(visible_views=visible.cpu().numpy(), supporting_views=support.cpu().numpy(),
                observable_contradictions=(visible-support).cpu().numpy(),
                independent_view_count=independent.cpu().numpy(), support_ratio=ratio.cpu().numpy())
    return {k: a[keep.cpu().numpy()] for k, a in data.items()}


def certify(views, observations, samples, p, device="cpu"):
    digest = training_hash(views)
    if len(observations) != len(views):
        raise ValueError("Expected one observation per training camera")
    if not samples or not any(len(s["position_xyz"]) for s in samples):
        raise ValueError("No foreground detail samples")
    return MultiviewDetailField(digest, len(views), p,
                                **verify(aggregate(samples, p), views, observations, p, device))
