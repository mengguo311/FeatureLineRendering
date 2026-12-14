"""RGB-only image-space boundary profiles and continuous soft ink.

Classic Gaussian derivatives/structure tensor are existing components. This is
an independent prototype, not a reproduction of CLD/FDoG. No 3D inputs exist in
the core API. Normal signs use nx >= 0; the field itself is unoriented.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import wraps

import cv2
import numpy as np
from scipy.ndimage import label


def _parallel_profile_fitter(fit_profiles):
    """Batch independent C2L50 ridge fits while retaining full-frame sampling coordinates."""

    @wraps(fit_profiles)
    def fit(rgb, field, ridge, cfg):
        if ridge.size < 262144 or np.count_nonzero(ridge) < 8192:
            return fit_profiles(rgb, field, ridge, cfg)

        # Only partition the ownership of ridge centers. Every fit still samples the
        # original RGB and tensor field, including neighbors across partition edges.
        def fit_rows(bounds):
            start, stop = bounds
            owned = np.zeros_like(ridge)
            owned[start:stop] = ridge[start:stop]
            return fit_profiles(rgb, field, owned, cfg)

        edges = np.linspace(0, len(ridge), 5, dtype=int)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pieces = list(pool.map(fit_rows, zip(edges[:-1], edges[1:])))
        # offsets is the common 1-D sampling stencil. All other profile arrays
        # have one row per ridge, in the detector's original row-major order.
        return {
            key: value if key == "offsets" else np.concatenate([part[key] for part in pieces])
            for key, value in pieces[0].items()
        }

    return fit


DEFAULT = dict(
    scales=[0.7, 1.4, 2.8],
    tensor_sigma=2.0,
    gradient_floor=0.0007,
    response_scale=0.035,
    profile_radius=9,
    contrast_min=0.025,
    plateau_max=0.045,
    residual_max=0.055,
    backtrack_max=0.4,
    coherence_min=0.22,
    weak=0.075,
    strong=0.22,
    ink_sigma=0.5,
    temporal_mix=0.3,
    temporal_delta=0.12,
    flow_fb_max=1.5,
    flow_photo_max=0.08,
    control_delta=0.08,
)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT101)


def grid(shape):
    y, x = np.mgrid[: shape[0], : shape[1]]
    return x.astype(np.float32), y.astype(np.float32)


def remap(a, x, y):
    if x.shape[0] >= 30000:
        return np.concatenate(
            [remap(a, x[i : i + 16000], y[i : i + 16000]) for i in range(0, x.shape[0], 16000)], axis=0
        )
    return cv2.remap(
        a, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
    )


def deriv(a):
    return cv2.Scharr(a, cv2.CV_32F, 1, 0) / 32.0, cv2.Scharr(a, cv2.CV_32F, 0, 1) / 32.0


def tensor_field(rgb, cfg, color=True):
    if color:
        # Orthonormal opponents plus a Rec.709 luminance channel.
        channels = np.stack(
            [
                rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32),
                (rgb[..., 0] - rgb[..., 1]) * 0.70710678,
                (rgb[..., 0] + rgb[..., 1] - 2 * rgb[..., 2]) * 0.40824829,
            ],
            -1,
        )
    else:
        channels = (rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    tensors = []
    angles = []
    mags = []
    for s in cfg["scales"]:
        g = blur(channels, s)
        if g.ndim == 2:
            g = g[..., None]
        gx, gy = deriv(g)
        if gx.ndim == 2:
            gx = gx[..., None]
            gy = gy[..., None]
        jxx = blur(np.sum(gx * gx, -1), cfg["tensor_sigma"])
        jxy = blur(np.sum(gx * gy, -1), cfg["tensor_sigma"])
        jyy = blur(np.sum(gy * gy, -1), cfg["tensor_sigma"])
        tensors.append((jxx, jxy, jyy))
        angles.append(np.arctan2(2 * jxy, jxx - jyy))
        mags.append(np.sqrt(np.sum(gx * gx + gy * gy, -1)))
    # Spatial tensor integration regularizes the double-angle orientation.
    jxx, jxy, jyy = [sum(t[k] for t in tensors) / len(tensors) for k in range(3)]
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    coh = d / (jxx + jyy + 1e-10)
    phi = np.arctan2(2 * jxy, jxx - jyy)
    ang = phi * 0.5
    normal = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)
    weights = np.stack(mags)
    phis = np.stack(angles)
    agreement = np.sqrt(np.sum(weights * np.cos(phis), 0) ** 2 + np.sum(weights * np.sin(phis), 0) ** 2) / (
        weights.sum(0) + 1e-9
    )
    mag = np.max(weights, axis=0)
    x, y = grid(mag.shape)
    tx = -normal[..., 1]
    ty = normal[..., 0]
    orient_support = np.zeros_like(mag)
    magnitude_support = np.zeros_like(mag)
    for s in [-3, -2, -1, 1, 2, 3]:
        cx = x + s * tx
        cy = y + s * ty
        orient_support += 0.5 + 0.5 * (
            remap(np.cos(phi), cx, cy) * np.cos(phi) + remap(np.sin(phi), cx, cy) * np.sin(phi)
        )
        magnitude_support += np.minimum(remap(mag, cx, cy) / (mag + 1e-8), 1.0)
    support = (orient_support / 6) * (magnitude_support / 6)
    confidence = np.clip(coh * agreement * (0.35 + 0.65 * support), 0, 1)
    return dict(
        normal=normal,
        magnitude=mag,
        coherence=coh,
        agreement=agreement,
        support=support,
        confidence=confidence,
    )


def ridge_mask(mag, normal):
    x, y = grid(mag.shape)
    nx, ny = normal[..., 0], normal[..., 1]
    return (mag >= remap(mag, x + nx, y + ny)) & (mag > remap(mag, x - nx, y - ny))


@_parallel_profile_fitter
def fit_profiles(rgb, field, ridge, cfg):
    radius = cfg["profile_radius"]
    allowed = ridge & (field["magnitude"] > cfg["gradient_floor"])
    allowed[: radius + 2] = False
    allowed[-radius - 2 :] = False
    allowed[:, : radius + 2] = False
    allowed[:, -radius - 2 :] = False
    yy, xx = np.nonzero(allowed)
    xy = np.stack([xx, yy], 1).astype(np.float32)
    n = field["normal"][yy, xx]
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    count = len(xy)
    if count:
        sample = remap(rgb, xx[:, None] + n[:, 0, None] * offsets, yy[:, None] + n[:, 1, None] * offsets)
        minus = np.median(sample[:, :3], axis=1)
        plus = np.median(sample[:, -3:], axis=1)
        delta = plus - minus
        d2 = np.sum(delta * delta, 1)
        contrast = np.sqrt(d2 / 3.0)
        plateau = np.sqrt(
            (
                np.mean((sample[:, :3] - minus[:, None]) ** 2, (1, 2))
                + np.mean((sample[:, -3:] - plus[:, None]) ** 2, (1, 2))
            )
            / 2.0
        )
        fraction = np.sum((sample - minus[:, None]) * delta[:, None], 2) / (d2[:, None] + 1e-12)
        # A bounded monotone logistic family, fit in local normal coordinates.
        centers = np.arange(-2, 2.01, 0.5, dtype=np.float32)
        widths = np.array([0.7, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0], np.float32)
        params = np.array([(c, v) for c in centers for v in widths], np.float32)
        templates = 1 / (
            1
            + np.exp(np.clip(-(offsets[None] - params[:, 0, None]) * 4.394449 / params[:, 1, None], -60, 60))
        )
        best = np.empty(count, int)
        for start in range(0, count, 2048):
            f = fraction[start : start + 2048]
            errors = np.mean((f[:, None, :] - templates[None]) ** 2, 2)
            best[start : start + len(f)] = errors.argmin(1)
        center, width = params[best, 0], params[best, 1]
        fitted = minus[:, None] + delta[:, None] * templates[best, :, None]
        residual = np.sqrt(np.mean((sample - fitted) ** 2, (1, 2)))
        diff = np.diff(fraction, axis=1)
        backtrack = np.sum(np.maximum(-diff, 0), axis=1)
        confidence = field["confidence"][yy, xx]
        valid = (
            (contrast >= cfg["contrast_min"])
            & (plateau <= cfg["plateau_max"])
            & (residual <= cfg["residual_max"])
            & (backtrack <= cfg["backtrack_max"])
            & (abs(center) <= 1.75)
            & (confidence >= cfg["coherence_min"])
        )
        quality = (
            confidence
            * (1 - np.exp(-contrast / 0.08))
            * np.exp(-plateau / 0.035 - residual / 0.06 - backtrack)
        )
        # Rejection codes are evidence categories, never semantic "bad detail".
        reason = np.zeros(count, np.uint8)
        reason[confidence < cfg["coherence_min"]] = 1
        reason[abs(center) > 1.75] = 2
        reason[backtrack > cfg["backtrack_max"]] = 3
        reason[residual > cfg["residual_max"]] = 4
        reason[plateau > cfg["plateau_max"]] = 5
        reason[contrast < cfg["contrast_min"]] = 6
    else:
        sample = np.empty((0, len(offsets), 3), np.float32)
        minus = plus = delta = np.empty((0, 3), np.float32)
        contrast = plateau = center = width = residual = backtrack = quality = np.empty(0, np.float32)
        valid = np.empty(0, bool)
        reason = np.empty(0, np.uint8)
    return dict(
        xy=xy,
        normal=n,
        offsets=offsets,
        samples=sample,
        minus=minus,
        plus=plus,
        signed_contrast=delta,
        contrast=contrast,
        plateau_variance=plateau**2,
        center=center,
        width=width,
        residual=residual,
        backtrack=backtrack,
        quality=quality,
        valid=valid,
        rejection=reason,
    )


def hysteresis(soft, weak, strong):
    labels, num = label(soft >= weak, np.ones((3, 3)))
    live = np.unique(labels[soft >= strong])
    live = live[live != 0]
    return np.isin(labels, live)


def tangent_support(soft, normal, confidence):
    x, y = grid(soft.shape)
    tx = -normal[..., 1]
    ty = normal[..., 0]
    neighbors = (remap(soft, x + tx, y + ty) + remap(soft, x - tx, y - ty)) * 0.5
    # Only small current-evidence gaps may be joined; no fragment-count voting.
    return np.maximum(soft, neighbors * 0.5 * confidence)


def analyze(rgb, cfg=None):
    cfg = {**DEFAULT, **(cfg or {})}
    rgb = np.asarray(rgb, np.float32)
    field = tensor_field(rgb, cfg)
    ridge = ridge_mask(field["magnitude"], field["normal"])
    raw = (1 - np.exp(-field["magnitude"] / cfg["response_scale"])).astype(np.float32)
    detail = raw * ridge * (0.55 + 0.45 * field["confidence"])
    detail = tangent_support(detail, field["normal"], field["confidence"])
    profiles = fit_profiles(rgb, field, ridge, cfg)
    structural = np.zeros(rgb.shape[:2], np.float32)
    quality_map = structural.copy()
    width_map = structural.copy()
    if len(profiles["xy"]):
        xy = profiles["xy"].astype(int)
        xs, ys = xy.T
        quality_map[ys, xs] = profiles["quality"]
        width_map[ys, xs] = profiles["width"]
        structural[ys, xs] = np.sqrt(profiles["quality"]) * profiles["valid"]
    structural = tangent_support(structural, field["normal"], field["confidence"])
    structural *= hysteresis(structural, cfg["weak"], cfg["strong"])
    # Generous detail remains visible even if it has no trustworthy plateau fit.
    union = np.maximum(detail, structural)
    unknown = raw * (1 - np.clip(blur(structural, 1.0) * 3, 0, 1))
    classmap = np.zeros(rgb.shape[:2], np.uint8)
    classmap[detail >= cfg["weak"]] = 2
    classmap[structural >= cfg["weak"]] = 1
    return dict(
        **field,
        raw=raw,
        detail=detail.astype(np.float32),
        structural=structural,
        union=union.astype(np.float32),
        unknown=unknown.astype(np.float32),
        classmap=classmap,
        profile_confidence=quality_map,
        width_map=width_map,
        profiles=profiles
    )


def ink(soft, gain=1.0, sigma=0.5):
    # Identical black-on-white presentation for all arms. Soft maps remain saved.
    a = np.clip(soft * gain, 0, 1)
    if sigma:
        a = np.maximum(a, blur(a, sigma) * 0.8)
    return np.repeat((1 - a)[..., None], 3, axis=2).astype(np.float32)


def detect_narrow_grooves(rgb, scales=(1.5, 2.5)):
    """Compete symmetric dark and bright profiles against monotone edges.

    Integrating squared derivatives retains the normal even where the opposing
    gradients cancel. Keep both equal central samples for subpixel peak fitting.
    """
    y = blur(cv2.transform(np.asarray(rgb, np.float32),
                           np.array([[.2126, .7152, .0722]], np.float32)), .55)
    dx, dy = deriv(y)
    a, b, energy = (blur(v, 1.25) for v in (dx*dx-dy*dy, 2*dx*dy, dx*dx+dy*dy))
    coherence = np.hypot(a, b) / (energy + 1.e-9)
    theta = .5*np.arctan2(b, a)
    nx, ny = np.cos(theta), np.sin(theta)
    u, v = grid(y.shape)

    def sample(field, offset):
        return remap(field, u + offset*nx, v + offset*ny)

    center = np.zeros_like(y)
    for r in scales:
        left, right = sample(y, -r)-y, sample(y, r)-y
        depth = np.minimum(abs(left), abs(right))
        balance = abs(left-right) / (depth + .01)
        valid = (left*right > 0) & (depth > .027) & (coherence >= .35) & (balance < .85)
        strength = (1.-np.exp(-depth/.135)) * (1.-.42*balance) * (.45+.55*coherence)
        center = np.maximum(center, np.where(valid, strength, 0.))
    # Reduce broad troughs to their central maximum, then project the winner
    # onto the competing flanks, including the space between pixel centers.
    peak = np.maximum(sample(center, -1.), sample(center, 1.))
    center *= center >= peak - .002
    winner = np.maximum.reduce([center] + [sample(center, d) for d in (-2., -1., 1., 2.)])
    retain = 1. - np.clip((winner-.10)/.22, 0., 1.)
    return center, retain, np.stack((nx, ny), -1)
