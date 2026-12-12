"""Batched double-precision evaluation of the crease map's chart stencils."""

import numpy as np
import torch
import triton
import triton.language as tl

from .schema_and_io import PLANE
from .unified_clamping import boundary, camber, nearest_segments


@triton.jit
def _half_angle(x, y, xx, yy):
    cross = x * yy - y * xx
    dot = x * xx + y * yy
    norm = tl.sqrt((x * x + y * y) * (xx * xx + yy * yy))
    return tl.where(
        dot >= 0,
        tl.where(cross == 0, 0.0, cross / (norm + dot)),
        tl.where(cross == 0, 1.633123935319537e16, (norm - dot) / cross),
    )


@triton.jit
def _chart_shift(Q, LOOP, DISP, OUT, N: tl.constexpr, B: tl.constexpr, PLANE_MODE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    u = tl.load(Q + 2 * row)
    v = tl.load(Q + 2 * row + 1)
    a = tl.load(LOOP + 2 * (i % N))
    b = tl.load(LOOP + 2 * (i % N) + 1)
    c = tl.load(LOOP + 2 * ((i + 1) % N))
    d = tl.load(LOOP + 2 * ((i + 1) % N) + 1)
    if PLANE_MODE:
        x = a - u
        y = b - v
        xx = c - u
        yy = d - v
        length = tl.maximum(tl.sqrt(x * x + y * y), 1e-14)
        half = _half_angle(x, y, xx, yy)
        # Each vertex contributes to the two adjacent directed edges.
        px = tl.load(LOOP + 2 * ((i + N - 1) % N)) - u
        py = tl.load(LOOP + 2 * ((i + N - 1) % N) + 1) - v
        prev = _half_angle(px, py, x, y)
        w = tl.where(i < N, (half + prev) / length, 0.0)
        total = tl.sum(w, 0)
        valid = (tl.abs(total) > 1e-9) & (tl.max(tl.abs(w), 0) < 10 * tl.abs(total))
        w = tl.where(valid, w, tl.where(i < N, 1.0 / (length * length), 0.0))
        w = w / tl.sum(w, 0)
    else:
        length = tl.sqrt(u * u + v * v)
        dx = u / tl.maximum(length, 1e-20)
        dy = v / tl.maximum(length, 1e-20)
        ex = c - a
        ey = d - b
        den = dx * ey - dy * ex
        den = tl.where(tl.abs(den) > 1e-14, den, float("inf"))
        frac = (a * dy - b * dx) / den
        radius = tl.where((frac >= 0) & (frac <= 1), (a * ey - b * ex) / den, 0.0)
        best = tl.max(tl.where(i < N, radius, -float("inf")), 0)
        j = tl.min(tl.where((i < N) & (radius == best), i, B), 0)
        t = tl.sum(tl.where(i == j, tl.minimum(1.0, tl.maximum(0.0, frac)), 0.0), 0)
        rho = tl.minimum(1.0, length / tl.maximum(best, 1e-10))
        w = (
            rho
            * rho
            * (3.0 - 2.0 * rho)
            * (tl.where(i == j, 1.0 - t, 0.0) + tl.where(i == (j + 1) % N, t, 0.0))
        )
    for k in tl.static_range(3):
        value = tl.load(DISP + 3 * i + k, mask=i < N, other=0.0)
        tl.store(OUT + 3 * row + k, tl.sum(w * value, 0))


def surface_batch(e, starts, ends, delta, width):
    """Use the CPU callback on the exact projected feet, including nonlinear edits."""

    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=torch.float64)

    loop = boundary(e)
    world = e.local_origin + np.c_[loop, camber(e, loop)[0]] @ e.local_axes
    j, t, d = nearest_segments(world, starts, ends)
    vec = ends - starts
    ratio = np.clip(d / width, 0, 1)
    disp = tensor(
        (1 - ratio * ratio * (3 - 2 * ratio))[:, None] * delta(starts[j] + t[:, None] * vec[j])
    )
    contour, axes, origin = tensor(loop), tensor(e.local_axes), tensor(e.local_origin)
    a, segments, length2 = tensor(starts), tensor(vec), tensor((vec * vec).sum(1))
    coeff = tensor(np.zeros(6) if e.archetype == PLANE else e.camber_coeffs)
    step = torch.cat(
        (
            torch.zeros((1, 2), device="cuda", dtype=axes.dtype),
            torch.eye(2, device="cuda", dtype=axes.dtype) * width * 1e-4,
            -torch.eye(2, device="cuda", dtype=axes.dtype) * width * 1e-4,
        )
    )
    sign = np.sign(np.linalg.det(e.local_axes))

    def unit(x):
        return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-20)

    def evaluate(points):
        x = tensor(points)
        q = (x - origin) @ axes.T
        uv = (q[:, None, :2] + step).reshape(-1, 2)
        shift = torch.empty((len(uv), 3), device=x.device, dtype=x.dtype)
        _chart_shift[(len(uv),)](
            uv,
            contour,
            disp,
            shift,
            len(loop),
            triton.next_power_of_2(len(loop)),
            e.archetype == PLANE,
            enable_fp_fusion=False,
        )
        u, v = uv.T
        h = (
            coeff[0]
            + coeff[1] * u
            + coeff[2] * v
            + coeff[3] * u * u
            + coeff[4] * u * v
            + coeff[5] * v * v
        )
        surface = (origin + torch.cat((uv, h[:, None]), 1) @ axes + shift).reshape(-1, 5, 3)
        center, up, vp, um, vm = surface.unbind(1)
        normal = unit(torch.cross(up - um, vp - vm, dim=1)) * sign
        u, v = q[:, :2].T
        gu = coeff[1] + 2 * coeff[3] * u + coeff[4] * v
        gv = coeff[2] + coeff[4] * u + 2 * coeff[5] * v
        rest = unit(torch.stack((-gu, -gv, torch.ones_like(gu)), 1) @ axes)
        cross = torch.cross(rest, normal, dim=1)
        tilt = torch.cross(cross, axes[2].expand_as(cross), dim=1)
        rotated = (
            axes[2]
            + tilt
            + torch.cross(cross, tilt, dim=1)
            / (1 + (rest * normal).sum(1, keepdim=True)).clamp_min(1e-10)
        )
        y = center + (q[:, 2] - h[::5])[:, None] * rotated
        offsets = x[:, None] - a
        t = ((offsets * segments).sum(2) / length2.clamp_min(1e-20)).clamp(0, 1)
        ds = ((offsets - t[:, :, None] * segments) ** 2).sum(2)
        d, j = ds.min(1)
        foot = a[j] + t.gather(1, j[:, None]) * segments[j]
        val = tensor(delta(foot.cpu().numpy()))
        r = (d.sqrt() / width).clamp(0, 1)
        return (y + (1 - r * r * (3 - 2 * r))[:, None] * (x + val - y)).cpu().numpy()

    def mapping(points):
        # Bound the temporary point-by-segment projection for multi-crease edits.
        limit = max(1, min(32768, 1000000 // len(segments)))
        return np.concatenate([evaluate(points[i : i + limit]) for i in range(0, len(points), limit)])

    return mapping
