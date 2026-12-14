"""Oriented surface detail from native depth, camera normals and rendered radiance."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .c2l50_boundary import blur, deriv, detect_narrow_grooves, grid, remap


def _dot(a, b):
    return np.einsum("ijk,ijk->ij", a, b)


def _unit(a):
    return a / np.sqrt(np.maximum(_dot(a, a), 1.e-12))[..., None]


def _ramp(x, start, end):
    return np.clip((x-start)/(end-start), 0., 1.)


@dataclass
class SurfaceGeometry:
    fine_deg: np.ndarray
    medium_deg: np.ndarray
    sign: np.ndarray
    confidence: np.ndarray
    fold: np.ndarray
    cliff: np.ndarray
    fold_normal: np.ndarray
    cliff_normal: np.ndarray
    fold_corrob: np.ndarray


@dataclass
class DetailField:
    fused_ink: np.ndarray
    tangent_xy: np.ndarray
    detail_confidence: np.ndarray
    detail_kind: dict[str, np.ndarray]
    specular_gain: np.ndarray


def surface_geometry(view, geom):
    """Estimate the signed normal change along the principal tensor axis."""
    z = np.nan_to_num(np.asarray(geom.depth, np.float32))
    u, v = grid(z.shape)
    points = np.stack(((u-view.cx)*z/view.fx, (v-view.cy)*z/view.fy, z), -1)
    conf = geom.geom_conf
    valid = (geom.alpha > .3) & (z > .1)
    normal = _unit(blur(np.where(valid[..., None], geom.normal_cam, 0.).astype(np.float32), .8))
    du, dv = deriv(normal)
    xx, xy, yy = [blur(_dot(a, b), 1.2) for a, b in ((du, du), (du, dv), (dv, dv))]
    coherence = np.hypot(xx-yy, 2*xy) / (xx+yy+1.e-9)
    theta = .5*np.arctan2(2*xy, xx-yy)
    nx, ny = np.cos(theta), np.sin(theta)

    def signed_pair(radius):
        left = (u-radius*nx, v-radius*ny)
        right = (u+radius*nx, v+radius*ny)
        p, q = remap(points, *left), remap(points, *right)
        a, b = _unit(remap(normal, *left)), _unit(remap(normal, *right))
        lo = np.minimum(z, np.minimum(p[..., 2], q[..., 2]))
        hi = np.maximum(z, np.maximum(p[..., 2], q[..., 2]))
        same = valid & (hi-lo <= .025*lo) & (_dot(a, a) > .9) & (_dot(b, b) > .9)
        delta = b-a
        angle = np.rad2deg(2*np.arcsin(np.minimum(.5*np.sqrt(_dot(delta, delta)), 1.)))
        return np.where(same, angle, 0.), np.sign(_dot(delta, q-p))

    fine, sign = signed_pair(1.5)
    medium, other = signed_pair(3.)
    # Persistent angle, with a fine-scale preference over smooth curvature.
    strength = np.minimum(fine, medium*1.1)
    sharp = _ramp(fine/(medium+1.e-5), .38, .85)
    agreement = (sign == other) & (sign != 0)
    persistent = agreement * _ramp(coherence, .55, .90) * (.42+.58*sharp)
    reliable = conf * _ramp(conf, .40, .90)
    fold = (strength / (strength+17.)) * _ramp(strength, 15., 32.) * persistent * reliable
    fold_corrob = _ramp(strength, 10., 20.) * persistent * conf
    # Require a localized depth change. A slant has a nearly constant gradient.
    dx, dy = deriv(z)
    cliff_n = _unit(np.stack((dx, dy), -1))
    jump = np.nan_to_num(geom.depth_jump)
    contrast = jump / (blur(jump, 2.)+.001)
    cliff = .67*_ramp(jump, .015, .042)*_ramp(contrast, 1.15, 1.90)*reliable*valid
    return SurfaceGeometry(fine, medium, sign, conf, fold, cliff,
                           np.stack((nx, ny), -1), cliff_n, fold_corrob)


def specular_gain(full, dc, support):
    """Only discount bright positive SH excursions lacking directional DC support."""
    if dc is None:
        return np.ones_like(support)
    luma = np.array([[.2126, .7152, .0722]], np.float32)
    y, base = [cv2.transform(image, luma) for image in (full, dc)]
    residual = full-dc
    norm = np.sqrt(_dot(residual, residual))
    delta = y-base
    highlight = (_ramp(y, .62, .77)*_ramp(delta, .08, .17) *
                 _ramp(delta/(norm+.001), .25, .54)*_ramp(norm, .13, .24))
    # Attribute the edge at either side of a highlight to its local peak.
    kernel = np.ones((3, 3), np.uint8)
    gx, gy = deriv(blur(y, .75))
    dx, dy = deriv(blur(base, .75))
    power = gx*gx+gy*gy
    corroborated = abs(dx*gx+dy*gy)/(power+.0001)
    glare = cv2.dilate(highlight, kernel)*_ramp(power, .00004, .0006)
    glare *= (1.-_ramp(corroborated, .10, .48))*(1.-_ramp(cv2.dilate(support, kernel), .04, .22))
    # Extend only inside the highlight to reach the top of a bright ridge
    # where the two opposing derivatives cancel.
    peak = cv2.dilate(glare, kernel)*highlight*(1.-_ramp(support, .04, .22))
    return 1.-.70*np.maximum(glare, peak)


def _groove_retain(rgb, groove, groove_n, step, step_n):
    """Project only surviving dark centers onto their own aligned flanks."""
    y = cv2.transform(rgb, np.array([[.2126, .7152, .0722]], np.float32))
    dark = np.where((y < blur(y, 1.)) & (groove >= .25), groove, 0.)
    u, v = grid(y.shape)
    nx, ny = np.moveaxis(groove_n, -1, 0)
    # Threshold before interpolation so oblique seams get the same radius.
    winner = dark
    for d in (-2., -1., 1., 2.):
        winner = np.maximum(winner, remap(dark, u+d*nx, v+d*ny))
    aligned = _ramp(abs(_dot(step_n, groove_n)), .64, .85)
    return 1. - aligned * _ramp(winner, .10, .32) * _ramp(winner/(step+.001), .25, .50)


def fuse_detail(full_rgb, dc_rgb, step, step_normal, geometry, step_confidence=None, *, prior=None):
    """Add independent creases and narrow grooves to the calibrated RGB field."""
    g = geometry
    physical_corrob = np.maximum(g.fold_corrob, g.cliff)
    gain = specular_gain(full_rgb, dc_rgb, physical_corrob)
    # Re-evaluate flank ownership after glare and crowd filtering. The
    # detector's original retain map also includes weak and bright centers.
    groove, _, groove_n = detect_narrow_grooves(full_rgb)
    density = blur((groove > .14).astype(np.float32), 3.)
    crowd = _ramp(density, .065, .18)*(1.-_ramp(physical_corrob, .04, .25))
    groove *= gain*(1.-.48*crowd*(1.-_ramp(groove, .30, .62)))
    nearby = cv2.dilate(step, np.ones((3, 3), np.uint8))
    groove *= np.maximum(_ramp(nearby, .06, .18), _ramp(groove, .50, .75))
    retain = _groove_retain(full_rgb, groove, groove_n, step, step_normal)
    step = step * gain * retain

    # A profile shoulder may support an existing step, never create a peak.
    groove = np.maximum(groove, np.minimum(step, blur(groove, 2.)))
    photo = np.maximum(step, groove)
    photo_n = np.where((groove > step)[..., None], groove_n, step_normal)
    fold = g.fold * _ramp(g.fold, .46, .65)
    geom_n = np.where((g.cliff > fold)[..., None], g.cliff_normal, g.fold_normal)
    # Soft folds can only corroborate. They never enter the ink maximum.
    physical_standalone = np.maximum(fold, g.cliff)
    crease = physical_standalone * np.maximum(retain, _ramp(groove, .08, .25))
    ink = np.maximum(photo, crease)

    # The tracer passes this map to calibrate_detail in place of H11-A's
    # depth/fold support. Keep that support as the floor for unmodified steps.
    baseline = step if step_confidence is None else step_confidence
    aligned = _ramp(abs(_dot(photo_n, g.fold_normal)), .7, 1.)
    shared = np.minimum(g.fold_corrob, photo) * aligned
    confidence = np.maximum(1.6*crease, groove)
    confidence += shared * _ramp(confidence, 0., .1)
    profile_support = np.minimum(step*4.5, _ramp(groove, 0., .012))
    confidence = np.maximum(baseline, np.maximum(confidence, profile_support)).clip(0., 1.)

    normal = _unit(np.where((crease > photo)[..., None], geom_n, photo_n))
    tangent = np.stack((-normal[..., 1], normal[..., 0]), -1)
    valley = (g.sign < 0) & (fold >= g.cliff)
    kinds = dict(geom_ridge=crease*(~valley), geom_valley=crease*valley,
                 photo_groove=groove, photo_step=step)
    if prior is not None:
        strength, axis = prior
        # Only amplify measured ridges. Antipodal tangents describe the same line.
        cosine = _dot(tangent, axis)
        agreement = _ramp(abs(cosine), np.float32(np.cos(np.deg2rad(30))), .97)
        support = strength * agreement * _ramp(ink, .025, .105)
        weak = 1.-_ramp(ink, .20, .48)
        transient = weak*(1.-_ramp(physical_corrob, .02, .2))*(1.-support)
        ink = ink*(1.-.035*transient + .72*weak*support)
        tangent = _unit(tangent + (.55*weak*support*np.sign(cosine))[..., None]*axis)
        confidence = np.maximum(confidence, support)
    return DetailField(ink, tangent, confidence, kinds, gain)
