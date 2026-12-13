"""Visibility calibration for subpixel detail ribbons on white paper."""
from __future__ import annotations

import numpy as np


def _unit(x):
    return np.clip(np.nan_to_num(np.asarray(x, np.float32)), 0., 1.)


def calibrate_detail(peak, coherence, density, rgb, width, *, geometry=0., opacity=.86,
                     alpha_max=.96, darkness_max=.78, paper_rgb=(1., 1., 1.)):
    """Return target darkness, source-over opacity and supported artistic width.

    Coverage approximates the darker of the two nearest pixels under box
    filtering. Reserve a margin above 24% for phase and tint variation.
    """
    peak, coherence, density, geometry = map(_unit, (peak, coherence, density, geometry))
    paper = _unit(paper_rgb)
    if np.all(paper == 1.):
        contrast = 1. - _unit(rgb).mean(-1)  # Frozen H12 white-paper response.
    else:
        delta = _unit(rgb) - paper
        weights = np.array([.2126, .7152, .0722], np.float32)
        contrast = np.maximum(abs((delta * weights).sum(-1)), .35*np.linalg.norm(delta, axis=-1)/np.sqrt(3.))
    width = np.clip(np.nan_to_num(np.asarray(width, np.float32)), .65, 2.8)
    coherent = _unit((coherence - .22) / .48)
    strength = _unit((peak - .14) / .20)
    crowded = _unit((density - .11) / .20)
    certainty = np.maximum(geometry, coherent * strength)
    certainty *= 1. - .65 * crowded * (1. - geometry) * (1. - .6 * strength)
    wash = _unit(opacity) * peak * contrast * (.45 + .55 * coherent)
    wash *= 1. - .80 * crowded * (1. - certainty)
    floor = (.36 + .09 * strength) * certainty * _unit(opacity / .75)
    target = np.minimum(_unit(darkness_max), np.maximum(wash, floor))

    def coverage(w):
        return np.minimum(1., .69 * w)

    limit = _unit(alpha_max)
    saturated = target > limit * contrast * coverage(width)
    support = saturated & (certainty > .68) & (width < 1.35)
    width = width + np.where(support, np.minimum(.23, 1.35 - width), 0.)
    alpha = np.clip(target / (contrast * coverage(width) + 1e-6), 0., limit)
    return target, alpha, width
