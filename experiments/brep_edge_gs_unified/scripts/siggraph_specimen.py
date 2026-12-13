"""Independent procedural observations. Recovery receives blade membership and axial direction."""

import numpy as np
import cv2
from scipy.spatial import cKDTree
from brep_unified.schema_and_io import GaussianCloud
from brep_unified import botanical_vein_mechanics as vein


def dynamics(spines):
    # Independent solution of q'' + 2 zeta omega q' + omega² q = F.
    # Constant step gust and unit initial impulse with the same damping.
    dt = 1 / 960
    t = np.arange(1, 961) * dt
    response = []
    for k in (0.25, 1, 4):
        w = 2 * np.pi * np.sqrt(k)
        g = 0.12 * w
        h = np.sqrt(w * w - g * g)
        for gust in (False, True):
            exact = (
                (1 - np.exp(-g * t) * (np.cos(h * t) + g / h * np.sin(h * t))) / w**2
                if gust
                else np.exp(-g * t) * np.sin(h * t) / h
            )
            state = vein.CausalVeinState(
                spines, np.tile([0, 1, 0], (4, 1)), stiffness=k, contacts=[(0, 1, [0, 1, 0])]
            )
            delta = np.diff(spines, axis=1)
            length = np.linalg.norm(delta, axis=2)
            u = (length.cumsum(1) - 0.5 * length) / length.sum(1)[:, None]
            baseline = state.geometry()[0]
            samples = []
            for j in range(len(t)):
                force = np.array([1, 0, 0, 0]) * (1 / dt if j == 0 and not gust else 0)
                vein.step_causal_vein_dynamics(state, dt, [1, 0, 0, 0] if gust else 0, force)
                if j % 12 == 11:
                    samples.append(state.geometry()[0])
            y = np.array(samples)
            a = exact[11::12, None] * u[0]
            z = delta[0, :, 2] + 1j * delta[0, :, 0]
            tip = (z * np.exp(1j * a)).sum(1)
            pred = y[:, 0, -1] - spines[0, 0]
            motion = np.linalg.norm(y - baseline, axis=-1).max(axis=(0, 2))
            response.append(
                dict(
                    kind="gust" if gust else "impulse",
                    stiffness=k,
                    peak_sp=motion[0],
                    R_cross=motion[1] / motion[0],
                    tip_rmse_sp=np.sqrt(np.mean(abs(pred[:, 2] + 1j * pred[:, 0] - tip) ** 2)),
                    strain_max_pct=100
                    * abs(np.linalg.norm(np.diff(y, axis=2), axis=-1) / length - 1).max(),
                )
            )
    return response


def specimen(path):
    from run_siggraph_noncircular_eval import rank1, bc, boundary, edge, render_gaussian_cloud_gpu

    rng = np.random.default_rng(372)

    def profile(i, t):
        w = 14 * np.sin(np.pi * t)
        if i == 2:
            w *= 1 - 0.25 * abs((t * 16) % 2 - 1)
        if i == 3:
            w *= 1 - 0.55 * np.sin(3 * np.pi * t) ** 2
        return w

    def sheet(i, t, y):
        return np.column_stack([12 + 88 * t, y + roots[i], 6 * np.sin(np.pi * t) + 0.009 * y * y])

    roots = np.array([-17, 17, -62, 62])
    strokes = [np.array([[0, -84, 0], [0, 62, 0]])] + [
        np.array([[0, y, 0], [12, y, 0]]) for y in roots
    ]
    # Dense independent sampling of continuous GT curves and tube footprints.
    tt = np.linspace(0, 1, 2049)
    truth = [
        sheet(i, np.r_[tt, tt[-2:0:-1]], np.r_[profile(i, tt), -profile(i, tt[-2:0:-1])])
        for i in range(4)
    ]
    view = rank1.camera(np.array([[0, -84, 0], [100, 84, 0]], float), np.eye(3), 600, 1.24)
    mask = np.zeros((2400, 2400), "uint8")

    def project(x):
        return np.rint((rank1.screen(x, view) + 0.5) * 4 - 0.5).astype("int32")

    for rim in truth:
        cv2.fillPoly(mask, [project(rim)], 1)
    stem = []
    for j, (a, b) in enumerate(strokes):
        radius = 2 if j == 0 else 1
        cv2.line(
            mask, *project(np.array([a, b])), 1, round(radius * 8 * view.fx / (view.w2c[2, 3]))
        )
        stem.append(np.linspace(a, b, int(np.linalg.norm(a - b)) + 1))
    trunk_count = len(stem[0])
    stem = np.vstack(stem)
    gt = mask.reshape(600, 4, 600, 4).mean((1, 3))
    blocks = [stem]
    charts = []
    roots_error = []
    unsnapped = []
    ribs = []
    rib_error = []
    vein_error = []
    curves = np.zeros((600, 600), "uint8")
    target = curves.copy()
    for i in range(4):
        # Observe the interiors only. Recover the two edges by half-spacing
        # extrapolation from occupied scan columns. No GT vertices as input.
        samples = []
        for j in range(1, 88):
            w = profile(i, j / 88)
            y = np.arange(-int(w), int(w) + 1, dtype=float)
            samples.append(sheet(i, np.full(len(y), j / 88), y + rng.uniform(-0.08, 0.08, len(y))))
        x = np.vstack(samples)
        cols = [x[x[:, 0] == s] for s in np.unique(x[:, 0])]
        lo, hi = [np.array([p[fn(p[:, 1])] for p in cols]) for fn in (np.argmin, np.argmax)]
        mid = (hi + lo) / 2
        mid[:, 2] = [c[abs(c[:, 1] - m[1]).argmin(), 2] for c, m in zip(cols, mid)]
        rib = np.vstack([2 * mid[0] - mid[1], mid, 2 * mid[-1] - mid[-2]])
        ribs.append(rib)
        unsnapped.append(np.linalg.norm(rib[0] - sheet(i, np.array([0]), np.array([0]))[0]))
        roots_error.append(
            np.linalg.norm(
                stem[cKDTree(stem).query(rib[0])[1]] - sheet(i, np.array([0]), np.array([0]))[0]
            )
        )
        rib_error.extend(np.linalg.norm(rib - sheet(i, np.arange(89) / 88, np.zeros(89)), axis=1))
        lo[:, 1] -= 0.5
        hi[:, 1] += 0.5
        rim = np.vstack([rib[0], hi, rib[-1], lo[::-1]])
        for j in (22, 44, 66):
            for sign, side in [(-1, lo), (1, hi)]:
                # Laterals are straight chords joining equal-station rib and margin.
                exact = sheet(i, np.array([j / 88]), np.array([sign * profile(i, j / 88)]))[0]
                vein_error.extend(
                    np.linalg.norm(
                        np.linspace(rib[j], side[j - 1], 16)
                        - np.linspace(sheet(i, np.array([j / 88]), np.zeros(1))[0], exact, 16),
                        axis=1,
                    )
                )
        for canvas, p in [(curves, rim), (target, truth[i])]:
            cv2.polylines(canvas, [np.rint(rank1.screen(p, view)).astype("int32")], True, 1)
        # Reserve one acquisition spacing for unresolved subpixel teeth.
        # The dense mathematical margin is used only after serialization.
        from shapely.geometry import Polygon

        xy = np.asarray(Polygon(rim[:, :2]).buffer(-1.0).exterior.coords)[:-1]
        rim = np.c_[xy, np.interp(xy[:, 0], hi[:, 0], hi[:, 2])]
        n = sum(map(len, blocks))
        blocks.append(x)
        charts.append(
            bc.BladeChart(
                np.arange(n, n + len(x)),
                x,
                x[:, :2],
                np.tile(np.eye(3)[:2], (len(x), 1, 1)),
                rim,
                rim[:, :2],
                0.24,
            )
        )
    xyz = np.vstack(blocks).astype("f")
    n = len(xyz)
    c = GaussianCloud(
        xyz,
        np.empty((n, 3), "f"),
        np.empty((n, 4), "f"),
        np.empty((n, 6), "f"),
        np.empty((n, 3), "f"),
        np.full(n, 0.96, "f"),
        np.empty((n, 3), "f"),
        np.zeros((n, 16, 3), "f"),
    )
    f = np.tile(np.diag([0.86, 0.72, 0.21]), (n, 1, 1))
    f[: len(stem)] = np.eye(3) * 0.7
    f[:trunk_count] = np.eye(3) * 1.15
    bc._store(c, np.arange(n), f)
    repaired, atlas, _ = bc.repair_blades(c, charts, split=True)
    loaded, audit, _, _ = bc.reload_certificate(path, repaired, atlas)
    from dataclasses import replace

    exact = [replace(ch, rim=p, material=p[:, :2]) for ch, p in zip(atlas, truth)]
    oracle = bc.audit_boundaries(loaded, exact)
    _, alpha = render_gaussian_cloud_gpu(loaded, view)
    traces = dynamics(np.array(ribs))
    return dict(
        gap_sp=cKDTree(truth[0]).query(truth[1])[0].min(),
        leaves=len(charts),
        rows=len(loaded.means),
        **boundary(curves > 0, target > 0),
        oracle=oracle,
        base_max_sp=max(unsnapped),
        attachment_max_sp=max(roots_error),
        rib_mean_sp=np.mean(rib_error),
        lateral_mean_sp=np.mean(vein_error),
        bleed=alpha[gt < 0.05].sum(dtype=float),
        coverage_pct=100 * alpha[gt > 0.95].mean(dtype=float),
        audit=audit,
        dynamics=traces
    )
