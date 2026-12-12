"""Infer physical roles from bilateral object-space support and visible training rays."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from .schema_and_io import ObjectSpaceCurve, RIM, CREASE, GENERATOR, TEXTURE


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def project(points, v):
    q = points @ v.w2c[:3, :3].T + v.w2c[:3, 3]
    uv = q[..., :2] / np.maximum(q[..., 2:], 1e-6) * [v.fx, v.fy] + [v.cx, v.cy]
    return uv, q[..., 2]


def pixels(uv, v):
    ij = np.rint(np.clip(uv, 0, [v.width - 1, v.height - 1])).astype(int)
    return ij[..., 1], ij[..., 0]


def validate_training(views):
    from .schema_and_io import require_camera_split

    require_camera_split(views, "train", allow_empty=True)


def evaluate(c, net, count):
    ctrl = net["control_points"][slice(*c["ctrl_slice"])]
    u = np.linspace(0, 1, count)
    if c["primitive_type"] == "ARC_3D" and "arc_geometry" in c:
        g = c["arc_geometry"]
        a = unit(ctrl[0] - g["center"])
        b = unit(np.cross(g["normal"], a))
        mid = ctrl[len(ctrl) // 2] - g["center"]
        if mid @ b < 0:
            b = -b
        angle = np.deg2rad(g["sweep_deg"]) * u
        return g["center"] + g["radius"] * (np.cos(angle)[:, None] * a + np.sin(angle)[:, None] * b)
    degree = c.get("degree", min(3, len(ctrl) - 1))
    if "knot_slice" in c:
        knots = net["knots"][slice(*c["knot_slice"])]
    else:
        knots = np.r_[np.zeros(degree), np.linspace(0, 1, len(ctrl) - degree + 1), np.ones(degree)]
    return BSpline(knots, ctrl, degree)(knots[degree] + u * (knots[-degree - 1] - knots[degree]))


def swept_profile(g):
    ctrl = np.asarray(g["spine_control_points"])
    deg = min(g.get("degree", 3), len(ctrl) - 1)
    knots = np.r_[np.zeros(deg), np.linspace(0, 1, len(ctrl) - deg + 1), np.ones(deg)]
    u = np.linspace(0, 1, 128)
    return BSpline(knots, ctrl, deg)(u), BSpline(knots, g["control_radii"], deg)(u)


def generator_anchors(net):
    envelopes = []
    for g in net.get("contour_generators", []):
        if "spine_control_points" in g:
            spine, r = swept_profile(g)
            envelopes.append((g, cKDTree(spine), r, unit(np.gradient(spine, axis=0))))
        elif "profile_h" in g:
            envelopes.append((g, None, np.array(g["profile_r"]), unit(np.asarray(g["axis_dir"]))))
    return envelopes


def match_envelope(p, t, width, envelopes):
    for g, spine, r, axis in envelopes:
        if spine is None:
            h = (p - g["axis_origin"]) @ axis
            radial = p - g["axis_origin"] - h[:, None] * axis
            radius = np.interp(h, g["profile_h"], r)
            error = abs(np.linalg.norm(radial, axis=1) - radius)
            axial = (h >= min(g["profile_h"])) & (h <= max(g["profile_h"]))
            aligned = abs(t @ axis) > 0.55
        else:
            d, j = spine.query(p)
            radius = r[j]
            error = abs(d - radius)
            axial = (j > 0) & (j < len(r) - 1)
            aligned = abs((t * axis[j]).sum(1)) > 0.55
        if np.mean(axial & aligned & (error < np.maximum(2 * width, 0.15 * radius))) > 0.65:
            return g["generator_id"]
    return None


def memberships(net, key, idkey):
    result = {}
    for group in net.get(key, []):
        for cid in group.get("member_curve_ids", []):
            result.setdefault(cid, []).append(group[idkey])
    return result


def disentangle_object_space_edges(cloud, v05_network, train_views, config):
    validate_training(train_views)
    net = v05_network
    ids = np.flatnonzero(cloud.opacities >= config.active_opacity_min)
    if len(ids) == 0 and net["curves"]:
        raise ValueError("Curve classification requires active Gaussian support")
    tree = cKDTree(cloud.means[ids])
    planes = memberships(net, "planar_patches", "plane_id")
    plane_normals = {
        p["plane_id"]: unit(np.asarray(p["normal"])) for p in net.get("planar_patches", [])
    }
    families = memberships(net, "coaxial_families", "family_id")
    generators = memberships(net, "contour_generators", "generator_id")
    envelopes = generator_anchors(net)
    output = []
    for start in range(0, len(net["curves"]), 64):
        rows = net["curves"][start : start + 64]
        p = np.stack([evaluate(c, net, config.curve_samples) for c in rows])
        t = unit(np.gradient(p, axis=1))
        d, j = tree.query(p, k=min(32, len(ids)))
        j = ids[j.reshape(*p.shape[:2], -1)]
        d = d.reshape(j.shape)
        ray = np.zeros_like(p)
        steps, drops, support = [], [], []
        for v in train_views:
            uv, z = project(p, v)
            y, x = pixels(uv, v)
            visible = (
                (z > 0)
                & (
                    np.abs(v.front_depth[y, x] - z)
                    < np.maximum(4 * z / v.fx, np.minimum(0.012 * z, 1.25 * d[:, :, -1]))
                )
                & (v.alpha[y, x] > 0.15)
                & np.all((uv >= 3) & (uv < [v.width - 3, v.height - 3]), axis=-1)
            )
            ray += visible[..., None] * unit(v.cam_center - p)
            du = unit(np.gradient(uv, axis=1))
            off = 2.5 * np.stack([-du[..., 1], du[..., 0]], axis=-1)
            left, right = pixels(uv - off, v), pixels(uv + off, v)
            dl, dr = v.front_depth[left], v.front_depth[right]
            steps.append(
                np.where(visible & (dl > 0) & (dr > 0), np.abs(dl - dr) / np.maximum(z, 1e-6), np.nan)
            )
            drops.append(np.where(visible, np.abs(v.alpha[left] - v.alpha[right]), np.nan))
            support.append(visible.mean(1) > 0.2)
        normals = cloud.surfel_normals[j]
        has_ray = np.linalg.norm(ray, axis=-1) > 1e-6
        orient = np.where(has_ray[..., None], ray, normals[:, :, 0, :])
        normals = normals * np.where((normals * orient[:, :, None]).sum(-1) < 0, -1.0, 1.0)[..., None]
        weights = cloud.opacities[j] * np.exp(-1.5 * (d / np.maximum(d[:, :, -1:], 1e-9)) ** 2)
        avg = unit((normals * weights[..., None]).sum(2))
        b = unit(np.cross(t, avg))
        side = ((cloud.means[j] - p[:, :, None]) * b[:, :, None]).sum(-1)
        wl, wr = weights * (side < -1e-10), weights * (side > 1e-10)

        def mean(a, w):
            return (a * w[..., None]).sum(2) / np.maximum(w.sum(2)[..., None], 1e-10)

        nl, nr = unit(mean(normals, wl)), unit(mean(normals, wr))
        balance = np.minimum(wl.sum(2), wr.sum(2)) / np.maximum(np.maximum(wl.sum(2), wr.sum(2)), 1e-10)
        angle = np.rad2deg(np.arccos(np.clip((nl * nr).sum(-1), -1, 1)))
        contrast = np.linalg.norm(mean(cloud.rgb_dc[j], wl) - mean(cloud.rgb_dc[j], wr), axis=-1)
        for i, c in enumerate(rows):
            cid = c["curve_id"]

            def evidence(values):
                # Aggregate along the curve first so a single unrelated depth edge cannot dominate.
                vstats = [
                    np.median(v[i, np.isfinite(v[i])]) for v in values if np.isfinite(v[i]).sum() >= 3
                ]
                return float(np.quantile(vstats, 0.60)) if vstats else 0.0

            step, drop = evidence(steps), evidence(drops)
            bilateral = balance[i] > 0.12
            dihedral = float(np.median(angle[i, bilateral])) if bilateral.any() else 0.0
            bal = float(np.median(balance[i]))
            plane = planes.get(cid, [])
            intersection = any(
                abs(plane_normals[a] @ plane_normals[h]) < 0.85 for a in plane for h in plane
            )
            grazing = np.median(abs((unit(ray[i]) * avg[i]).sum(-1))) < 0.5 and has_ray[i].any()
            silhouette = c.get("ribbon_3d", {}).get("edge_class") == "SILHOUETTE_CONTOUR"
            generator = next(iter(generators.get(cid, [])), None)
            if generator is None and silhouette and dihedral < config.crease_dihedral_min_deg:
                generator = match_envelope(p[i], t[i], c.get("pixel_scale", 0), envelopes)
            if generator is not None or (
                silhouette
                and grazing
                and dihedral < 25
                and bal > 0.35
                and np.median(abs((t[i] * avg[i]).sum(-1))) < 0.4
            ):
                role = GENERATOR
            elif intersection or (
                dihedral >= config.crease_dihedral_min_deg and bal >= config.side_balance_min
            ):
                role = CREASE
            elif (
                step >= config.depth_step_min
                or drop >= config.alpha_drop_min
                or bal < config.side_balance_min
            ):
                role = RIM
            else:
                role = TEXTURE
            output.append(
                ObjectSpaceCurve(
                    cid,
                    c["primitive_type"],
                    p[i].astype("f"),
                    t[i].astype("f"),
                    c.get("pixel_scale", 1.0) * c.get("width_px", 1.0),
                    c.get("opacity", 1.0),
                    c.get("confidence", 1.0),
                    c.get("role", ""),
                    role,
                    dihedral,
                    step,
                    bal,
                    float(np.median(contrast[i])),
                    role in (RIM, CREASE),
                    [v.view_name for v, s in zip(train_views, support) if s[i]],
                    next(iter(plane), None),
                    next(iter(families.get(cid, [])), None),
                    generator,
                    drop,
                )
            )
    return output
