"""Triangulated entity charts with a padded, opacity-weighted diffuse atlas."""

from dataclasses import dataclass
import cv2
import igl
import mapbox_earcut
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
from shapely import Polygon, make_valid, contains_xy
from .unified_clamping import camber, shell_basis, spline_point
from .edge_roles import unit
from .schema_and_io import PLANE, SHELL, STEM, PATCH, RESIDUAL, resolve_read_path, resolve_write_path


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    kinds: np.ndarray
    face_uv: np.ndarray = None


def planar_chart(entity):
    loops = [(p - entity.local_origin) @ entity.local_axes[:2].T for p in entity.boundary_loops_3d]
    if not loops:
        raise ValueError("Planar entity requires a trim polygon")
    poly = make_valid(Polygon(loops[0], loops[1:]))
    vertices, faces = [], []

    def polygons(shape):
        if shape.geom_type == "Polygon":
            yield shape
        elif hasattr(shape, "geoms"):
            for child in shape.geoms:
                yield from polygons(child)

    for piece in polygons(poly):
        if piece.geom_type != "Polygon" or piece.area <= 0:
            continue
        rings = [np.asarray(r.coords)[:-1] for r in [piece.exterior, *piece.interiors]]
        uv = np.vstack(rings)
        tri = mapbox_earcut.triangulate_float64(
            uv, np.cumsum(list(map(len, rings)), dtype="uint32")
        ).reshape(-1, 3)
        inside = contains_xy(piece, *uv[tri].mean(1).T)
        faces.extend(tri[inside] + len(vertices))
        vertices.extend(uv)
    return np.array(vertices), np.array(faces, int)


def strips(rows, columns):
    a = np.arange((rows - 1) * columns).reshape(-1, columns)[:, :-1].ravel()
    return np.concatenate((np.c_[a, a + 1, a + columns], np.c_[a + 1, a + columns + 1, a + columns]))


def geometry(e):
    if e.archetype == SHELL:
        axis, ex, ey = shell_basis(e)
        h, r = np.asarray(e.profile_h), np.asarray(e.profile_r)
        if len(h) == 1:
            h, r = np.repeat(h, 2), np.r_[0.0, r]
        if len(h) > 3:
            # Douglas-Peucker retains profile corners and exact surviving lathe rings.
            scale = max(np.ptp(h), np.ptp(r))
            profile = cv2.approxPolyDP(np.c_[h, r].astype("f"), scale * 0.001, False).reshape(-1, 2)
            h, r = profile.T
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(h), np.diff(r)))]
        arc /= max(arc[-1], 1e-15)

        def lift(uv):
            angle = uv[:, 0] * 2 * np.pi
            radial = np.cos(angle)[:, None] * ex + np.sin(angle)[:, None] * ey
            return (
                e.axis_origin
                + np.interp(uv[:, 1], arc, h)[:, None] * axis
                + np.interp(uv[:, 1], arc, r)[:, None] * radial
            )

        u, v = np.meshgrid(np.linspace(0, 1, 33), arc)
        uv = np.c_[u.ravel(), v.ravel()]
        return uv, strips(len(h), 33), lift
    if e.archetype == PLANE:
        xy, tri = planar_chart(e)
    else:
        ctrl = e.periodic_ctrl_2d
        loop = spline_point(ctrl, np.arange(24) * len(ctrl) / 24)
        n = len(loop)
        rings = 3 if len(e.gaussian_indices) >= 800 else 2 if len(e.gaussian_indices) >= 300 else 1
        xy = np.vstack((np.zeros((1, 2)), *(loop * i / rings for i in range(1, rings + 1))))
        a = np.arange(n)
        b = np.roll(a, -1)
        faces = [np.c_[a * 0, a + 1, b + 1]]
        for i in range(rings - 1):
            lo, hi = 1 + i * n, 1 + (i + 1) * n
            faces.extend([np.c_[lo + a, hi + a, hi + b], np.c_[lo + a, hi + b, lo + b]])
        tri = np.vstack(faces)
    low = xy.min(0)
    extent = np.maximum(xy.max(0) - low, 1e-12)

    def lift(uv):
        q = low + uv * extent
        return e.local_origin + np.c_[q, camber(e, q)[0]] @ e.local_axes

    return (xy - low) / extent, tri, lift


def tiles(entities, size):
    """Bisect a grid on its longer axis, allocating area by anchored population."""

    def partition(es, x, y, w, h):
        if len(es) == 1:
            yield es[0], x, y, w, h
            return
        weights = np.cumsum([np.sqrt(len(e.gaussian_indices)) for e in es])
        k = 1 + np.argmin(abs(weights[:-1] - weights[-1] / 2))
        frac = weights[k - 1] / weights[-1]
        if w >= h:
            d = int(np.clip(round(w * frac), 5, w - 5))
            yield from partition(es[:k], x, y, d, h)
            yield from partition(es[k:], x + d, y, w - d, h)
        else:
            d = int(np.clip(round(h * frac), 5, h - 5))
            yield from partition(es[:k], x, y, w, d)
            yield from partition(es[k:], x, y + d, w, h - d)

    yield from partition(sorted(entities, key=lambda e: -len(e.gaussian_indices)), 0, 0, size, size)


def bake_colors(cloud, ids, tree, points, normals):
    """Distance, opacity, surfel alignment and signed through-sheet clearance."""
    d, j = tree.query(points, k=list(range(1, min(12, len(ids)) + 1)))
    anchors = ids[j]
    offset = cloud.means[anchors] - points[:, None]
    side = np.einsum("nki,ni->nk", offset, normals)
    # Covariance axes have no intrinsic sign. Separate opposing layers by
    # their depth along the chart normal, using the outermost local sample.
    alignment = abs(np.einsum("nki,ni->nk", cloud.surfel_normals[anchors], normals))
    radius = np.maximum(d[:, -1:], 1e-9)
    outer = np.max(np.where(d <= d[:, :1] + 0.65 * radius, side, -np.inf), axis=1)
    weight = cloud.opacities[anchors] * (0.04 + alignment**4) / np.maximum(d * d, 1e-16)
    weight *= np.exp(-np.clip((outer[:, None] - side) / (0.12 * radius), 0, 40))
    return np.rint(
        255
        * np.clip(
            np.einsum("nk,nki->ni", weight, cloud.rgb_dc[anchors])
            / np.maximum(weight.sum(1)[:, None], 1e-100),
            0,
            1,
        )
    )


def bake_visible_dc(cloud, ids, tree, points, normals, observations, two_sided=False):
    base = bake_colors(cloud, ids, tree, points, normals)
    if not observations:
        return base
    # Project the *source Gaussians' DC radiance* from training cameras.
    # Select a visible hemisphere, then blend only depth-consistent samples
    # on that side. The local normal-aware bake fills unobserved texels.
    weight = np.zeros((2, len(points)))
    rgb = np.zeros((2, len(points), 3))
    rows = np.arange(len(points))
    for view, colors, alpha, depth in observations:
        cam = points @ view.w2c[:3, :3].T + view.w2c[:3, 3]
        z = cam[:, 2]
        uv = cam[:, :2] / np.maximum(z[:, None], 1e-8) * [view.fx, view.fy] + [view.cx, view.cy]
        valid = (z > 0.01) & (uv >= 0).all(1) & (uv < [view.width - 1, view.height - 1]).all(1)
        x, y = np.rint(uv.clip(0, [view.width - 1, view.height - 1])).astype(int).T
        facing = (unit(view.cam_center - points) * normals).sum(1)
        side = (facing < 0).astype(int)
        strength = np.exp(
            -0.5 * ((depth[y, x] - z) / np.maximum((0.023 if two_sided else 0.012) * z, 0.0001)) ** 2
        )
        score = valid * (alpha[y, x] > 0.88) * strength * abs(facing) ** 4
        if not two_sided:
            score[side == 1] = 0
        weight[side, rows] += score
        rgb[side, rows] += (score * 255)[:, None] * colors[y, x]
    if two_sided:
        opposite = bake_colors(cloud, ids, tree, points, -normals)
        local = np.stack((base, opposite))
        return (rgb + 0.018 * local) / (weight[:, :, None] + 0.018)
    side = weight.argmax(0)
    mass = weight[side, rows, None]
    return (rgb[side, rows] + 0.018 * base) / (mass + 0.018)


def residual_proxy(cloud, ids, budget):
    """Trilinear mass splats, local isosurface, then bounded vertex clustering."""
    xyz = cloud.means[ids].astype(float)
    pitch = max(np.ptp(xyz, axis=0).max() / 57, np.median(cloud.scales[ids].min(1)), 1e-9)
    origin = (xyz.max(0) + xyz.min(0)) / 2 - 31.5 * pitch
    grid = (xyz - origin) / pitch
    ij = np.floor(grid).astype(int)
    frac = grid - ij
    density = np.zeros((64, 64, 64), dtype="f")
    for corner in np.ndindex(2, 2, 2):
        weights = np.where(corner, frac, 1 - frac).prod(1) * cloud.opacities[ids]
        np.add.at(density, tuple((ij + corner).T), weights)
    # Subvoxel rows share the reconstruction kernel below. Wider surfels
    # also deposit their oriented covariance footprint, preserving sheets
    # supported by a few large Gaussians (e.g. a membrane or a flat panel).
    wide = np.flatnonzero(cloud.scales[ids].max(1) > 0.55 * pitch)
    if len(wide):
        from scipy.spatial.transform import Rotation

        scales = np.minimum(cloud.scales[ids[wide]] / pitch, 5.0)
        rot = Rotation.from_quat(cloud.quats_wxyz[ids[wide]][:, [1, 2, 3, 0]]).as_matrix()
        precision = (rot / (scales[:, None, :] ** 2 + 0.25)) @ rot.transpose(0, 2, 1)
        reach = np.ceil(2.2 * scales.max(1)).astype(int)
        for radius in np.unique(reach):
            offsets = np.indices((2 * radius + 1,) * 3).reshape(3, -1).T - radius
            group = np.flatnonzero(reach == radius)
            for batch in np.array_split(
                group, max(1, int(np.ceil(len(group) * len(offsets) / 200000)))
            ):
                source = wide[batch]
                vox = np.rint(grid[source]).astype(int)[:, None] + offsets
                dx = vox - grid[source, None]
                squared = np.einsum("nki,nij,nkj->nk", dx, precision[batch], dx)
                keep = (squared < 5.0) & (vox > 0).all(2) & (vox < 63).all(2)
                mass = np.exp(-0.5 * squared) * cloud.opacities[ids[source], None]
                np.add.at(density, tuple(vox[keep].T), mass[keep])
    density = gaussian_filter(density, 0.60)
    if density.max() <= 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    level = max(0.045 * np.quantile(density[tuple(ij.T)], 0.75), density.max() * 1e-6)
    density[[0, -1], :, :] = density[:, [0, -1], :] = density[:, :, [0, -1]] = 0
    v, f, _, _ = marching_cubes(density, level, gradient_direction="ascent", allow_degenerate=False)
    v = v.astype(float)
    # One gentle Laplacian step along mesh adjacency.
    acc = np.zeros_like(v)
    for a, b in zip(f.T, np.roll(f, -1, axis=1).T):
        np.add.at(acc, a, v[b])
    v += 0.22 * (acc / np.maximum(1, np.bincount(f.ravel(), minlength=len(v)))[:, None] - v)
    if len(f) > budget and igl.is_edge_manifold(f):
        success, reduced, triangles, _, _ = igl.qslim(v, f, budget)
        if success:
            v, f = reduced, triangles
    step = 0.7
    while len(f) > budget:
        _, group = np.unique(np.floor(v / step).astype(int), axis=0, return_inverse=True)
        count = np.bincount(group)
        merged = np.stack([np.bincount(group, weights=c) / count for c in v.T], axis=1)
        remap = group[f]
        keep = np.all(remap != np.roll(remap, 1, axis=1), axis=1)
        faces = remap[keep]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        if len(first) <= budget:
            f = faces[first]
            used, inverse = np.unique(f, return_inverse=True)
            v, f = merged[used], inverse.reshape(-1, 3)
            break
        step *= 1.16
    vertices = origin + pitch * v
    # Pull the level set towards observed surfels to reduce the outward bias
    # of the blurred density field, especially on thin laminated surfaces.
    d, near = cKDTree(xyz).query(vertices, k=list(range(1, min(8, len(ids)) + 1)))
    w = 1 / np.maximum(d, pitch * 0.03) ** 2
    fitted = np.einsum("nk,nki->ni", w, xyz[near]) / w.sum(1)[:, None]
    return 0.22 * vertices + 0.78 * fitted, f


def export_compact_brep(
    graph,
    cloud,
    obj_path,
    raw_ply,
    clamped_ply,
    atlas_size=1024,
    observations=(),
    byte_budget=4_500_000,
    *,
    all_chart_sides=False,
):
    obj = resolve_write_path(obj_path)
    obj.parent.mkdir(parents=True, exist_ok=True)
    mtl = resolve_write_path(obj.with_suffix(".mtl"))
    texture = resolve_write_path(obj.parent / "atlas.png")
    verts, coords, faces, kinds, anchored = [], [], [], [], []
    entities = [
        e for e in graph.entities if e.archetype not in (RESIDUAL, STEM) and len(e.gaussian_indices)
    ]
    residuals = [e for e in graph.entities if e.archetype == RESIDUAL and len(e.gaussian_indices)]
    budget = min(8000, atlas_size**2 // 4)
    tile = max(2, atlas_size // 96)
    columns = atlas_size // tile
    reserved = tile * int(np.ceil(budget / columns)) if residuals else 0
    height = atlas_size + reserved + (atlas_size if observations else 0)
    from .stem.manifold_tubes import build_manifold_stem_surface

    bark = []
    stem_audits = []
    for e in graph.entities:
        if e.archetype != STEM:
            continue
        stem = e.stem_graph
        meta = stem.mesh_metadata
        if meta.get("geometry_digest") == stem.geometry_digest():
            xyz, tri = meta["vertices"], meta["triangles"]
            metrics = dict(topology=meta["topology"], audit=meta["audit"])
        else:
            xyz, tri, _, metrics, _ = build_manifold_stem_surface(stem.model())
            if metrics["audit"]["affected_face_fraction"] >= 0.01:
                from .stem.implicit_tubes import union_surface

                xyz, tri, _, metrics, _ = union_surface(stem.model())
        if metrics["audit"]["affected_face_fraction"] >= 0.01:
            raise ValueError("Stem tube exceeds crossing budget")
        xyz = stem.source_points(xyz)
        corners = xyz[tri]
        normal = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        ids = e.gaussian_indices
        colors = bake_colors(cloud, ids, cKDTree(cloud.means[ids]), corners.mean(1), normal)
        bark.append((xyz, tri, colors, ids, height))
        stem_audits.append(metrics)
        height += int(np.ceil(len(tri) / atlas_size))
    atlas = np.zeros((height, atlas_size, 3), np.uint8)
    face_uv = []
    offset = 0
    for e, x, y, w, h in tiles(entities, atlas_size) if entities else ():
        uv, tri, lift = geometry(e)
        xyz = lift(uv)
        cross = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
        valid = np.linalg.norm(cross, axis=1) > 1e-16
        tri, cross = tri[valid], cross[valid]
        if e.archetype != SHELL:
            flip = (cross @ e.local_axes[2]) < 0
            tri[flip] = tri[flip, ::-1]
        ids = e.gaussian_indices
        if e.archetype != SHELL and len(ids) >= 4:
            support = (cloud.means[ids] - e.local_origin) @ e.local_axes[:2].T
            support_tree = cKDTree(support)
            centers = (xyz[tri].mean(1) - e.local_origin) @ e.local_axes[:2].T
            gap, nearest = support_tree.query(centers)
            local = support_tree.query(support[nearest], k=4)[0][:, -1] / np.sqrt(3)
            supported = gap <= 3.5 * np.maximum(local, graph.stats.get("spacing", 1e-9))
            if e.archetype == PATCH:
                # Large flat splats can cover an entire triangle even when
                # their centers are sparse. Test their projected 3-sigma
                # ellipses, retaining the stricter center test on planar trims.
                from scipy.spatial.transform import Rotation

                for face in np.flatnonzero(~supported):
                    delta = centers[face] - support
                    near = np.flatnonzero((delta * delta).sum(1) <= (3 * cloud.scales[ids].max(1)) ** 2)
                    if not len(near):
                        continue
                    index = ids[near]
                    rot = Rotation.from_quat(cloud.quats_wxyz[index][:, [1, 2, 3, 0]]).as_matrix()
                    factor = (e.local_axes[:2] @ rot) * cloud.scales[index, None, :]
                    cov = factor @ factor.transpose(0, 2, 1) + np.eye(2) * 1e-16
                    solved = np.linalg.solve(cov, delta[near, :, None])[:, :, 0]
                    supported[face] = np.any((solved * delta[near]).sum(1) <= 9)
            tri = tri[supported]
        if not len(tri):
            continue
        used, triangles = np.unique(tri, return_inverse=True)
        uv, xyz, tri = uv[used], xyz[used], triangles.reshape(-1, 3)
        tree = cKDTree(cloud.means[ids])
        # UV origin is bottom-left in OBJ. Atlas rows and tile coordinates use top-left.
        yy, xx = np.indices((h, w))
        tile_uv = np.c_[
            ((xx.ravel() - 2) / (w - 5)).clip(0, 1), (1 - (yy.ravel() - 2) / (h - 5)).clip(0, 1)
        ]
        separate = (
            bool(observations)
            and e.archetype != SHELL
            and (all_chart_sides or len(ids) >= max(300, 0.0025 * len(cloud.means)))
        )
        back = np.empty((h, w, 3), dtype=np.uint8) if separate else None
        for block in np.array_split(np.arange(w * h), max(1, int(np.ceil(w * h / 16384)))):
            q = tile_uv[block]
            point = lift(q)
            step = np.eye(2) * 1e-5
            du, dv = [lift(q + h) - lift(q - h) for h in step]
            normal = unit(np.cross(du, dv))
            if e.archetype == SHELL:
                axis = unit(e.axis_dir)
                radial = point - e.axis_origin
                radial -= (radial @ axis)[:, None] * axis
                normal *= np.where((normal * radial).sum(1) < 0, -1, 1)[:, None]
            else:
                normal *= np.where(normal @ e.local_axes[2] < 0, -1, 1)[:, None]
            colors = bake_visible_dc(cloud, ids, tree, point, normal, observations, separate)
            if separate:
                colors, other = colors
                back[yy.ravel()[block], xx.ravel()[block]] = other
            atlas[y + yy.ravel()[block], x + xx.ravel()[block]] = colors
        coords.append(
            np.c_[
                (x + 2.5 + uv[:, 0] * (w - 5)) / atlas_size,
                1 - (y + 2.5 + (1 - uv[:, 1]) * (h - 5)) / height,
            ]
        )
        verts.append(xyz)
        faces.append(tri + offset)
        kinds.extend([e.archetype] * len(tri))
        anchored.append(ids)
        offset += len(xyz)
        if separate and (all_chart_sides or np.mean(abs(atlas[y : y + h, x : x + w].astype(float) - back)) > 7):
            # OBJ viewers resolve the two slightly separated sides by depth,
            # including viewers that render both triangle windings.
            atlas[atlas_size + reserved + y : atlas_size + reserved + y + h, x : x + w] = back
            coords.append(coords[-1] - [0, (atlas_size + reserved) / height])
            verts.append(xyz - e.local_axes[2] * max(1e-6, graph.stats.get("spacing", 1e-4) * 0.12))
            faces.append(tri[:, ::-1] + offset)
            kinds.extend([e.archetype] * len(tri))
            offset += len(xyz)
    face_uv.extend(faces)
    uv_offset = offset
    cursor = 0
    planar = np.isin(kinds, (PLANE, SHELL))
    planes = np.vstack(faces)[planar] if planar.any() else None
    structured_vertices = np.vstack(verts) if planes is not None else None
    populations = np.array([len(e.gaussian_indices) ** 0.85 for e in residuals])
    # A trimmed chart may own splats outside its actual triangles. Route the
    # unsupported part of its Gaussian field to the nearest local volume.
    # Each row retains its original graph ownership for coverage accounting.
    additional = [np.empty(0, dtype=int) for e in residuals]
    if residuals and faces:
        charts = np.vstack(faces)
        positions = np.vstack(verts)
        rows = np.concatenate(anchored)
        squared = igl.point_mesh_squared_distance(cloud.means[rows].astype(float), positions, charts)[0]
        spacing = graph.stats.get("spacing", 1e-9)
        rows = rows[squared > (3.5 * spacing) ** 2]
        original = np.concatenate([e.gaussian_indices for e in residuals])
        cluster = np.repeat(np.arange(len(residuals)), [len(e.gaussian_indices) for e in residuals])
        near, owner = cKDTree(cloud.means[original]).query(cloud.means[rows])
        owner = cluster[owner]
        for k, e in enumerate(residuals):
            pitch = np.ptp(cloud.means[e.gaussian_indices], axis=0).max() / 57
            additional[k] = rows[(owner == k) & (near < 6 * pitch)]
    for e, share, extra in zip(residuals, populations, additional):
        ids = e.gaussian_indices
        floor = min(8, budget // len(residuals))
        limit = int(floor + (budget - floor * len(residuals)) * share / populations.sum())
        if limit < 4:
            continue
        support_ids = np.concatenate([ids, extra])
        xyz, tri = residual_proxy(cloud, support_ids, limit)
        if not len(tri):
            continue
        if planes is not None:
            corners = xyz[tri]
            samples = np.concatenate((corners, corners.mean(1)[:, None]), axis=1)
            pitch = np.ptp(cloud.means[ids], axis=0).max() / 57
            squared = igl.point_mesh_squared_distance(
                samples.reshape(-1, 3), structured_vertices, planes
            )[0]
            distance2 = squared.reshape(-1, 4)
            # A volumetric envelope can sit several voxels in front of a
            # supported plane. Keep its triangles only where they extend the chart.
            overlaps = (distance2[:, -1] < (3.5 * pitch) ** 2) & (
                np.median(distance2[:, :3], axis=1) < (3.5 * pitch) ** 2
            )
            tri = tri[~overlaps]
            if not len(tri):
                continue
        corners = xyz[tri]
        normal = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        tree = cKDTree(cloud.means[support_ids])
        pixels = cursor + np.arange(len(tri))
        ty, tx = np.divmod(pixels, columns)
        tx, ty = tx * tile, atlas_size + ty * tile
        yy, xx = np.indices((tile, tile)).reshape(2, -1)
        bary = np.array([xx, yy]).T / (tile - 1)
        bary /= np.maximum(1, bary.sum(1, keepdims=True))
        for begin in range(0, len(tri), 128):
            block = slice(begin, begin + 128)
            a, b, c = corners[block].transpose(1, 0, 2)
            samples = (
                a[:, None] + (b - a)[:, None] * bary[:, 0, None] + (c - a)[:, None] * bary[:, 1, None]
            )
            colors = bake_visible_dc(
                cloud,
                support_ids,
                tree,
                samples.reshape(-1, 3),
                np.repeat(normal[block], tile * tile, axis=0),
                observations,
            )
            atlas[ty[block, None] + yy, tx[block, None] + xx] = colors.reshape(-1, tile * tile, 3)
        uvx = tx[:, None] + 0.5 + np.array([0, tile - 1, 0])
        uvy = ty[:, None] + 0.5 + np.array([0, 0, tile - 1])
        coords.append(np.c_[uvx.ravel() / atlas_size, 1 - uvy.ravel() / height])
        face_uv.append(uv_offset + pixels[:, None] * 3 + np.arange(3))
        cursor += len(tri)
        verts.append(xyz)
        faces.append(tri + offset)
        offset += len(xyz)
        kinds.extend([RESIDUAL] * len(tri))
        anchored.append(ids)
    for xyz, tri, colors, ids, top in bark:
        row, col = np.divmod(np.arange(len(tri)), atlas_size)
        atlas[top + row, col] = colors
        uv_start = sum(len(c) for c in coords)
        coords.append(np.column_stack(((col + 0.5) / atlas_size, 1 - (top + row + 0.5) / height)))
        face_uv.append(uv_start + np.repeat(np.arange(len(tri))[:, None], 3, axis=1))
        verts.append(xyz)
        faces.append(tri + offset)
        kinds.extend([STEM] * len(tri))
        anchored.append(ids)
        offset += len(xyz)
    v = np.vstack(verts) if verts else np.empty((0, 3))
    uv = np.vstack(coords) if coords else np.empty((0, 2))
    f = np.vstack(faces) if faces else np.empty((0, 3), int)
    mesh = Mesh(v, f, uv, np.array(kinds, dtype=str), np.vstack(face_uv) if face_uv else f.copy())
    mtl.write_text("newmtl diffuse\nKd 1 1 1\nKa 0 0 0\nmap_Kd atlas.png\n")
    with obj.open("w") as fp:
        fp.write(f"mtllib {mtl.name}\nusemtl diffuse\n")
        # Keep every published fork vertex at double precision. Surface charts
        # use the compact text representation verified by the surface exporter.
        stem_start = len(v) - sum(len(xyz) for xyz, *_ in bark)
        np.savetxt(fp, v[:stem_start], fmt="v %.7g %.7g %.7g")
        np.savetxt(fp, v[stem_start:], fmt="v %.17g %.17g %.17g")
        np.savetxt(fp, uv, fmt="vt %.7g %.7g")
        for kind, group in (
            (PLANE, "planar_trimmed"),
            (SHELL, "revolution_shell"),
            (STEM, "branching_stem"),
            (PATCH, "freeform_patch"),
            (RESIDUAL, "volumetric_residual"),
        ):
            mask = mesh.kinds == kind
            fp.write(f"g {group}\n")
            for vs, ts in zip(f[mask] + 1, mesh.face_uv[mask] + 1):
                fp.write("f " + " ".join(f"{v}/{t}" for v, t in zip(vs, ts)) + "\n")
    # Preserve UVs when fitting the indexed diffuse texture to its byte budget.
    image = Image.fromarray(atlas)
    allowance = byte_budget - obj.stat().st_size - mtl.stat().st_size
    while True:
        palette = image.quantize(colors=256, dither=Image.Dither.NONE)
        palette.save(texture, optimize=True)
        if texture.stat().st_size <= allowance:
            break
        if image.width <= 64 or allowance <= 0:
            raise ValueError("OBJ geometry and minimum texture exceed the requested byte budget")
        ratio = np.clip(np.sqrt(max(1, allowance) / texture.stat().st_size) * 0.96, 0.5, 0.92)
        image = image.resize(
            tuple(max(1, round(dim * ratio)) for dim in image.size), Image.Resampling.LANCZOS
        )
    atlas = np.asarray(palette.convert("RGB"))
    points = cloud.means[np.concatenate(anchored)].astype(float) if anchored else np.empty((0, 3))
    distances = np.empty(0)
    if len(f):
        restored = trimesh.load(resolve_read_path(obj), force="mesh", process=False)
        if (
            len(restored.faces) != len(f)
            or restored.visual.uv is None
            or restored.visual.material.image is None
        ):
            raise ValueError("OBJ texture or face round trip failed")
        # Sort queries by nearest triangle centroid for BVH locality. The exact global
        # triangle search also considers large triangles with more distant centroids.
        v, f = restored.vertices, restored.faces
        order = np.argsort(cKDTree(v[f].mean(1)).query(points)[1], kind="stable")
        distances = np.sqrt(igl.point_mesh_squared_distance(points[order], v, f)[0])
    diagonal = np.linalg.norm(np.ptp(cloud.means, axis=0)) if len(cloud.means) else 0.0
    raw, clamped = [resolve_read_path(p).stat().st_size for p in (raw_ply, clamped_ply)]
    sizes = {p.name: resolve_read_path(p).stat().st_size for p in (obj, mtl, texture)}
    total = sum(sizes.values())
    stats = dict(
        stem_audits=stem_audits,
        ply_size_mb=raw / 1e6,
        clamped_ply_mb=clamped / 1e6,
        brep_mesh_total_mb=total / 1e6,
        bytes=sizes,
        compression_ratio=raw / total,
        num_vertices=len(mesh.vertices),
        num_faces=len(f),
        num_entities_meshed=len(anchored),
        residual_faces=cursor,
        supplemental_chart_rows=sum(map(len, additional)),
        surface_rows=len(points),
        scene_diagonal=float(diagonal),
        surface_gaussian_coverage_pct=100
        * len(points)
        / max(1, graph.stats.get("active_count", len(cloud.means))),
    )
    for key, d in [
        ("mean", distances.mean() if len(points) else None),
        ("p90", np.percentile(distances, 90) if len(points) else None),
    ]:
        stats[f"point_to_mesh_{key}_dist"] = float(d) if d is not None else None
        stats[f"point_to_mesh_{key}_normalized"] = (
            float(d / diagonal) if d is not None and diagonal else None
        )
    return mesh, atlas, stats


def camera_triangles(mesh, view, near=0.01):
    cam = mesh.vertices @ view.w2c[:3, :3].T + view.w2c[:3, 3]
    tri = np.concatenate(
        (cam[mesh.faces], mesh.uv[mesh.faces if mesh.face_uv is None else mesh.face_uv]), axis=2
    )
    inside = tri[:, :, 2] >= near
    complete = inside.all(1)
    extra, kinds = [], []
    for i in np.flatnonzero(inside.any(1) & ~complete):
        polygon = []
        for a, b in zip(tri[i], np.roll(tri[i], -1, axis=0)):
            if a[2] >= near:
                polygon.append(a)
            if (a[2] >= near) != (b[2] >= near):
                polygon.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
        for j in range(1, len(polygon) - 1):
            extra.append([polygon[0], polygon[j], polygon[j + 1]])
            kinds.append(mesh.kinds[i])
    if extra:
        return np.concatenate((tri[complete], extra)), np.r_[mesh.kinds[complete], kinds]
    return tri[complete], mesh.kinds[complete]


def rasterize(mesh, atlas_rgb, view, bg_val):
    tri, kinds = camera_triangles(mesh, view)
    z = tri[:, :, 2]
    uv = tri[:, :, 3:]
    xy = tri[:, :, :2] / z[:, :, None] * [view.fx, view.fy] + [view.cx, view.cy]
    w, h = view.width, view.height
    limits = [w - 1, h - 1]
    low = np.clip(np.ceil(xy.min(1)), 0, limits).astype(int)
    high = np.clip(np.floor(xy.max(1)), 0, limits).astype(int)
    sizes = np.maximum(0, high - low + 1)
    counts = sizes.prod(1)
    ends = np.cumsum(counts)
    image = np.full((h * w, 3), int(round(bg_val * 255)), np.uint8)
    wire = image.copy()
    depth = np.full(h * w, np.inf)
    palette = {
        PLANE: [56, 140, 199],
        SHELL: [215, 130, 39],
        STEM: [12, 154, 78],
        PATCH: [36, 153, 159],
        RESIDUAL: [101, 116, 137],
    }
    color = np.asarray([palette[k] for k in kinds], dtype=np.uint8)
    for start in range(0, int(counts.sum()), 200000):
        ordinal = np.arange(start, min(start + 200000, counts.sum()))
        i = ends.searchsorted(ordinal, side="right")
        index = ordinal - ends[i] + counts[i]
        x = low[i, 0] + index % sizes[i, 0]
        y = low[i, 1] + index // sizes[i, 0]
        a, b, c = xy[i].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        valid = abs(det) > 1e-12
        det = np.where(valid, det, 1.0)
        dx, dy = x - a[:, 0], y - a[:, 1]
        b1, b2 = (dx * v[:, 1] - dy * v[:, 0]) / det, (u[:, 0] * dy - u[:, 1] * dx) / det
        bary = np.c_[1 - b1 - b2, b1, b2]
        valid &= bary.min(1) >= -1e-9
        bary, i, pixel = bary[valid], i[valid], (y * w + x)[valid]
        weights = bary / z[i]
        d = 1 / weights.sum(1)
        np.minimum.at(depth, pixel, d)
        front = d == depth[pixel]
        i, pixel, bary = i[front], pixel[front], bary[front]
        tex = ((weights[front] * d[front, None])[:, :, None] * uv[i]).sum(1)
        height, width = atlas_rgb.shape[:2]
        pos = (np.c_[tex[:, 0], 1 - tex[:, 1]] * [width, height] - 0.5).clip(0, [width - 1, height - 1])
        lo = pos.astype(int)
        hi = np.minimum(lo + 1, [width - 1, height - 1])
        tx, ty = (pos - lo).T[:, :, None]
        top = (1 - tx) * atlas_rgb[lo[:, 1], lo[:, 0]] + tx * atlas_rgb[lo[:, 1], hi[:, 0]]
        bot = (1 - tx) * atlas_rgb[hi[:, 1], lo[:, 0]] + tx * atlas_rgb[hi[:, 1], hi[:, 0]]
        image[pixel] = np.rint((1 - ty) * top + ty * bot)
        corners = xy[i]
        edges = np.roll(corners, 1, axis=1) - np.roll(corners, -1, axis=1)
        distance = (
            bary * abs(det[valid][front, None]) / np.maximum(np.linalg.norm(edges, axis=2), 1e-12)
        ).min(1)
        ink = np.clip(1 - distance, 0, 1)[:, None]
        wire[pixel] = np.rint((1 - ink) * (150 + 0.39 * color[i]) + ink * color[i] * 0.65)
    return image.reshape(h, w, 3), wire.reshape(h, w, 3), depth.reshape(h, w)


def render_textured_mesh_exact_camera(mesh, atlas_rgb, view, bg_val=None):
    return rasterize(mesh, atlas_rgb, view, view.bg_val if bg_val is None else bg_val)[0]
