"""Forward-only M3 playback on CUDA. Host work is confined to packing and export."""

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
from types import SimpleNamespace
import subprocess
import os
import shutil
from tempfile import NamedTemporaryFile
import numpy as np
import torch
from . import botanical_boundary_certifier as bc, botanical_npr as npr
from . import botanical_aeroelastic_wind as wind
from .schema_and_io import ROOT, GaussianCloud

STYLES = tuple(npr.BOTANICAL_NPR_PRESETS)
_PRESETS = dict(zip(("Herbarium", "Gongbi", "Sumi-e", "Impasto"), STYLES))
_PRESETS["Photorealistic"] = None
P = ct.c_void_p
F = ct.c_float


@lru_cache(None)
def kernels():
    """Build only inside the local cache. Link the installed forward ABI
    directly to avoid the training wrapper's synchronous tile-count read.
    """
    from diff_gaussian_rasterization import _C

    src = Path(__file__).with_name("botanical_playback.cu")
    arch = "sm_%d%d" % torch.cuda.get_device_capability()
    key = hashlib.sha256(src.read_bytes() + _C.__file__.encode()).hexdigest()[:16]
    out = ROOT / ".cache" / f"playback-{arch}-{key}.so"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(f".tmp-{os.getpid()}")
        subprocess.run(
            [
                shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc",
                "-shared",
                "-Xcompiler=-fPIC",
                "-O3",
                "-std=c++17",
                "-arch=" + arch,
                str(src),
                _C.__file__,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(out)
    return ct.CDLL(str(out))


def project_segments(x, a, b):
    inputs = [np.ascontiguousarray(v, dtype=np.float64) for v in (x, a, b)]
    result = tuple(np.empty(len(x), dt) for dt in (np.int64, float, float))
    kernels().project_segments(len(x), len(a), *(P(v.ctypes.data) for v in (*inputs, *result)))
    return result


def ptr(t):
    if not (t.is_cuda and t.is_contiguous() and t.element_size() == 4):
        raise ValueError("Expected contiguous CUDA float32 or int32 tensor")
    return P(t.data_ptr())


def run(name, n, *args):
    if not n:
        return
    values = [
        ptr(t) if torch.is_tensor(t) else F(t) if isinstance(t, float) else ct.c_int(int(t))
        for t in (n, *args)
    ]
    argv = (P * len(values))(*(ct.addressof(v) for v in values))
    err = kernels().launch(name.encode(), int(n), argv)
    if err:
        raise RuntimeError((name, err))


def gpu(x):
    a = np.asarray(x)
    t = torch.from_numpy(
        np.ascontiguousarray(a, dtype=np.int32 if a.dtype.kind in "biu" else np.float32)
    )
    return t.pin_memory().cuda(non_blocking=True)


def camera_gpu(view):
    from .scene_loader import rasterizer_for_view

    s = rasterizer_for_view(view).raster_settings
    return SimpleNamespace(
        width=view.width,
        height=view.height,
        fx=view.fx,
        fy=view.fy,
        view_matrix_gpu=s.viewmatrix,
        proj_matrix_gpu=s.projmatrix,
        cam_center_gpu=s.campos,
        bg=s.bg,
    )


def _atlas(assets, rest, parent):
    """Freeze material coordinates including refined children. A posed pullback
    cancels the forward jet on each child offset exactly."""
    c, graph, bundle, lines = assets
    offset = rest.means - c.means[parent]
    starts = len(c.means) + np.r_[0, np.cumsum([len(q.points_3d) for q in lines.curves])]
    charts = bc.blade_charts(
        c,
        graph,
        bundle,
        lines,
        rest=(c, lines),
        jacobian=np.broadcast_to(np.eye(3), (len(c.means), 3, 3)),
    )
    table = []
    frames = []
    archive = []
    polys = []
    rim = []
    lo = 0
    lookup = {rec["entity_id"]: rec["margin_curve_id"] for rec in lines.leaf_records}
    owner = np.full(len(c.means), -1, int)
    for entity in graph.entities:
        owner[entity.gaussian_indices] = entity.entity_id
    owner[bundle.anchors.indices] = bundle.anchors.entity_id
    for ch in charts:
        cid = lookup[owner[ch.ids[0]]]
        n = len(ch.rim)
        poly = np.column_stack((ch.material, np.zeros(n)))
        polys.append(np.vstack((poly, poly[0])))
        rim.append(starts[cid] + np.r_[np.arange(n), 0])
        ids = np.r_[ch.ids, len(c.means) + np.flatnonzero(np.isin(parent[len(c.means) :], ch.ids))]
        ids = ids[rest.opacities[ids] >= bc.ACTIVE]
        j = np.searchsorted(ch.ids, parent[ids])
        uv = ch.uv[j] + bc._mv(ch.pullback[j], offset[ids])
        frames.append(
            np.column_stack((ch.pullback[j].reshape(-1, 6), uv, np.full(len(ids), ch.thickness)))
        )
        # CPU-only registration datum. A stock child is stored as an
        # independently rounded center, so remeasure it relative to the
        # deformed parent, never relative to its own rounded coordinates.
        archive.append(
            np.column_stack(
                (ch.pullback[j].reshape(-1, 6), ch.uv[j], np.full(len(ids), ch.thickness))
            )
        )
        table.append(np.column_stack((ids, np.tile([lo, lo + n, lo], (len(ids), 1)))))
        lo += n + 1
    return dict(
        export_chart=np.vstack(archive),
        export_polygon=np.vstack(polys),
        atlas=np.vstack(table),
        chart=np.vstack(frames),
        polygon=np.vstack(polys),
        rim=np.concatenate(rim),
    )


def _ribbons(lines, starts, node_start):
    seg = []
    params = []
    limbs = []
    radius = []
    roles = []
    median = (
        np.median(np.concatenate([l["radii_3d"] for l in lines.stem_limbs]))
        if lines.stem_limbs
        else 1.0
    )
    for c in lines.curves:
        p = c.points_3d
        ix = np.arange(len(p)) + starts[c.curve_id]
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if not u[-1]:
            continue
        u /= u[-1]
        w = np.ones(len(p))
        a = w.copy()
        if c.stem_limb_id >= 0 and c.physical_role == npr.GENERATOR:
            l = lines.stem_limbs[c.stem_limb_id]
            rad = np.array(l["radii_3d"])
            ids = node_start + np.array(l["node_ids"])
            limbs.append(
                np.column_stack((ix, ids, np.r_[ids[0], ids[:-1]], np.r_[ids[1:], ids[-1]]))
            )
            radius.append(rad * (-1 if c.curve_id == l["contour_curve_ids"][0] else 1))
            w = np.clip((rad / median) ** 0.45, 0.55, 2.2)
        elif c.vein_order == 1:
            w = 1 - 0.75 * u
        elif c.vein_order == 2:
            a = 0.85 - 0.7 * u
            w = 0.55 * a
        elif c.physical_role == npr.RIM:
            w = 1 - 0.28 * np.sin(np.pi * u) ** 6
        k = np.delete(np.arange(len(p) - 1), np.asarray(c.disconnected_segments, int))
        seg.append(ix[k])
        params.append(np.column_stack((w[k], a[k])))
        roles.extend([c.physical_role] * len(k))
    wa = np.vstack(params)
    names, inv = np.unique(roles, return_inverse=True)
    styles = []
    for key in STYLES:
        preset = npr.BOTANICAL_NPR_PRESETS[key]
        rows = [preset.roles[role] for role in names]
        ink = np.array([[s.px_width, s.opacity * s.enabled, *s.color_rgb] for s in rows])[inv]
        ink[:, :2] *= wa
        styles.append(ink)
    return dict(
        segments=np.concatenate(seg),
        ink=np.stack(styles),
        limbs=np.vstack(limbs) if limbs else np.empty((0, 4), int),
        radius=np.concatenate(radius) if radius else np.empty(0),
    )


def _pigments(rest, bundle):
    sun, ao = npr.compute_voxel_light_field_gpu(rest)
    rgb = rest.rgb_dc.clip(0, 1)
    pigment = np.sqrt(rgb)
    a = bundle.anchors
    rows = a.curve_anchored_mask
    ids = a.indices[rows]
    pool = np.ones(len(rgb))
    pool[ids] -= 0.12 * np.exp(-abs(a.d_perp[rows]) / rest.scales[ids].max(1).clip(1e-10))
    washes = []
    bg = []
    for key in STYLES:
        preset = npr.BOTANICAL_NPR_PRESETS[key]
        bg.append(preset.background)
        if preset.surface == "oil":
            x = (0.1 + 1.24 * rgb - 0.22 * rgb.mean(1, keepdims=True)) * (
                0.8 + 0.28 * sun - 0.07 * ao
            )[:, None]
        elif preset.surface == "mineral":
            x = (
                0.18 * np.array(preset.background)
                + 0.87 * pigment * (0.78 + 0.22 * sun - 0.08 * ao)[:, None]
                + 0.22 * (pigment - pigment.mean(1, keepdims=True))
            )
        else:
            x = npr.shade_role_surface(rest, [], bundle, preset, (sun, ao)).rgb_dc
        washes.append((x if preset.surface == "sumi" else x * pool[:, None]).clip(0, 1))
    return dict(light=np.stack((sun, ao)), wash=np.stack(washes), background=bg)


def _pack(rig, rest, parent, pigments=None, atlas=None):
    r = rig.tree
    if r.mechanics != "M3":
        raise ValueError("Requires M3")
    c = rig.cloud
    lines = rig.lines
    N = len(c.means)
    offset = rest.means - c.means[parent]
    offset[r.weld_ids] = 0
    starts = N + np.r_[0, np.cumsum([len(q.points_3d) for q in lines.curves])]
    node_start = starts[-1]
    points = [r.points, *[q.points_3d for q in lines.curves], r.nodes]
    stem = rig.bundle.stem_anchors
    ids = np.r_[stem.ids, r.extra_stem]
    query = [
        np.column_stack((ids, r.bind[ids])),
        np.column_stack((node_start + np.arange(len(r.nodes)), r.station_bind)),
    ]
    for q in lines.curves:
        cid = q.curve_id
        bind = r.stem_curve_bindings.get(cid)
        if bind is None and q.stem_limb_id >= 0:
            bind = np.asarray(lines.stem_limbs[q.stem_limb_id]["node_ids"])
        if bind is not None:
            use = np.flatnonzero(bind >= 0)
            query.append(np.column_stack((starts[cid] + use, bind[use])))
    levels = {}
    parts = []
    for l in r.order:
        if l.grounded:
            continue
        d = 0 if l.virtual or l.parent_kind == "stem" else levels[l.parent_id] + 1
        levels[l.record["entity_id"]] = d
        parts.append(l)
    parts.sort(key=lambda l: levels[l.record["entity_id"]])
    L = len(parts)
    stride = max(len(l.spine) - 1 for l in parts)
    rods = np.zeros((L, stride, 11))
    leaves = []
    sites = []
    weights = []
    maps = []
    info = []
    indices = []
    extra = []
    tiers = []
    cursor = 0
    tail = node_start + len(r.nodes)
    for i, l in enumerate(parts):
        eid = l.record["entity_id"]
        d = levels[eid]
        if len(tiers) == d:
            tiers.append([i, 0, cursor, 0])
        m = l.material
        length = m.arc[-1]
        u = m.arc / length
        leaves.append(np.r_[l.normal, l.e2, length, l.width, l.phase[2], l.soft])
        delta = np.diff(l.spine, axis=0)
        rods[i, : len(delta)] = np.column_stack((delta, l.sides, l.tangents, u[:-1], u[1:]))
        dest = [l.ids]
        for q in l.owned:
            cid = q.curve_id
            dest.append(starts[cid] + r.curve_samples.get((eid, cid), np.arange(len(q.points_3d))))
        dest = np.concatenate(dest)
        count = len(dest)
        src = np.full(count, -1)
        points.append(l.contact_center[None])
        query.append(np.array([[tail, l.contact_node]]))
        base = tail
        tail += 1
        if not l.virtual:
            if l.parent_kind == "stem":
                points.append(m.x[m.near])
                src[m.near] = np.arange(len(m.near)) + tail
                query.append(np.column_stack((src[m.near], l.contact_bind)))
                tail += len(m.near)
            else:
                src[m.near] = m.source
        info.append(
            [cursor + l.anchor_index, base, src[l.anchor_index], int(l.parent_kind == "leaf")]
        )
        indices.append(np.column_stack((np.full(count, i), i * stride + m.j)))
        maps.append(np.column_stack((dest, src)))
        weights.append(np.column_stack((m.blend_grad, m.blend, m.midrib_distance)))
        sites.append(
            np.column_stack(
                (
                    m.x - l.spine[m.j] - m.t[:, None] * delta[m.j],
                    m.ds,
                    m.grad,
                    m.s,
                    m.t,
                    m.weight,
                    length / np.diff(m.arc)[m.j],
                )
            )
        )
        extra.append(np.column_stack((m.primary, m.primary_grad, m.lateral_offset)))
        cursor += count
        tiers[-1][1] += 1
        tiers[-1][3] += count
    air = rig.air
    cfg = air.cfg
    bases = np.stack([l.spine[0] for l in parts])
    az = np.deg2rad(18)
    lag = (
        -2
        * np.pi
        * cfg.advection_cycles_across_crown
        * ((bases - air.center) @ (np.array([np.cos(az), np.sin(az)]) @ air.basis))
        / air.span
    )

    def spectrum(a):
        return np.concatenate([a.real, -a.imag], 0)

    modes = np.zeros((len(rig.branch_modes), len(r.nodes), 3), complex)
    modes[:, r.child[r.primary]] = rig.branch_modes
    model = next(e.stem_graph for e in rig.graph.entities if e.archetype == wind.STEM).model()
    paths = model.get("edge_path_id", np.arange(len(r.edges)))
    candidates = [
        np.flatnonzero((paths == paths[k]) | np.isin(r.edges, edge).any(1))
        for k, edge in enumerate(r.edges)
    ]
    x = np.vstack(points)
    rim = atlas.result() if atlas else _atlas((c, rig.graph, rig.bundle, lines), rest, parent)
    anchored = np.isin(rim["atlas"][:, 0], r.weld_ids)
    ids = rim["atlas"][anchored, 0]
    rim["chart"][anchored, 6:8] -= bc._mv(
        rim["chart"][anchored, :6].reshape(-1, 2, 3), rest.means[ids] - c.means[ids]
    )
    return dict(
        rest=x,
        rest_centers=rest.means,
        parents=parent,
        offset=offset,
        rest_factors=bc._factor(rest, slice(None)),
        cov3d_rest=rest.cov6,
        shs=rest.shs,
        opacity=np.where(rest.opacities < 1e-10, 0, rest.opacities),
        nodes=r.nodes,
        order=np.argsort(r.depth),
        depth_ptr=np.r_[0, np.cumsum(np.bincount(r.depth.astype(int)))],
        parent=np.where(r.parent < 0, np.arange(len(r.nodes)), r.parent),
        query=np.vstack(query),
        collar_radius=rig.collar_radius,
        branch=spectrum(modes),
        rods=rods,
        sites=np.vstack(sites),
        extra=np.vstack(extra),
        indices=np.vstack(indices),
        mapping=np.vstack(maps),
        weights=np.vstack(weights),
        info=info,
        leaves=leaves,
        tiers=tiers,
        loads=np.stack([l.loads for l in parts]),
        frequency=[l.base_freq for l in parts],
        modes=spectrum(np.stack([l.modes for l in parts], 1)),
        basis=air.basis,
        lag=lag[:, None],
        gp=air.gp,
        ap=air.ap,
        macro=air.macro,
        gust=[0.65, 0.24, 0.11],
        wander=air.macro**-0.9 / sum(air.macro**-0.9),
        eddy_phase=bases @ air.k.T + air.ep,
        eddy_freq=air.modes,
        eddy_direction=wind.unit(air.modes ** (-5 / 6))[:, None] * air.d,
        config=[
            r.surface.spacing,
            np.deg2rad(cfg.direction_wander_deg),
            cfg.eddy_strength_deg * 0.015,
            np.deg2rad(cfg.vortex_flutter_deg),
            cfg.loop_seconds,
            int(cfg.periodic_loop),
        ],
        layout=[N, node_start],
        starts=starts,
        pinned=np.flatnonzero(r.support),
        weld_ids=r.weld_ids,
        edges=r.weld_edges,
        limit=r.weld_limit,
        islands=r.island,
        sources=np.column_stack((stem.ids, stem.source_edge_id)),
        paths=paths,
        ends=r.edges,
        radii=r.radii,
        ptr=np.r_[0, np.cumsum(list(map(len, candidates)))],
        candidates=np.concatenate(candidates),
        **rim,
        rim_rest=x[rim["rim"]],
        **_ribbons(lines, starts, node_start),
        **(pigments.result() if pigments else _pigments(rest, rig.bundle)),
    )


def _checksum(data):
    h = hashlib.sha256(b"botanical-M3-2")
    for key, a in sorted(data.items()):
        h.update(repr((key, a.shape, a.dtype.str)).encode())
        h.update(a.data)
    return np.frombuffer(h.digest(), np.uint8)


def save_gpu_rig_cache(runtime, path):
    data = {k: v.cpu().numpy() for k, v in vars(runtime.d).items()}
    data.update(runtime.archive)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        np.savez(temp, checksum=_checksum(data), **data)
    Path(temp.name).replace(path)


def load_gpu_rig_cache(path):
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    if not np.array_equal(data.pop("checksum", None), _checksum(data)):
        raise ValueError("GPU rig checksum mismatch")
    return BotanicalGPURuntime(None, packed=data)


def zeros(*shape):
    return torch.zeros(shape, device="cuda", dtype=torch.float32)


def _unit(x):
    return torch.nn.functional.normalize(x, dim=-1)


class BotanicalGPURuntime:
    """One mutable rig on GPU 0, with no per-frame allocation on the host
    for geometry. Use camera_gpu once, then update its CUDA matrices in place
    or supply another resident camera. Frames are HWC RGB and HW alpha.

    The native forward ABI uses the default stream. Check overflow after a
    playback batch when using new cameras or extreme zooms. Increase the tile
    budget at construction for views dominated by very large splats.
    """

    @classmethod
    def build(cls, assets, rest, parents):
        """Pack (cloud, graph, anchors, lines) and the registered split cloud.
        Independent chart and lighting work overlaps the CPU graph build.
        """
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            atlas = pool.submit(_atlas, assets, rest, parents)
            pigments = pool.submit(_pigments, rest, assets[2])
            rig = wind.build_botanical_wind_rig(
                *assets, mechanics="M3", playback_project=project_segments
            )
            return cls(None, packed=_pack(rig, rest, parents, pigments, atlas))

    def __init__(self, rig, rest=None, parents=None, *, packed=None, tile_capacity=65536):
        self.tile_capacity = tile_capacity
        kernels()
        if packed is None:
            packed = _pack(
                rig,
                rest if rest is not None else rig.cloud,
                parents if parents is not None else np.arange(len(rig.cloud.means)),
            )
        self.archive = {k: packed.pop(k) for k in list(packed) if k.startswith("export_")}
        self.n, self.node_start = map(int, packed["layout"])
        self.sp, self.wander, self.eddy, self.flutter, self.period, self.periodic = map(
            float, np.asarray(packed["config"], np.float32)
        )
        self.tiers = np.asarray(packed["tiers"]).tolist()
        d = self.d = SimpleNamespace(**{k: gpu(v) for k, v in packed.items()})
        L = len(d.leaves)
        self.phase = zeros(1)
        self.freq = torch.arange(33, device="cuda", dtype=torch.float32)
        self.cuts = gpu(np.r_[0, np.cumsum(np.bincount(np.asarray(packed["indices"])[:, 0]))])
        self.gain = zeros(L).fill_(1)
        self.material = zeros(4).fill_(1)
        self.frames = zeros(len(d.nodes), 12)
        self.pose = zeros(len(d.rest), 12)
        self.pose[:, :3] = d.rest
        self.pose[:, 3::4] = 1
        self.fixed = self.pose[d.pinned]
        self.stations = zeros(L, d.rods.shape[1], 18)
        self.hinge = zeros(L, 3, 3)
        self.wave = zeros(L, 2)
        self.local = zeros(len(d.sites), 12)
        self.base = zeros(L, 12)
        self.delta = zeros(len(d.weld_ids), 4)
        self.bad = torch.zeros_like(d.weld_ids)
        self.means = zeros(len(d.parents), 3)
        self.factors = zeros(len(d.parents), 3, 3)
        self.cov3D_precomp = zeros(len(d.parents), 6)
        self.tube = zeros(len(d.sources), 4)
        self.workspace = zeros(0)
        self.overflow = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.modes = d.modes
        self.sites = d.sites
        self.ribbon = SimpleNamespace(
            segments=d.segments, limbs=d.limbs, radius=d.radius, ink=d.ink
        )
        run(
            "seed", len(d.atlas), d.atlas, d.chart, d.polygon, d.rim_rest, d.rest_centers, d.opacity
        )
        torch.cuda.synchronize()

    def set_material(self, config):
        """Change global stiffness controls. Reuse rest stations and vein distances."""

        d = self.d
        self.material = gpu(list(vars(config).values()))
        k = self.material
        stiffness = torch.stack([k[3], k[3], k[0], k[2]])
        ratio = self.freq[:, None, None] / (self.period * d.frequency[:, None] * stiffness.sqrt())
        z = torch.fft.rfft(d.loads / stiffness, dim=1).transpose(0, 1) / 64
        z[1:-1] *= 2
        m = z / torch.complex(1 - ratio.square(), 0.44 * ratio)
        self.modes = torch.cat([m.real, -m.imag]).contiguous()
        self.sites = d.sites.clone()
        h = d.indices[:, 0]
        primary, gp, dv = d.extra[:, :1], d.extra[:, 1:4], d.extra[:, 4:]
        scale = (0.18 * d.leaves[h, 7:8]).square() * k[1]
        e = torch.exp(-dv.square().sum(1, True) / scale) * (1 - 1 / (1 + (7 / 3) * k[1]))
        self.sites[:, 6:9] = gp * (1 - e) + 2 * e * primary * dv / scale
        self.sites[:, 11:12] = primary * (1 - e)

    @property
    def curves(self):
        return self.pose[self.n : self.node_start, :3]

    def _stem(self, phase_rad):
        d = self.d
        if torch.is_tensor(phase_rad):
            if not phase_rad.is_cuda:
                raise ValueError("Use a CUDA phase or scalar")
            self.phase.copy_(phase_rad.reshape(1))
        else:
            self.phase.fill_(float(phase_rad))
        if self.periodic:
            self.phase.remainder_(2 * np.pi)
        else:
            self.phase.add_(0.14 * torch.sin(self.phase / np.sqrt(3.0)))
        a = self.freq * self.phase
        self.harmonics = torch.cat((a.cos(), a.sin()))
        vec = (self.harmonics @ d.branch.flatten(1)).reshape(-1, 3)
        run(
            "forward_tree",
            1,
            len(d.depth_ptr) - 1,
            d.depth_ptr,
            d.order,
            d.parent,
            d.nodes,
            vec,
            self.frames,
        )
        run(
            "collars",
            len(d.query),
            d.query,
            d.rest,
            d.parent,
            d.nodes,
            vec,
            d.collar_radius,
            self.frames,
            self.pose,
        )

    def _blade(self):
        # Re-evaluate the advected wind at every petiole for the flutter term.
        # The forced oscillator response itself is a 33-mode real Fourier sum.
        d = self.d
        angle = (self.phase + d.lag) * d.macro
        gust = 0.85 + 0.6 * (torch.sin(angle + d.gp) @ d.gust)
        az = np.pi / 10 + self.wander * (torch.sin(angle + d.ap) @ d.wander)
        w = torch.stack((az.cos(), az.sin()), 1) @ d.basis
        eddy = torch.sin(d.eddy_phase - self.phase * d.eddy_freq) @ d.eddy_direction
        speed = torch.linalg.vector_norm(gust[:, None] * w + self.eddy * eddy, dim=1)
        drag = 0.42 + 0.88 * (w * d.leaves[:, :3]).sum(1).abs()
        power = self.flutter * (0.22 + 0.78 * ((speed * drag - 0.38) / 0.68).clamp(0, 1.45) ** 1.45)
        modes = self.harmonics @ self.modes.flatten(1)
        self.gain.fill_(1)
        run(
            "spines",
            len(d.leaves),
            d.rods.shape[1],
            d.leaves,
            d.rods,
            modes,
            power,
            self.phase,
            self.stations,
            self.hinge,
            self.wave,
            self.material,
            self.gain,
        )
        run(
            "blade",
            len(d.sites),
            d.indices,
            self.sites,
            d.leaves,
            d.rods,
            self.stations,
            self.wave,
            self.local,
        )
        for i, k, j, m in self.tiers:
            run(
                "anchors",
                k,
                i,
                d.info,
                d.mapping,
                d.rest,
                self.pose,
                self.local,
                self.hinge,
                d.leaves,
                self.base,
            )
            run(
                "tier",
                m,
                j,
                d.mapping,
                d.indices,
                d.weights,
                d.rest,
                self.pose,
                self.local,
                self.base,
                self.gain,
                1,
                self.n,
            )
            run(
                "retry",
                k,
                i,
                d.rods.shape[1],
                d.leaves,
                d.rods,
                modes,
                power,
                self.phase,
                self.stations,
                self.hinge,
                self.wave,
                self.material,
                self.gain,
                d.indices,
                self.sites,
                self.local,
                d.info,
                d.mapping,
                d.rest,
                self.pose,
                self.base,
                d.weights,
                self.n,
                self.cuts,
            )
        # A fixed launch count avoids a device reduction and host readback.
        # The last iteration records incompatible islands for translation.
        if len(d.edges):
            self.delta.zero_()
            self.bad.zero_()
            for it in range(25):
                run(
                    "weld",
                    len(d.edges),
                    d.edges,
                    d.limit,
                    d.weld_ids,
                    self.pose,
                    self.delta,
                    self.sp,
                    d.islands,
                    self.bad,
                    int(it == 24),
                )
                run(
                    "correct",
                    len(d.weld_ids),
                    d.weld_ids,
                    self.pose,
                    self.delta,
                    d.rest,
                    d.islands,
                    self.bad,
                    int(it == 24),
                )
            run(
                "correct",
                len(d.weld_ids),
                d.weld_ids,
                self.pose,
                self.delta,
                d.rest,
                d.islands,
                self.bad,
                2,
            )
        self.pose[d.pinned] = self.fixed

    def _cert(self):
        d = self.d
        run(
            "transport",
            len(d.parents),
            d.parents,
            d.offset,
            d.rest_factors,
            self.pose,
            self.means,
            self.factors,
            self.cov3D_precomp,
        )
        run(
            "boundary",
            len(d.atlas),
            d.atlas,
            d.chart,
            d.polygon,
            d.rim,
            d.parents,
            self.pose,
            self.means,
            self.factors,
            self.cov3D_precomp,
        )
        run(
            "tube",
            len(d.sources),
            d.sources,
            d.ends,
            d.radii,
            d.ptr,
            d.candidates,
            self.pose[self.node_start :],
            self.means,
            self.factors,
            self.cov3D_precomp,
            self.tube,
        )

    def step(self, phase_rad, events=None):
        if torch.cuda.current_stream() != torch.cuda.default_stream():
            raise ValueError("RaDe-GS requires the default stream")
        if events:
            events[0].record()
        self._stem(phase_rad)
        if events:
            events[1].record()
        self._blade()
        if events:
            events[2].record()
        self._cert()
        if events:
            events[3].record()
        return self.means, self.cov3D_precomp

    def raster(self, view, bg, x, cov, opacity, rgb=None):
        w, h = view.width, view.height
        cap = max(
            self.tile_capacity, min(650000, int(w * h * 0.67)), len(x) * (4 if w <= 1024 else 6)
        )
        size = 96 * len(x) + 48 * cap + 44 * w * h + 2**23
        if self.workspace.numel() < size:
            self.workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
        out = torch.empty((3, h, w), device="cuda")
        alpha = torch.empty((h, w), device="cuda")
        err = kernels().raster(
            len(x),
            w,
            h,
            F(view.fx),
            F(view.fy),
            ptr(x),
            ptr(cov),
            ptr(opacity),
            ptr(self.d.shs) if rgb is None else None,
            None if rgb is None else ptr(rgb),
            ptr(view.view_matrix_gpu),
            ptr(view.proj_matrix_gpu),
            ptr(view.cam_center_gpu),
            ptr(bg),
            ptr(out),
            ptr(alpha),
            P(self.workspace.data_ptr()),
            ct.c_size_t(size),
            cap,
            ptr(self.overflow),
        )
        if err:
            raise RuntimeError(("raster", err))
        return out.permute(1, 2, 0).clamp_(0, 1), alpha

    def step_and_render_gpu(self, phase_rad, view, style=None, *, events=None):
        style = _PRESETS.get(style, style)
        self.step(phase_rad, events)
        d = self.d
        x, cov, opacity = self.means, self.cov3D_precomp, d.opacity
        bg = view.bg
        rgb = None
        if style is not None:
            i = STYLES.index(style)
            bg = d.background[i]
            _, alpha = self.raster(view, bg, x, cov, opacity, d.wash[i])
            r = build_botanical_ribbons_gpu(
                self.pose[:, :3], self.ribbon, style, view, surface_alpha_gpu=alpha
            )
            x, cov, opacity, rgb = [
                torch.cat((a, b)) for a, b in zip((x, cov, opacity, d.wash[i]), r)
            ]
        if events:
            events[4].record()
        result = self.raster(view, bg, x, cov, opacity, rgb)
        if events:
            events[5].record()
        return result


def build_botanical_ribbons_gpu(
    posed_curves, stem_limbs, preset, view_gpu, *, surface_alpha_gpu=None, lod_max_splats=160000
):
    """Fixed-budget quadrature of projected arc length, with alpha-gated ink."""
    preset = _PRESETS.get(preset, preset)
    d = stem_limbs
    v = view_gpu
    camera = v.cam_center_gpu
    p = posed_curves.clone()
    target, center, left, right = d.limbs.T
    side = _unit(torch.linalg.cross(p[right] - p[left], camera - p[center]))
    p[target] = p[center] + side * d.radius[:, None]
    k = d.segments
    a = p[k]
    edge = p[k + 1] - a
    params = d.ink[STYLES.index(preset)]

    def project(x):
        y = x @ v.proj_matrix_gpu[:3] + v.proj_matrix_gpu[3]
        return y[:, :2] / y[:, 3:].clamp_min(1e-6)

    delta = project(a + edge) - project(a)
    length = 0.5 * torch.sqrt((v.width * delta[:, 0]).square() + (v.height * delta[:, 1]).square())
    count = torch.where(
        params[:, 1] > 0, torch.ceil(length / (params[:, 0] * 0.75).clamp_min(0.95)), 0
    ).clamp_max(256)
    end = count.cumsum(0)
    slots = torch.arange(lod_max_splats, dtype=torch.float32, device=p.device) + 0.5
    t = slots * (end[-1] / lod_max_splats).clamp_min(1)
    idx = torch.searchsorted(end, t, right=True).clamp_max(len(a) - 1)
    step = count[idx].clamp_min(1)
    f = (1 + (t - end[idx]) / step).clamp(0, 1)
    pos = a[idx] + f[:, None] * edge[idx]
    width, opacity = params[idx, :2].T
    pixel = (pos @ v.view_matrix_gpu[:3, 2] + v.view_matrix_gpu[3, 2]).clamp_min(0.001) / (
        v.fx * v.fy
    ) ** 0.5
    w = width * pixel
    sight = _unit(camera - pos)
    pos = pos + (0.85 * w)[:, None] * sight
    if surface_alpha_gpu is not None:
        grid = project(pos).reshape(1, 1, -1, 2)
        coverage = torch.nn.functional.grid_sample(
            surface_alpha_gpu[None, None], grid, align_corners=False
        ).flatten()
        opacity = opacity * ((coverage - 0.05) / 0.35).clamp(0, 1)
    tangent = _unit(edge[idx])
    side = _unit(torch.linalg.cross(sight, tangent))
    ds = torch.linalg.vector_norm(edge[idx], dim=1) / step
    f = torch.stack(
        (
            tangent * (0.75 * ds)[:, None],
            side * (0.5 * w)[:, None],
            torch.linalg.cross(tangent, side) * (0.22 * w)[:, None],
        ),
        2,
    )
    m = f @ f.transpose(1, 2)
    cov = torch.stack((m[:, 0, 0], m[:, 0, 1], m[:, 0, 2], m[:, 1, 1], m[:, 1, 2], m[:, 2, 2]), 1)
    pos = torch.where(((t < end[-1]) & (opacity > 0.0039))[:, None], pos, camera)
    return pos, cov, opacity, params[idx, 2:]


def export_stock_sh3_ply(runtime, phase_rad, ply_path):
    """Snapshot outside playback. Rebuild the tube on CPU and certify disk bytes."""
    r = runtime
    r.step(phase_rad)

    def host(t):
        return t.detach().cpu().numpy()

    d = r.d
    x = host(r.means)
    ids = np.arange(len(x))
    cloud = GaussianCloud(
        x,
        np.empty_like(x),
        np.empty((len(x), 4), "f"),
        np.empty((len(x), 6), "f"),
        np.empty_like(x),
        host(d.opacity).clip(1e-12, 1 - 1e-7),
        np.empty_like(x),
        host(d.shs),
    )
    bc._store(cloud, ids, host(r.factors).astype(float))
    atlas = host(d.atlas)
    rim = host(d.rim)
    chart = r.archive["export_chart"]
    poly = r.archive["export_polygon"]
    pose = host(r.pose).astype(float)
    parent = host(d.parents)
    charts = []
    thickness = chart[:, 8]
    for g in np.split(np.arange(len(atlas)), np.flatnonzero(np.diff(atlas[:, 1])) + 1):
        rows = atlas[g, 0]
        lo, hi = atlas[g[0], 1:3]
        rest = chart[g, :6].reshape(-1, 2, 3)
        inv = np.linalg.inv(pose[parent[rows], 3:].reshape(-1, 3, 3))
        sheet = bc._mv(inv.transpose(0, 2, 1), np.cross(rest[:, 0], rest[:, 1]))
        charts.append(
            bc.BladeChart(
                rows,
                pose[parent[rows], :3],
                chart[g, 6:8],
                rest @ inv,
                pose[rim[lo:hi], :3],
                poly[lo:hi, :2].astype(float),
                float(thickness[g[0]]),
                sheet,
            )
        )
    stem_ids, source = host(d.sources).T
    model = dict(
        node_xyz=pose[r.node_start : r.node_start + len(d.nodes), :3],
        edge_nodes=host(d.ends),
        edge_path_id=host(d.paths),
        edge_radius=host(d.radii),
        source_to_canonical_rotation=np.eye(3),
        source_origin=np.zeros(3),
        normalization_scale=1.0,
        surface_ids=np.arange(len(source)),
        surface_edge=source,
    )
    stem = wind.build_anchors(
        wind.cloud_rows(bc.subset(cloud, stem_ids)), model, protected=np.ones(len(source), bool)
    )
    stem.ids = stem_ids
    # Roundoff in cap/sidewall selection at a joint may change the CPU chart.
    sigma = wind.spread(cloud, stem_ids, stem.normal)
    correct = (stem.clearance > 0) & (sigma > 0.42 * stem.clearance)
    cloud.scales[stem_ids[correct]] *= (0.419 * stem.clearance[correct] / sigma[correct])[:, None]
    loaded, report, repairs, _ = bc.reload_certificate(ply_path, cloud, charts, stem)
    a, b = host(d.weld_ids)[host(d.edges)].T
    rest = host(d.rest)
    tear = (
        np.linalg.norm(loaded.means[a] - loaded.means[b], axis=1)
        - np.linalg.norm(rest[a] - rest[b], axis=1)
    ) / r.sp
    report.update(
        weld_over_3sp=int((tear > 3).sum()),
        weld_max_sp=float(tear.max(initial=0)),
        leaf_reload_repairs=int(repairs),
        stem_roundoff_repairs=int(correct.sum()),
    )
    if (
        report["weld_over_3sp"]
        or report["exterior_centers"]
        or report["stem_tube_positive_clearance"]["violations"]
        or any(
            report["all_active"][k]["violations"]
            for k in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness")
        )
    ):
        raise ArithmeticError(report)
    return report


def reference_covariance(view, x, scales, rotations, opacity, sh):
    """Audit the exact CUDA packing, independently from the CPU PLY loader."""
    scratch = torch.empty(len(x) * 96 + 4096, device="cuda", dtype=torch.uint8)
    cov = zeros(len(x), 6)
    err = kernels().reference_covariance(
        len(x),
        view.width,
        view.height,
        F(view.fx),
        F(view.fy),
        ptr(x),
        ptr(scales),
        ptr(rotations),
        ptr(opacity),
        ptr(sh),
        ptr(view.view_matrix_gpu),
        ptr(view.proj_matrix_gpu),
        ptr(view.cam_center_gpu),
        ptr(cov),
        P(scratch.data_ptr()),
    )
    if err:
        raise RuntimeError(("reference_covariance", err))
    return cov
