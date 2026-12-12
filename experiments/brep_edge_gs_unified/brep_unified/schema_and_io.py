"""Public object-space model and pickle-free interchange."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stem.stem_gaussian_clamping import StemKernelAnchors
from tempfile import NamedTemporaryFile

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.special import expit, logit
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
_inputs = json.loads(Path(__file__).with_name("input_roots.json").read_text())
WORK, RADE, CGLIB, FOUNDATION = (Path(_inputs[key]) for key in ("WORK", "RADE", "CGLIB", "FOUNDATION"))
VEC = ROOT.parent / "vec_spline3d_v01/outputs"
STEM_ROOT = ROOT.parent / "slice_stem_v05"
BOTANICAL_ROOT = ROOT.parent / "universal_botanical_v01"
WRITE_ALLOWED_ROOTS = (ROOT,)
READ_ALLOWED_ROOTS = (
    *WRITE_ALLOWED_ROOTS,
    WORK.parent,
    RADE,
    CGLIB,
    FOUNDATION,
    VEC,
    STEM_ROOT,
    BOTANICAL_ROOT,
    ROOT.parent / "brep_edge_gs_v01",
)


def _resolve(path, roots):
    path = Path(path).resolve()
    if not any(path.is_relative_to(root) for root in roots):
        raise PermissionError(path)
    return path


def resolve_read_path(path):
    return _resolve(path, READ_ALLOWED_ROOTS).resolve(strict=True)


def resolve_write_path(path):
    return _resolve(path, WRITE_ALLOWED_ROOTS)


RIM, CREASE, GENERATOR, TEXTURE = ROLES = (
    "OPEN_TRIM_RIM",
    "SHARP_CREASE_EDGE",
    "CONTOUR_GENERATOR",
    "IN_SURFACE_TEXTURE_VEIN",
)
PLANE, SHELL, STEM, PATCH, RESIDUAL = ARCHETYPES = (
    "PLANAR_TRIMMED_PATCH",
    "REVOLUTION_OR_SWEPT_SHELL",
    "BRANCHING_STEM_GRAPH",
    "FREEFORM_CURVE_PATCH",
    "VOLUMETRIC_RESIDUAL_CLUSTER",
)


@dataclass(frozen=True)
class BRepConfig:
    active_opacity_min: float = 0.03
    crease_dihedral_min_deg: float = 42.0
    depth_step_min: float = 0.025
    side_balance_min: float = 0.20
    alpha_drop_min: float = 0.45
    k_neighbors: int = 14
    min_patch_size: int = 45
    max_thickness_ratio: float = 0.35
    normal_cos_min: float = 0.66
    plane_normal_cos_min: float = 0.77
    curve_samples: int = 24


@dataclass
class GaussianCloud:
    means: np.ndarray
    scales: np.ndarray
    quats_wxyz: np.ndarray
    cov6: np.ndarray
    surfel_normals: np.ndarray
    opacities: np.ndarray
    rgb_dc: np.ndarray
    shs: np.ndarray


@dataclass
class CalibratedView:
    view_name: str
    split: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: np.ndarray
    c2w: np.ndarray
    cam_center: np.ndarray
    rgb: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    front_depth: np.ndarray
    depth_jump: np.ndarray
    normal_map: np.ndarray | None = None
    bg_val: float = 1.0


def require_camera_split(views, split, *, allow_empty=False):
    names = set()
    if not views and not allow_empty:
        raise ValueError("Cameras are required")
    heldout = {"eval", "test", "heldout", "val"}
    for view in views:
        name = getattr(view, "view_name", None) or view.name
        prefix = name.split("_")[0].lower()
        label = view.split or prefix
        if name in names or (split == "train" and (label != "train" or prefix in heldout)):
            raise ValueError("Duplicate or held-out camera in training inputs")
        if split != "train" and (label not in heldout or prefix == "train"):
            raise ValueError("Expected a held-out camera")
        names.add(name)


@dataclass
class ObjectSpaceCurve:
    curve_id: int
    primitive_type: str
    points_3d: np.ndarray
    tangents_3d: np.ndarray
    width_world: float
    opacity: float
    confidence: float
    v05_role: str
    physical_role: str
    dihedral_deg: float
    depth_step_ratio: float
    side_support_balance: float
    albedo_contrast: float
    is_barrier: bool
    supporting_views: list[str]
    plane_id: int | None = None
    coaxial_family_id: int | None = None
    generator_id: int | None = None
    alpha_drop: float = 0.0


@dataclass
class BranchingStemGraph:
    node_xyz: np.ndarray
    edge_nodes: np.ndarray
    edge_radius: np.ndarray
    edge_kind: np.ndarray
    edge_group: np.ndarray
    anchor_node: np.ndarray
    p_med: float
    source_to_canonical_rotation: np.ndarray
    source_origin: np.ndarray
    normalization_scale: float
    surface_ids: np.ndarray
    surface_edge: np.ndarray
    surface_t: np.ndarray
    surface_weight: np.ndarray
    evidence: dict = field(default_factory=dict)
    mesh_metadata: dict = field(default_factory=dict)
    source_means_sha256: str | None = None

    def __post_init__(self):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        nodes, edges = self.node_xyz, self.edge_nodes
        if nodes.shape != (len(nodes), 3) or not np.isfinite(nodes).all():
            raise ValueError("Invalid stem vertices")
        if edges.shape != (len(edges), 2) or edges.dtype.kind not in "ui" or not len(edges):
            raise ValueError("Expected indexed stem segments")
        if np.any(edges < 0) or np.any(edges >= len(nodes)):
            raise ValueError("Stem node index outside forest")
        adjacency = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(nodes), len(nodes)))
        components = connected_components(adjacency, directed=False, return_labels=False)
        if len(edges) - len(nodes) + components or np.any(
            np.linalg.norm(np.diff(nodes[edges], axis=1), axis=2) == 0
        ):
            raise ValueError("Expected an acyclic forest with positive segment lengths")
        if (
            self.edge_radius.shape != edges.shape
            or not np.isfinite(self.edge_radius).all()
            or np.any(self.edge_radius <= 0)
            or self.edge_kind.shape != (len(edges),)
            or not np.isin(self.edge_kind, [0, 1, 2, 3]).all()
            or self.edge_group.shape != (len(edges),)
        ):
            raise ValueError("Invalid edge attributes")
        if (
            not np.isfinite(self.normalization_scale)
            or self.normalization_scale <= 0
            or not np.isfinite(self.p_med)
            or self.p_med <= 0
            or self.source_origin.shape != (3,)
            or not np.isfinite(self.source_origin).all()
            or self.source_to_canonical_rotation.shape != (3, 3)
            or not np.allclose(
                self.source_to_canonical_rotation.T @ self.source_to_canonical_rotation,
                np.eye(3),
                atol=1e-5,
            )
        ):
            raise ValueError("Invalid source-to-canonical transform")
        if (
            any(
                a.shape != self.surface_ids.shape
                for a in (self.surface_edge, self.surface_t, self.surface_weight)
            )
            or np.any(self.surface_ids < 0)
            or len(np.unique(self.surface_ids)) != len(self.surface_ids)
            or np.any(self.surface_edge < 0)
            or np.any(self.surface_edge >= len(edges))
        ):
            raise ValueError("Invalid stem evidence binding")

    @classmethod
    def from_model(cls, model):
        names = {f.name for f in fields(cls)} - {"evidence", "mesh_metadata", "source_means_sha256"}
        return cls(
            **{k: model[k] for k in names},
            source_means_sha256=(
                str(model["source_means_sha256"]) if "source_means_sha256" in model else None
            ),
            evidence={
                k: v for k, v in model.items() if k not in names and np.asarray(v).dtype.kind in "bifu"
            },
        )

    def model(self):
        return {
            **self.evidence,
            **{
                f.name: getattr(self, f.name)
                for f in fields(self)
                if f.name not in ("evidence", "mesh_metadata") and getattr(self, f.name) is not None
            },
        }

    def geometry_digest(self):
        from hashlib import sha256

        digest = sha256()
        for value in (self.node_xyz, self.edge_nodes, self.edge_group, self.edge_radius, self.p_med):
            digest.update(np.asarray(value).tobytes())
        return digest.hexdigest()

    def source_points(self, points):
        return (
            points @ self.source_to_canonical_rotation / self.normalization_scale + self.source_origin
        )


@dataclass(frozen=True)
class PetioleAttachment:
    leaf_id: int
    stem_id: int
    node_id: int


@dataclass
class GeometricEntity:
    entity_id: int
    archetype: str
    gaussian_indices: np.ndarray
    boundary_curve_ids: list[int]
    boundary_loops_3d: list[np.ndarray]
    local_origin: np.ndarray
    local_axes: np.ndarray
    plane_normal: np.ndarray | None = None
    plane_offset: float | None = None
    axis_origin: np.ndarray | None = None
    axis_dir: np.ndarray | None = None
    profile_h: np.ndarray | None = None
    profile_r: np.ndarray | None = None
    periodic_ctrl_2d: np.ndarray | None = None
    camber_coeffs: np.ndarray | None = None
    area_world: float = 0.0
    thickness_ratio: float = 0.0
    boundary_support_fraction: float = 0.0
    adjacent_entity_ids: list[int] = field(default_factory=list)
    periodic_ctrl_3d: np.ndarray | None = None
    stem_graph: BranchingStemGraph | None = None
    refined_boundary: bool = False


@dataclass
class SharedCreaseEdge:
    crease_id: int
    entity_a: int
    entity_b: int
    curve_ids: list[int]
    polyline_3d: np.ndarray
    tangents_3d: np.ndarray
    mean_dihedral_deg: float
    length_world: float


@dataclass
class BRepUnifiedGraph:
    scene_name: str
    entities: list[GeometricEntity]
    curves: list[ObjectSpaceCurve]
    shared_creases: list[SharedCreaseEdge]
    gaussian_entity_ids: np.ndarray
    stats: dict
    petiole_attachments: list[PetioleAttachment] = field(default_factory=list)


BRepEntityGraph = BRepUnifiedGraph


def load_gaussian_ply(path):
    return cloud_from_rows(PlyData.read(resolve_read_path(path))["vertex"].data)


def cloud_from_rows(v):

    def cols(names):
        return np.stack([v[key] for key in names], axis=1).astype("f")

    def group(prefix, count):
        return cols([f"{prefix}_{i}" for i in range(count)])

    xyz = cols("xyz")
    scales = np.exp(group("scale", 3))
    q = group("rot", 4)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    opacity = expit(v["opacity"])
    if "filter_3D" in v.dtype.names:
        filtered = np.sqrt(scales**2 + v["filter_3D"][:, None] ** 2)
        opacity *= np.prod(scales / np.maximum(filtered, 1e-18), axis=1)
        scales = filtered
    rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix().astype("f")
    cov = (rot * scales[:, None, :] ** 2) @ rot.transpose(0, 2, 1)
    dc = group("f_dc", 3)
    sh = np.concatenate(
        [dc[:, None, :], group("f_rest", 45).reshape(-1, 3, 15).transpose(0, 2, 1)], axis=1
    )
    return GaussianCloud(
        xyz,
        scales,
        q,
        cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
        rot[np.arange(len(q)), :, scales.argmin(1)],
        np.clip(opacity, 1e-12, 1 - 1e-7),
        np.clip(0.5 + 0.28209479177387814 * dc, 0, 1),
        sh,
    )


def save_gaussian_ply(path, cloud, *, frozen_source=None, frozen_rows=None, opacity_only_rows=None):
    dest = resolve_write_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    vertex = cloud_rows(cloud)
    if frozen_source is not None:
        # Preserve source log-scale, logit and quaternion bytes across serialization.
        source = PlyData.read(resolve_read_path(frozen_source))["vertex"].data
        vertex[frozen_rows] = source[frozen_rows]
        if opacity_only_rows is not None:
            logits = vertex["opacity"][opacity_only_rows]
            vertex[opacity_only_rows] = source[opacity_only_rows]
            vertex["opacity"][opacity_only_rows] = logits
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        PlyData([PlyElement.describe(vertex, "vertex")]).write(f)
    Path(f.name).replace(dest)
    return dest


def save_brep_graph(path, graph):
    dest = resolve_write_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = bytearray()

    def encode(obj):
        if isinstance(obj, np.ndarray):
            offset = len(blob)
            blob.extend(obj.tobytes())
            return {"array": [offset, obj.dtype.str, obj.shape]}
        if is_dataclass(obj):
            return {f.name: encode(getattr(obj, f.name)) for f in fields(obj)}
        if isinstance(obj, dict):
            return {key: encode(value) for key, value in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [encode(x) for x in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    header = json.dumps(encode(graph), allow_nan=False, separators=(",", ":")).encode()
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        np.savez_compressed(f, header=np.frombuffer(header, "u1"), data=np.frombuffer(blob, "u1"))
    Path(f.name).replace(dest)
    return dest


def load_brep_graph(path):
    with np.load(resolve_read_path(path), allow_pickle=False) as z:
        data = z["data"]

        def decode(d):
            if set(d) == {"array"}:
                offset, dtype, shape = d["array"]
                dtype = np.dtype(dtype)
                if dtype.kind not in "biuf" or offset < 0 or any(dim < 0 for dim in shape):
                    raise ValueError("Invalid numeric array descriptor")
                return np.ndarray(shape, dtype, buffer=data, offset=offset)
            return d

        graph = json.loads(z["header"].tobytes(), object_hook=decode)
    for e in graph["entities"]:
        if e.get("stem_graph") is not None:
            e["stem_graph"] = BranchingStemGraph(**e["stem_graph"])
    graph.setdefault("petiole_attachments", [])
    for key, cls in [
        ("petiole_attachments", PetioleAttachment),
        ("entities", GeometricEntity),
        ("shared_creases", SharedCreaseEdge),
    ]:
        graph[key] = [cls(**row) for row in graph[key]]
    from .line_asset_refiner import LineAsset

    graph["curves"] = [
        (
            LineAsset(**(r | {"junction_ids": tuple(r["junction_ids"])}))
            if "junction_ids" in r
            else ObjectSpaceCurve(**r)
        )
        for r in graph["curves"]
    ]
    return BRepEntityGraph(**graph)


def cloud_rows(cloud):
    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.column_stack(
        (
            cloud.means,
            cloud.surfel_normals,
            cloud.shs[:, 0],
            cloud.shs[:, 1:].transpose(0, 2, 1).reshape(-1, 45),
            logit(cloud.opacities),
            np.log(cloud.scales),
            cloud.quats_wxyz,
        )
    )
    vertex = np.ascontiguousarray(data, dtype="<f4").view([(n, "<f4") for n in names]).ravel()
    return vertex


def stabilize_ply_parameters(cloud: GaussianCloud) -> None:
    """Choose physical float32 values that survive stock log/exp and quaternion normalization."""
    from scipy.special import expit, logit

    for values, encode, decode in [(cloud.scales, np.log, np.exp), (cloud.opacities, logit, expit)]:
        for step in range(96):
            decoded = decode(encode(values))
            changed = decoded != values
            if not changed.any():
                break
            values[changed] = decoded[changed]
            if step % 16 == 15:
                # Move past a floating-point two-cycle by a few ulps.
                values[changed] *= np.float32(1 - 2e-6)
        else:
            raise ArithmeticError("Could not stabilize PLY scalar encoding")
    q = np.ascontiguousarray(cloud.quats_wxyz)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for step in range(24):
        norm = np.linalg.norm(q, axis=1)
        rows = np.flatnonzero(norm != 1)
        if not len(rows):
            break
        col = np.argsort(-abs(q[rows]), axis=1)[np.arange(len(rows)), (step // 2) % 4]
        v = q[rows, col]
        direction = np.copysign(np.float32(np.inf), np.where(norm[rows] < 1, v, -v))
        q[rows, col] = np.nextafter(v, direction)
    else:
        raise ArithmeticError("Could not stabilize unit quaternions")
    cloud.quats_wxyz = q


@dataclass
class EntityKernelAnchor:
    """Rest coordinates for the companion Iteration 1 graph, indexed by exported PLY row.

    Plane rows store up to 48 legacy or 96 refined MVC weights. Their intrinsic columns contain outer
    segment index, segment fraction, tangent and signed lateral residual, and
    height. Zero weights select the extrapolation chart at an exterior edge.
    Shell columns contain normalized height, azimuth, radius ratio, radial
    offset and axial overrun. Patch columns contain normalized radius, azimuth
    and signed camber residual. Shared-crease rows additionally identify the
    graph crease and its nearest segment independently of the outer chart.
    The curve-anchored mask includes unchanged band rows and both M2 children.
    Exterior rows retain their source positions and signed chart coordinates.
    """

    indices: np.ndarray
    source_indices: np.ndarray
    entity_id: np.ndarray
    intrinsic: np.ndarray
    mvc: np.ndarray
    edge_idx: np.ndarray
    edge_t: np.ndarray
    crease_id: np.ndarray
    d_perp: np.ndarray
    edge_tangent_3d: np.ndarray
    inward_normal_3d: np.ndarray
    surface_normal_3d: np.ndarray
    sigma_perp_raw: np.ndarray
    clamped: np.ndarray
    exterior_residual: np.ndarray
    ribbon: np.ndarray | None = None
    halo: np.ndarray | None = None
    verified_curve_supported: np.ndarray | None = None
    curve_anchored_mask: np.ndarray | None = None
    edge_centerline: np.ndarray | None = None
    radial_mask: np.ndarray | None = None
    kappa_row: np.ndarray | None = None
    open_rim: np.ndarray | None = None

    @property
    def constraint_mask(self):
        surface = (
            self.curve_anchored_mask
            if self.curve_anchored_mask is not None
            else ~self.exterior_residual
        )
        return surface if self.radial_mask is None else surface | self.radial_mask


@dataclass
class UnifiedAnchorBundle:
    anchors: EntityKernelAnchor
    kappa: float
    sigma_min: float
    stem_anchors: StemKernelAnchors | None = None
    additional_constraints: tuple = ()


AnchorBundle = UnifiedAnchorBundle
