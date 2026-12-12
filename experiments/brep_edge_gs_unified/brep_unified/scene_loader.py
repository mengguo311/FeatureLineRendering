"""Read-only v05 bundles. Projection uses native positive camera Z and integer pixel centers."""

from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
from dataclasses import dataclass, fields
import numpy as np
import cv2
import torch
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from .schema_and_io import (
    VEC,
    STEM_ROOT,
    BOTANICAL_ROOT,
    BranchingStemGraph,
    WORK,
    RADE,
    FOUNDATION,
    CGLIB,
    GaussianCloud,
    CalibratedView,
    resolve_read_path,
    load_gaussian_ply,
)

SCENES = (
    "scan24",
    "drums",
    "chair",
    "scan65",
    "ficus",
    "brassica",
    "bonsai",
    "flowers",
    "garden",
    "cotton_rose",
    "rubber_tree",
)
RAW_BOTANICAL_SOURCES = {
    p[7:-4]: WORK / "lit_review/current_comparison/leaf_fit/data" / p for p in (
        "plant1_green_pepper.ply", "plant4_golden_pothos.ply", "plant5_white_flag_bush.ply",
        "plant6_lucky_bamboo.ply", "plant7_black_pearl_pepper.ply", "plant8_ruby_leaf.ply",
    )
}
RAW_BOTANICAL_SOURCES["blueberry"] = WORK / "data/blueberry/published_preview.ply"
REG = RADE / "c2l50_multiview05_v01"


@dataclass
class SceneBundle:
    scene_name: str
    cloud: GaussianCloud
    train_views: list
    eval_views: list
    v05_network: dict
    control_points: np.ndarray
    reference_source: str
    stem_graph: BranchingStemGraph | None = None
    source_ply: Path | None = None


def document(path):
    return json.loads(resolve_read_path(path).read_text(encoding="utf-8"))


def archive(path):
    return np.load(resolve_read_path(path), allow_pickle=False)


def reference_image(path, w, h, bg):
    a = np.asarray(Image.open(resolve_read_path(path)).convert("RGBA"), dtype="f") / 255
    rgb = a[:, :, :3] if bg is None else a[:, :, :3] * a[:, :, 3:] + bg * (1 - a[:, :, 3:])
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def make_view(meta, name, split, path, bg, image=None):
    with archive(path) as z:
        rgb, alpha = z["rgb"], z["alpha"]
        depth = z["depth"] if "depth" in z else z["median_camera_z"]
    w, h = meta["width"], meta["height"]
    if image:
        rgb = reference_image(image, w, h, None if image.is_relative_to(RADE) else bg)
    front = np.where((alpha > 0.05) & np.isfinite(depth), depth, 0).astype("f")
    jump = (maximum_filter(front, 3) - minimum_filter(front, 3)) / np.maximum(front, 0.0001)
    w2c = np.asarray(meta["extrinsic"])
    c2w = np.linalg.inv(w2c)
    return CalibratedView(
        name,
        split,
        w,
        h,
        *[meta[k] for k in ("fx", "fy", "cx", "cy")],
        w2c,
        c2w,
        c2w[:3, 3],
        rgb,
        alpha,
        depth,
        front,
        jump,
        bg_val=bg,
    )


def synthetic_cameras(scene, split):
    base = CGLIB / scene
    doc = document(base / f"transforms_{split}.json")
    cams = {}
    for frame in doc["frames"]:
        stem = frame["file_path"].split("/")[-1]
        fx = 400 / np.tan(doc["camera_angle_x"] / 2)
        w2c = np.linalg.inv(np.array(frame["transform_matrix"]) @ np.diag([1, -1, -1, 1]))
        cams[f"{split}_{stem}"] = dict(
            extrinsic=w2c,
            width=800,
            height=800,
            cx=399.5,
            cy=399.5,
            fx=fx,
            fy=fx,
            image=base / (frame["file_path"] + ".png"),
        )
    return cams


def spread(names, n):
    return (
        [names[i] for i in np.linspace(0, len(names) - 1, min(n, len(names)), dtype=int)]
        if names
        else []
    )


def load_stem(scene):
    with archive(STEM_ROOT / "outputs/iter2/models" / (scene + ".npz")) as data:
        graph = BranchingStemGraph.from_model(data)
        checksum = str(data["source_means_sha256"])
    report = document(STEM_ROOT / "outputs/iter2/ITER2_7SPECIES_REPORT.json")
    published = report["scenes"][scene]
    mesh = resolve_read_path(STEM_ROOT / "outputs/iter2/primary_meshes" / (scene + ".obj")).read_bytes()
    if sha256(mesh).hexdigest() != published["obj_sha256"]:
        raise ValueError("Published tube mesh digest mismatch")
    if (
        sha256(
            resolve_read_path(STEM_ROOT / "outputs/iter2/models" / (scene + ".npz")).read_bytes()
        ).hexdigest()
        != published["model_sha256"]
    ):
        raise ValueError("Published stem graph digest mismatch")
    lines = mesh.splitlines()
    graph.mesh_metadata = dict(
        vertices=np.array([line.split()[1:] for line in lines if line.startswith(b"v ")], float),
        triangles=np.array([line.split()[1:] for line in lines if line.startswith(b"f ")], int) - 1,
        audit=published["v05"]["audit"],
        topology=published["v05"]["topology"],
        obj_sha256=published["obj_sha256"],
        scope=published["scope"],
        geometry_digest=graph.geometry_digest(),
    )
    return graph, checksum


def orbit_bundle(scene, ntrain, neval, stem):
    base = WORK / "lit_review/stalk_slices"
    sources = document(WORK.parent / "outputs/v02-skeleton-kernel-binding-results.json")
    cloud = load_gaussian_ply(sources["scenes"][scene]["source_file"])
    roster = document(WORK.parent / "outputs/v04-retained-stem-results.json")["contour_fit"]["scenes"][
        scene
    ]
    if set(roster["train_camera_names"]) & set(roster["heldout"]["camera_names"]):
        raise ValueError("Overlapping orbit splits")
    tr, ev = [], []
    for split, dest, limit, directory, names in (
        ("train", tr, ntrain, base / "angle_adaptive/orbit_cache", roster["train_camera_names"]),
        ("eval", ev, neval, base / "transfer/external", roster["heldout"]["camera_names"]),
    ):
        for name in spread(names, limit):
            with archive(directory / scene / (name + ".npz")) as z:
                if str(z["view_name"]) != name or not name.startswith(
                    "train_" if split == "train" else "test_"
                ):
                    raise ValueError("Orbit camera identity mismatch")
                w2c = z["w2c"].astype(float)
                w2c[:3, :3] = w2c[:3, :3] @ stem.source_to_canonical_rotation
                w2c[:3, 3] = w2c[:3, 3] / stem.normalization_scale - w2c[:3, :3] @ stem.source_origin
                alpha = z["alpha"]
                depth = z["depth"] / stem.normalization_scale
                front = np.where((alpha > 0.05) & np.isfinite(depth), depth, 0)
                jump = (maximum_filter(front, 3) - minimum_filter(front, 3)) / np.maximum(front, 1e-4)
                c2w = np.linalg.inv(w2c)
                view = CalibratedView(
                    name,
                    split,
                    *alpha.shape[::-1],
                    *[float(z[k]) for k in ("fx", "fy", "cx", "cy")],
                    w2c,
                    c2w,
                    c2w[:3, 3],
                    z["rgb"] if "rgb" in z else None,
                    alpha,
                    depth,
                    front,
                    jump,
                )
                if view.rgb is None:
                    view.rgb = render_gaussian_cloud_gpu(cloud, view)[0]
                dest.append(view)
    net = dict(scene=scene, curves=[], control_points=np.empty((0, 3)))
    return SceneBundle(scene, cloud, tr, ev, net, net["control_points"], "held-out orbit RGB", stem, Path(sources["scenes"][scene]["source_file"]))


def check_binding(cloud, checksum):
    if sha256(cloud.means.astype("<f4").tobytes()).hexdigest() != checksum:
        raise ValueError("Stem graph belongs to another cloud")


def load_scene_bundle(scene_name, max_train_views=12, max_eval_views=4, *, original_train_rgb=False):
    sc = scene_name
    if sc not in SCENES:
        raise ValueError(sc)
    if min(max_train_views, max_eval_views) < 0:
        raise ValueError("View limits must be nonnegative")
    cache = VEC / f"cache_{sc}_c2l_views"
    tr, ev = [], []
    stem, checksum = load_stem(sc) if sc in SCENES[4:] else (None, None)
    if sc in ("cotton_rose", "rubber_tree"):
        bundle = orbit_bundle(sc, max_train_views, max_eval_views, stem)
        check_binding(bundle.cloud, checksum)
        return bundle
    if sc in ("brassica", "bonsai", "flowers", "garden"):
        base = WORK / "full_reconstruction" / sc
        inp = base / "input"
        network = base / "vector/v05"
        manifest = document(inp / "manifest.json")
        model = (
            BOTANICAL_ROOT / "outputs/universal_5scene_v01" / sc / "universal_botanical_sh3.ply"
        )
        cloud = load_gaussian_ply(model)
        if set(manifest["train_views"]) & set(manifest["eval_views"]):
            raise ValueError("Overlapping manifest splits")
        for split, dest, limit in [("train", tr, max_train_views), ("eval", ev, max_eval_views)]:
            for name in spread(manifest[split + "_views"], limit):
                with archive(inp / "views" / f"{name}.npz") as z:
                    if str(z["view_name"]) != name or str(z["split"]) != (
                        "train" if split == "train" else "test"
                    ):
                        raise ValueError(f"Camera identity or partition mismatch for {name}")
                    args = {
                        k: z[k]
                        for k in (
                            "rgb",
                            "alpha",
                            "depth",
                            "front_depth",
                            "depth_jump",
                            "w2c",
                            "c2w",
                            "cam_center",
                        )
                    }
                    dest.append(
                        CalibratedView(
                            name,
                            split,
                            int(z["width"]),
                            int(z["height"]),
                            *[float(z[k]) for k in ("fx", "fy", "cx", "cy")],
                            **args,
                            bg_val=float(manifest.get("white_background", True)),
                        )
                    )
        source = "held-out canonical source-model render"
    else:
        network = VEC / (f"cross_scene_{sc}" if sc != "ficus" else "ficus_full_v05")
        synthetic = sc in ("ficus", "drums", "chair")
        bg = float(synthetic)
        inp = REG / "scenes" / sc / "inputs"
        reg = document(REG / "REGISTRY.json")["scenes"].get(sc, {})
        if synthetic:
            cams = synthetic_cameras(sc, "train")
            cams.update(synthetic_cameras(sc, "test"))
            model = (
                FOUNDATION
                / f"tier1/out/multiscene_foundation/training/{sc}/seed_1729/checkpoints/point_cloud/iteration_30000/point_cloud.ply"
            )
        else:
            cams = {}
            model = reg["model"]
        if sc == "ficus":
            model = BOTANICAL_ROOT / "outputs/universal_5scene_v01" / sc / "universal_botanical_sh3.ply"
        cloud = load_gaussian_ply(model)
        if reg:
            cams.update({c["view"]: c for c in reg["cameras"]})
        eval_names = reg.get(
            "eval_views", ["test_r_1", "test_r_7", "test_r_14", "test_r_79", "test_r_99"]
        )
        excluded = set(eval_names)
        if isinstance(reg.get("GS_holdout"), list):
            excluded.update(reg["GS_holdout"])
        cached = sorted(p.name.split("_c2l_3dgs")[0] for p in cache.glob("*.npz"))
        build = reg.get("build_views", [])
        extra = [
            n
            for n in cached
            if n in cams
            and n not in excluded
            and n not in build
            and (not synthetic or n.startswith("train_"))
        ]
        if set(build) & excluded:
            raise ValueError("Registry includes held-out build cameras")
        train_names = build[:max_train_views] + spread(extra, max(0, max_train_views - len(build)))
        for split, names, dest in [
            ("train", train_names, tr),
            ("eval", eval_names[:max_eval_views], ev),
        ]:
            for name in names:
                meta = cams[name]
                path = inp / f"{name}.npz"
                if not path.is_file():
                    path = cache / f"{name}_c2l_3dgs.npz"
                image = None
                if split == "train" and original_train_rgb:
                    image = (
                        CGLIB / sc / "train" / (name[len("train_") :] + ".png")
                        if synthetic
                        else RADE / "data/prepared" / sc / "images" / (name + ".png")
                    )
                if split == "eval":
                    if sc == "ficus":
                        # Match the registered evaluation pose against both original Blender partitions.
                        candidates = []
                        for part in ("val", "test"):
                            doc = document(CGLIB / sc / f"transforms_{part}.json")
                            for fr in doc["frames"]:
                                pose = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1])
                                candidates.append(
                                    (
                                        np.linalg.norm(pose - np.linalg.inv(meta["extrinsic"])),
                                        CGLIB / sc / (fr["file_path"] + ".png"),
                                    )
                                )
                        error, image = min(candidates)
                        if error > 0.001:
                            raise ValueError(f"No matching reference pose for {name}")
                    elif synthetic:
                        image = CGLIB / sc / "test" / (name[5:] + ".png")
                    else:
                        image = RADE / "data/prepared" / sc / "images" / (name + ".png")
                dest.append(make_view(meta, name, split, path, bg, image))
        source = "original held-out RGB"
    if {v.view_name for v in tr} & {v.view_name for v in ev}:
        raise ValueError("overlapping camera splits")
    doc = document(network / "curve_network.json")
    with archive(network / "curve_controls.npz") as z:
        doc.update(control_points=z["control_points"], knots=z["knots"])
    if stem is not None:
        check_binding(cloud, checksum)
    return SceneBundle(sc, cloud, tr, ev, doc, doc["control_points"], source, stem, Path(model))


def rasterizer_for_view(view, bg_val=None):
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=torch.float32)

    w, h = view.width, view.height
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = 2 * view.fx / w, 2 * view.fy / h
    p[0, 2], p[1, 2] = (2 * view.cx + 1 - w) / w, (2 * view.cy + 1 - h) / h
    p[2, 2], p[2, 3], p[3, 2] = 100 / 99.99, -1 / 99.99, 1
    settings = GaussianRasterizationSettings(
        image_width=w,
        image_height=h,
        tanfovx=w / (2 * view.fx),
        tanfovy=h / (2 * view.fy),
        bg=tensor(np.full(3, view.bg_val if bg_val is None else bg_val)),
        scale_modifier=1.0,
        viewmatrix=tensor(view.w2c.T),
        projmatrix=tensor((p @ view.w2c).T),
        sh_degree=3,
        campos=tensor(view.cam_center),
        prefiltered=False,
        debug=False,
    )
    return GaussianRasterizer(settings)


@torch.no_grad()
def render_gaussian_cloud_gpu(cloud, view, bg_val=None, custom_rgb=None, return_depth=False):
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=torch.float32)

    xyz = tensor(cloud.means)
    out = rasterizer_for_view(view, bg_val)(
        means3D=xyz,
        means2D=torch.zeros_like(xyz),
        shs=tensor(cloud.shs) if custom_rgb is None else None,
        colors_precomp=tensor(custom_rgb) if custom_rgb is not None else None,
        opacities=tensor(cloud.opacities.reshape(-1, 1)),
        scales=tensor(cloud.scales),
        rotations=tensor(cloud.quats_wxyz),
    )
    result = (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy(), out[4][0].cpu().numpy())
    return (*result, out[3][0].cpu().numpy()) if return_depth else result


@dataclass
class StemView:
    name: str
    alpha: np.ndarray
    depth: np.ndarray
    world_to_camera: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    split: str = ""
    rgb: np.ndarray | None = None

    @classmethod
    def from_source(cls, view, stem):
        """Project canonical stem coordinates into the same source-image pixels."""
        cam = view.w2c.copy()
        cam[:3, 3] = (cam[:3, :3] @ stem.source_origin + cam[:3, 3]) * stem.normalization_scale
        cam[:3, :3] = cam[:3, :3] @ stem.source_to_canonical_rotation.T
        return cls(
            view.view_name,
            view.alpha,
            view.depth * stem.normalization_scale,
            cam,
            np.array([view.fx, view.fy]),
            np.array([view.cx, view.cy]),
            view.split if view.split == "train" else "test",
            view.rgb,
        )
