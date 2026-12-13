"""Read-only LeafFit reproduction via the local v02 comparison adapter."""

import sys
import json
from pathlib import Path
import numpy as np
import torch
from brep_unified.schema_and_io import ROOT, load_gaussian_ply
from hashlib import sha256

HERE = ROOT / "outputs/siggraph/master"
EXTERNAL = ROOT.parents[1] / "brain/48eb7555-77d2-4416-a9b8-173755682d02/scratch"
SHARED = ["ficus", "green_pepper", "golden_pothos", "lucky_bamboo", "white_flag_bush"]


def fit(scene):
    sys.path.insert(0, str(EXTERNAL))
    import run_leaffit_vs_ours_benchmark as lf

    assert Path(lf.LEAFFIT_REPO) == EXTERNAL / "leaf_fit_repo"
    source = HERE.parent / "rank1" / scene / "source.ply"
    c = load_gaussian_ply(source)
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    np.random.seed(42)
    segs, _, cyl, seg = lf.leaffit_geodesic_segment(c, device)
    print(scene, seg, flush=True)
    asset, stats = lf.build_leaffit_single_template_and_mls(
        c, segs, cyl, device, k_ctrl=32, optim_steps=120
    )
    directory = HERE / scene
    directory.mkdir(exist_ok=True, parents=True)
    np.savez(directory / "mesh.npz", **asset)
    files = [
        source,
        Path(lf.__file__),
        *[
            EXTERNAL / "leaf_fit_repo/core" / file
            for file in ["apex_grouping.py", "mls.py", "generic_utils.py"]
        ],
    ]
    (directory / "mesh.json").write_text(
        json.dumps(
            dict(
                seg=seg,
                stats=stats,
                sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    for scene in sys.argv[1:] or SHARED:
        fit(scene)


class Mesh:
    def __init__(self, scene):
        import subprocess, ctypes

        so = ROOT / ".cache" / f"mesh_{scene}.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-shared",
                "-std=c++17",
                "-fPIC",
                str(Path(__file__).with_name("siggraph_mesh.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        self.raster = ctypes.CDLL(str(so)).raster
        self.raster.restype = None
        with np.load(HERE / scene / "mesh.npz", allow_pickle=False) as f:
            self.mesh = dict(f)
        if not all(np.isfinite(a).all() for a in self.mesh.values()):
            raise ValueError("Nonfinite mesh")

    def render(self, v):
        import ctypes, cv2

        m = self.mesh
        verts = m["v_def_world"]
        n, k, _ = verts.shape
        faces = (m["faces"] + np.arange(n)[:, None, None] * k).reshape(-1, 3)
        out = np.ones((v.height * 2, v.width * 2, 4), "f")
        out[:, :, 3] = 0

        def draw(p, uv, f, tex):
            if not len(f):
                return
            xyz = p @ v.w2c[:3, :3].T + v.w2c[:3, 3]
            xy = xyz[:, :2] / xyz[:, 2:] * [v.fx, v.fy] + [v.cx, v.cy]
            data = np.ascontiguousarray(np.c_[2 * xy + 0.5, xyz[:, 2], uv], dtype="f")
            f = np.ascontiguousarray(f, dtype=np.int32)
            tex = np.ascontiguousarray(tex, dtype="f")
            assert f.min() >= 0 and f.max() < len(p) and tex.shape == (len(tex), len(tex), 3)
            ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
            self.raster(
                out.shape[1], out.shape[0], len(f), ptr(data), ptr(f), len(tex), ptr(tex), ptr(out)
            )

        draw(verts.reshape(-1, 3), np.tile(m["uv_norm"], (n, 1)), faces, m["tex_rgb"])
        draw(
            m["cyl_verts"],
            np.zeros((len(m["cyl_verts"]), 2)),
            m["cyl_faces"],
            m["cyl_cols"][:1, None, :],
        )
        out[:, :, 3] = out[:, :, 3] > 0
        image = cv2.resize(out, (v.width, v.height), interpolation=cv2.INTER_AREA)
        return image[:, :, :3].copy(), image[:, :, 3]
