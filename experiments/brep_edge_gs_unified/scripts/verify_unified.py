"""Verify scientific records, serialized artifacts, source hygiene and tests."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image
from plyfile import PlyData
import trimesh

from scripts.source_hygiene import source_audit
from build_master_report import FINAL, FUSION, MASTER, OUTPUTS, collect, digest, read
from brep_unified.scene_loader import SCENES
from brep_unified.schema_and_io import ROOT
from iter2_figures import MESHES, ORDER
from render_unified_hero import HERO
from run_unified_iter2_fusion import OUT, dump

RECEIPT = FINAL / "FINAL_VERIFICATION_RECEIPT.json"


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def role_gaussian_audit():
    from run_opt_iter3_brep_gaussians import OUT as role_out, SCENES as scenes, paths, strict_counts
    from brep_unified.schema_and_io import load_gaussian_ply
    from brep_unified.unified_clamping import load_anchor_bundle

    records = read(role_out / "ITER3_BREP_GAUSSIANS_REPORT.json")["scenes"]
    require(set(records) == set(scenes), "Iteration 3 scene roster")
    for file in ("ITER3_SUMMARY_TABLES.md", "iter3_v05_vs_v06_brep_gaussians_8x_proof.png",
                 "line_npr_brep_gs_hero_teaser.png"):
        require((role_out / file).is_file(), file)
    reloaded = {}
    for scene, record in records.items():
        ply, anchors, _ = paths(scene)
        baseline = read(OUT / "records" / f"{scene}_verify.json")
        require(record["baseline_sha256"] == baseline["ply_sha256"], scene)
        roster = read(OUT / "records" / f"{scene}_core.json")["views"]
        require(set(record["views"]) == set(roster), scene)
        require(set(record["train"]).isdisjoint(roster) and len(record["loss"]) == 80, scene)
        for path in (ply, anchors):
            require(digest(path) == record["sha256"][path.name], path)
        reloaded[scene] = strict_counts(load_gaussian_ply(ply), load_anchor_bundle(anchors))
        require(reloaded[scene] == record["violations"] == {"curve": 0, "stem": 0}, scene)
        for crop in record["optical"].values():
            require(crop["methods"]["v06"]["gaps"] == 0, (scene, crop["center"]))
        edit = record["edit"]
        if edit is not None:
            require(edit["audit"] == 0 and edit.get("seam_crack_pixels_2d", 0) == 0, scene)
            require(edit.get("seam_gap_3d_max", 0) < 5e-6 and edit.get("fork_gap", 0) < 5e-6
                    and edit.get("intra_leaf_strain_rmse", 0) < 5e-7, scene)
    return reloaded


def artifact_audit():
    master, fusion = read(MASTER), read(FUSION)
    require(master == collect(), "Master report differs from source records or release artifacts")
    rows = fusion["scenes"]
    require(set(rows)==set(ORDER) and set(master["loader_checks"])==set(SCENES), "Scene roster")
    require(all(0 <= r["alignment_shift_px"] <= .20 for r in master["loader_checks"].values()),
            "Registration error")
    stems=master["stem_topology"]
    require(set(stems["scenes"]) == set(SCENES[4:]) and stems["all_topology_pass"], "Stem coverage")
    for sc,r in stems["scenes"].items():
        topo=r["v05"]["topology"]
        require(topo["euler_characteristics"]==[2]*topo["connected_surfaces"]
                and r["v05"]["audit"]["affected_face_fraction"]<.01, sc)
    require(len(master["summary"]["beats_prior_psnr"])==6 and master["summary"]["optical_core_gaps"]==0,
            "Clamping summary")
    reports = [p for p in OUTPUTS.rglob("*.json") if p != RECEIPT]
    for p in reports:
        require(isinstance(read(p),dict),p)
    plys, meshes = {}, {}
    for sc, row in rows.items():
        for phase in set(row)-{"quality"}:
            path=OUT/"records"/f"{sc}_{phase}.json"
            require(read(path)==row[phase],path)
        require(set(row["core"]["refinement_train"]).isdisjoint(row["core"]["views"]), sc)
        verify=row["verify"]
        require(all(r is None or r["violations"] == 0 for r in verify["strict_violations"].values())
                and not any(verify["frozen_max_abs_diff"].values()),sc)
        path=OUT/"clamped_plys"/f"{sc}_unified_clamped.ply"
        h=digest(path)
        require(h==verify["ply_sha256"],path)
        data=PlyData.read(path)["vertex"].data
        require(len(data)>=master["loader_checks"][sc]["source_rows"] and
                {f"f_rest_{i}" for i in range(45)} <= set(data.dtype.names),path)
        plys[sc]={"sha256":h, "rows":len(data)}
    for sc in MESHES:
        folder=OUT/"brep_meshes"/sc
        stats=rows[sc]["mesh"]
        sizes={f:(folder/f).stat().st_size for f in ["scene.obj","scene.mtl","atlas.png"]}
        require(sizes==stats["bytes"] and sum(sizes.values())<=4_500_000, folder)
        mesh=trimesh.load(folder/"scene.obj",force="mesh",process=False)
        require(len(mesh.faces)==stats["num_faces"] and np.isfinite(mesh.vertices).all()
                and mesh.visual.material.image is not None, folder)
        meshes[sc]=sum(sizes.values())
    require(rows["chair"]["mesh"]["surface_gaussian_coverage_pct"]>=99 and
            rows["chair"]["mesh"]["bake_views"]==rows["chair"]["core"]["refinement_train"], "Chair bake")
    require(rows["scan24"]["mesh"]["preview_background"]==1, "Studio background")
    expected=[OUT/(n+".png") for n in ("iter2_7scene_5archetype_compact_meshes",
              "iter2_entity_vs_knn_bending_and_composable_edit","iter2_joint_stem_leaf_8x_clamping")]
    images=sorted(OUTPUTS.rglob("*.png"))
    require(set(expected+[FINAL/HERO])<=set(images),"Missing release figure")
    for path in images:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            if path==FINAL/HERO:
                require(im.size==(2400,1100),path)
    gif=OUT/"iter2_unified_composable_showcase.gif"
    with Image.open(gif) as im:
        require(im.n_frames==fusion["gif"]["frames"]==24 and im.info["loop"]==0,gif)
        for i in range(24):
            im.seek(i)
            im.load()
    links=re.findall(r'\]\(([^)]+)\)',(ROOT/"README.md").read_text())
    for link in links:
        if "://" not in link:
            require((ROOT/link.split("#")[0]).exists(),link)
    from botanical_iter3_evidence import verify_botanical_release
    from run_botanical_zeroshot_generalization import verify_generalization_release
    from run_botanical_wind_v3_showcase import verify_wind_v3_release
    return dict(botanical_wind_v3=verify_wind_v3_release(), botanical_generalization=verify_generalization_release(), botanical_wind=verify_botanical_release(), role_gaussians=role_gaussian_audit(), sources=source_audit(), reports=len(reports), clamped_plys=plys, mesh_bytes=meshes,
                pngs=len(images), hero_pixels=[2400,1100], gif_frames=24, readme_links=len(links),
                master_sha256=digest(MASTER))


def verify_all():
    FINAL.mkdir(parents=True,exist_ok=True)
    result={"passed":False}
    dump(RECEIPT,result)
    try:
        audit=artifact_audit()
        result["artifacts"]=audit
        # Test the new audit during first-time verification as well as on reruns.
        candidate=ROOT/".cache"/"pending_artifact_audit.json"
        candidate.parent.mkdir(exist_ok=True)
        dump(candidate,audit)
        cmd=[sys.executable,"-W","error::SyntaxWarning","-m","pytest","tests/"]
        proc=subprocess.run(cmd,cwd=ROOT,env={**os.environ,"UNIFIED_TEST_AUDIT":str(candidate)},
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(proc.stdout,flush=True)
        proc.check_returncode()
        result["pytest"]={"command":cmd,"summary":proc.stdout.strip().splitlines()[-1].strip("= ")}
        result["passed"]=True
    except Exception as error:
        result["error"]=str(error)
        raise
    finally:
        result["finished_utc"]=datetime.now(timezone.utc).isoformat()
        dump(RECEIPT,result)
    print(f"Passed. Receipt written to {RECEIPT}")
