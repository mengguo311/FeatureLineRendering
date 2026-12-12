"""Collect the measured release inputs without rerunning the experiments."""
from hashlib import sha256
import json
from pathlib import Path
import re

from brep_unified.schema_and_io import ROOT, STEM_ROOT
from run_unified_iter2_fusion import OUT, dump

OUTPUTS = OUT.parent
FINAL = OUTPUTS / "final"
MASTER = FINAL / "UNIFIED_MASTER_REPORT.json"
FUSION = OUT / "UNIFIED_ITER2_FUSION_REPORT.json"
STEM_REPORT = STEM_ROOT / "outputs/iter2/ITER2_7SPECIES_REPORT.json"


def read(path):
    def invalid(token):
        raise ValueError(f"Invalid JSON number {token} in {path}")
    return json.loads(path.read_text(), parse_constant=invalid)


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect():
    fusion = read(FUSION)
    rows = fusion["scenes"]
    loader = {}
    for line in (OUTPUTS / "loader_checks.log").read_text().splitlines():
        scene, n, view, shift = line.split()
        loader[scene] = dict(source_rows=int(n), held_out_view=view, alignment_shift_px=float(shift))
    for line in (OUTPUTS / "partitions.log").read_text().splitlines():
        scene, training, held_out, _ = line.split()
        loader[scene]["partition_check_views"] = {"training":int(training), "held_out":int(held_out)}
    tests = {}
    for path in [OUTPUTS / "test_suite.log", OUT / "test_suite.log"]:
        result = re.search(r"(\d+) passed in ([\d.]+)s", path.read_text())
        tests[str(path.relative_to(ROOT))] = dict(passed=int(result[1]), seconds=float(result[2]))
    winners = [s for s,r in rows.items() if r["quality"]["clamped"]["psnr"] >
               max(x["psnr"] for x in r["compare"].values())]
    artifacts = sorted(p for p in OUTPUTS.rglob("*") if p.suffix in {".png",".gif",".obj",".mtl"}
                       and (OUT in p.parents or FINAL in p.parents))
    return dict(
        scenes=rows, gif=fusion["gif"], loader_checks=loader, stem_topology=read(STEM_REPORT),
        iteration_test_runs=tests, final_test_receipt="FINAL_VERIFICATION_RECEIPT.json",
        integration_checks={p.stem:read(p) for p in sorted(OUTPUTS.glob("*.json"))},
        sources={"fusion":str(FUSION.relative_to(ROOT)), "stem_topology":str(STEM_REPORT),
                 "loader":"outputs/loader_checks.log"},
        summary={"registered_scenes":len(loader), "flagship_scenes":len(rows),
                 "stem_only_scenes":sorted(set(loader)-set(rows)), "beats_prior_psnr":winners,
                 "leaf_pairs":sum(r["edit"]["bend"]["unified"]["pairs"] for r in rows.values()
                                  if "bend" in r.get("edit",{})),
                 "optical_core_gaps":sum(t["transparent_core_gaps"] for r in rows.values()
                                         for t in r.get("optical",{}).values())},
        artifact_sha256={str(p.relative_to(ROOT)):digest(p) for p in artifacts},
    )


if __name__ == "__main__":
    FINAL.mkdir(parents=True, exist_ok=True)
    dump(MASTER, collect())
