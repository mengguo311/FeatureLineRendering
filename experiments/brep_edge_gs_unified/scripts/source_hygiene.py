"""Check import, serialization and scene-independence contracts across Python sources."""
import ast

from brep_unified.scene_loader import SCENES, RAW_BOTANICAL_SOURCES
from brep_unified.schema_and_io import ROOT


def source_audit():
    paths = sorted(ROOT.rglob("*.py"))
    for path in paths:
        tree = ast.parse(path.read_text(), str(path))
        loads = {"numpy.load", "np.load"}
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] + [getattr(n,"module","") or ""]
                if any(s.split(".")[0] == "open3d" for s in mods):
                    raise ValueError(path)
                if isinstance(n, ast.Import):
                    loads.update((a.asname or a.name) + ".load" for a in n.names if a.name == "numpy")
                elif n.module == "numpy":
                    loads.update(a.asname or a.name for a in n.names if a.name == "load")
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and ast.unparse(n.func) in loads:
                if not any(k.arg == "allow_pickle" and isinstance(k.value, ast.Constant)
                            and k.value.value is False for k in n.keywords):
                    raise ValueError(f"{path}:{n.lineno}")
            if path.is_relative_to(ROOT/"brep_unified") and path != ROOT/"brep_unified/scene_loader.py":
                for _, val in ast.iter_fields(n):
                    if isinstance(val, str):
                        if any(s in val.lower() for s in (*SCENES, *RAW_BOTANICAL_SOURCES)):
                            raise ValueError((path,val))
    return {"python_files":len(paths), "core_files":len(list((ROOT/"brep_unified").rglob("*.py")))-1}
