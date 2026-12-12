"""Run the registered BRepEdgeGS experiments from the repository root."""
import argparse


def stems(scene):
    import numpy as np
    from brep_unified.scene_loader import load_scene_bundle
    from brep_unified.stem_pipeline import fit_stem_forest
    from brep_unified.stem.manifold_tubes import build_manifold_stem_surface
    from run_unified_iter2_fusion import OUT, dump

    bundle = load_scene_bundle(scene, 10000, 0)
    fitted, metrics = fit_stem_forest(bundle.stem_graph, bundle.train_views, cloud=bundle.cloud)
    vertices, faces, _, audit, _ = build_manifold_stem_surface(fitted.model())
    dest = OUT.parent / "stems" / scene
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "model.npz", **fitted.model())
    with (dest / "primary.obj").open("w") as stream:
        np.savetxt(stream, fitted.source_points(vertices), fmt="v %.17g %.17g %.17g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")
    dump(dest / "fit.json", {"refit": metrics, "surface": audit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "perceive": "Build entity and curve graphs from registered training views",
        "stems": "Refit a registered forest and export its manifold tube mesh",
        "clamp": "Perceive, clamp, refine and evaluate vanilla SH3 clouds",
        "edit-npr": "Run the registered coupled, shell or canopy edit and voxel style",
        "export-mesh": "Bake and rasterize compact textured OBJ bundles",
        "verify-all": "Audit release files and run the full test suite",
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, description=description, help=description)
        if name != "verify-all":
            sub.add_argument("scenes", nargs="*", metavar="SCENE")
    args = parser.parse_args()
    if args.command == "verify-all":
        from verify_unified import verify_all
        verify_all()
        return

    from run_unified_iter2_fusion import CACHE, SCENES, perceive, stage
    from brep_unified.scene_loader import SCENES as registered, load_scene_bundle
    roster = {"perceive": registered, "clamp": SCENES, "stems": registered[4:],
              "edit-npr": ["scan24", "drums", "ficus", "cotton_rose", "rubber_tree"],
              "export-mesh": SCENES[:7]}[args.command]
    selected = args.scenes or roster
    if set(selected) - set(roster):
        parser.error(f"{args.command} supports {', '.join(roster)}")
    for scene in selected:
        if args.command == "stems":
            stems(scene)
        elif args.command == "perceive":
            CACHE.mkdir(parents=True, exist_ok=True)
            perceive(load_scene_bundle(scene, 3, 0, original_train_rgb=True), CACHE / scene)
        else:
            stage(scene, {"clamp": "core", "edit-npr": "edit", "export-mesh": "mesh"}[args.command])


if __name__ == "__main__":
    main()
