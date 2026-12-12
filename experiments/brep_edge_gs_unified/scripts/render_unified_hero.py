"""Compose the release plate from registered renders and published fork details."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from brep_unified import load_brep_graph
from brep_unified.scene_loader import load_scene_bundle, render_gaussian_cloud_gpu
from brep_unified.schema_and_io import STEM_ROOT, SHELL, PATCH, STEM
from iter2_evidence import visible_trims
from run_unified_iter2_fusion import CACHE, OUT

FINAL = OUT.parent / "final"
HERO = "brep_edge_gs_unified_hero_teaser.png"
INK, TEAL, MUTED = "#172d2b", "#14745c", "#435a56"


def perception(scene):
    b = load_scene_bundle(scene, 0, 1)
    g = load_brep_graph(CACHE / (scene + ".graph.npz"))
    view = b.eval_views[0]
    if scene == "ficus":
        color = np.empty_like(b.cloud.rgb_dc)
        color[:] = [0.65, 0.68, 0.70]
        for e in g.entities:
            value = {SHELL: [0.86, 0.52, 0.18], STEM: [0.42, 0.23, 0.12],
                     PATCH: [0.09, 0.35 + (e.entity_id % 11) / 23, 0.33]}.get(e.archetype)
            if value is not None:
                color[e.gaussian_indices] = value
        pixels = render_gaussian_cloud_gpu(b.cloud, view, custom_rgb=color)[0]
    else:
        _, _, depth = render_gaussian_cloud_gpu(b.cloud, view, return_depth=True)
        pixels = 0.78 + 0.22 * view.rgb.copy()
        for role, color in zip(["IN_SURFACE_TEXTURE_VEIN", "OPEN_TRIM_RIM", "CONTOUR_GENERATOR",
                                "SHARP_CREASE_EDGE"], [[0.30,0.48,0.65], [0.81,0.50,0.14],
                                                       [0.09,0.47,0.35], [0.71,0.14,0.26]]):
            paths = [c.points_3d for c in g.curves if c.physical_role == role]
            pixels[visible_trims(paths, view, depth).astype(bool)] = color
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 1) * 255))


def render(report):
    plate = Image.new("RGB", (2400,1100), "white")
    draw = ImageDraw.Draw(plate)
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    def text(x, y, words, size=23, color=INK, bold=False):
        font = ImageFont.truetype(str(fonts / ("DejaVuSans" + ("-Bold" if bold else "") + ".ttf")), size)
        draw.text((x, y), words, font=font, fill=color, anchor="lt")

    def panel(im, x, y, w, h, trim=False, fill=False):
        if trim:
            bbox = Image.fromarray(np.uint8(np.min(np.asarray(im.convert("RGB")), axis=2) < 225)).getbbox()
            if bbox:
                im = im.crop(bbox)
        if fill:
            tile = ImageOps.fit(im, (w,h), method=Image.Resampling.LANCZOS)
        else:
            tile = ImageOps.contain(im, (w,h), method=Image.Resampling.LANCZOS)
        plate.paste(tile,(x+(w-tile.width)//2,y+(h-tile.height)//2))

    def evidence(sc, tag):
        return Image.open(OUT / "evidence" / sc / (tag + ".png")).convert("RGB")

    text(50,39,"BRepEdgeGS",72,bold=True)
    text(620,61,"Editable boundary representations for Gaussian splats",46)
    text(52,142,"From architectural creases to articulated leaves, one indexed SH3 cloud carries geometry, appearance and motion.",29,MUTED)
    starts = [52+466*i for i in range(5)]
    titles = ["Perceive entities","Reconstruct stems","Constrain splats","Compose edits","Export meshes"]
    subtitles = ["Four edge roles • five archetypes","v04 crossings → v05 manifold",
                 "8× optical zoom • vanilla SH3","Coupled geometry • voxel NPR","Textured OBJ • diffuse atlas"]
    for x,title,subtitle in zip(starts,titles,subtitles):
        draw.rectangle((x,214,x+434,219),fill=TEAL)
        text(x,247,title,35,bold=True)
        text(x,304,subtitle,22,MUTED)
    x=starts[0]
    panel(perception("scan24"),x,361,434,218,fill=True)
    text(x,595,"scan24  /  Physical edge roles",23)
    panel(perception("ficus"),x,653,434,216,trim=True)
    text(x,890,"ficus  /  Pot, forked stems and leaves",21)

    x=starts[1]
    forks=Image.open(STEM_ROOT/"outputs/iter1/iter1_v04_vs_v05_tubes_and_intersections.png")
    for y,top,caption in [(362,40,"ficus  /  30.2% → 0.000%"),(652,147,"cotton rose  /  28.0% → 0.097%")]:
        for j,left in enumerate([386,496]):
            factor=forks.width/600
            box=tuple(round(v*factor) for v in (left,top,left+95,top+94))
            panel(forks.crop(box),x+j*219,y,215,215,fill=True)
        text(x,y+232,caption,23)

    x=starts[2]
    for y,sc in [(362,"ficus"),(652,"rubber_tree")]:
        for j,key in enumerate(["bark","blade"]):
            panel(evidence(sc,key+"_clamped"),x+219*j,y,215,215,fill=True)
        text(x,y+232,sc.replace("_"," ")+"  /  Bark and blade",23)

    x=starts[3]
    panel(evidence("scan24","edit_peak"),x,356,214,134,fill=True)
    panel(evidence("scan24","edit_npr"),x+219,356,215,134,fill=True)
    text(x,506,"scan24 lift  /  716 ms, zero cracks",22)
    text(x,545,"Rubber tree  /  Within-leaf RMSE",19,MUTED)
    for j,key in enumerate(["knn_leaf","entity_leaf"]):
        panel(evidence("rubber_tree",key),x+j*219,573,215,122)
    text(x,705,"kNN → entity  /  0.1135 → 0.000000",22)
    for j,key in enumerate(["blade_cut_peak","edit_npr"]):
        panel(evidence("ficus",key),x+j*219,748,215,124,trim=True)
    text(x,890,"ficus  /  25° bend, cutout, watercolor",21)

    x=starts[4]
    for i,sc in enumerate(["drums","chair","cotton_rose","ficus"]):
        xx=x+(i%2)*220
        yy=356+(i//2)*290
        panel(evidence(sc,"mesh"),xx,yy,206,208,trim=True)
        text(xx,yy+223,sc.replace("_"," "),23,bold=True)
        text(xx,yy+256,f"{report[sc]['mesh']['brep_mesh_total_mb']:.2f} MB",22,TEAL)

    draw.rectangle((0,952,2400,1100),fill=INK)
    footer=[("207 attached leaves","ficus petiole bindings"),("χ = 2 per component","OBJ edge MAE ↓42–60%¹"),
            ("0.00% curve & tube","No 2D mask • beats prior on 6/10"),("558.9M leaf pairs","Rigid entity binding at 28°"),
            ("7 compact meshes","Bark-textured manifold stems")]
    for x,(value,desc) in zip(starts,footer):
        text(x,980,value,30,"white",True)
        text(x,1031,desc,21,"#c1dad1")
    text(starts[1],1066,"¹ Rubber tree and cotton rose vs v04.",16,"#c1dad1")
    FINAL.mkdir(parents=True,exist_ok=True)
    plate.save(FINAL / HERO)


if __name__ == "__main__":
    import json
    render(json.loads((OUT/"UNIFIED_ITER2_FUSION_REPORT.json").read_text())["scenes"])
