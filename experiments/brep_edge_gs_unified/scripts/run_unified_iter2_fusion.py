"""Reproduce the ten-scene fusion experiment using workspace-local checkpoints."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from brep_unified import (BRepConfig, perceive_brep_entities, disentangle_object_space_edges,
                          save_brep_graph, load_brep_graph, save_gaussian_ply, load_gaussian_ply)
from brep_unified.scene_loader import load_scene_bundle, render_gaussian_cloud_gpu as render
from brep_unified.schema_and_io import ROOT, require_camera_split
from brep_unified.unified_clamping import (ClampConfig, build_clamped_edge_anchored_cloud,
    refine_clamped_cloud_gpu, audit, spread, image_ssim, save_anchor_bundle, load_anchor_bundle)

SCENES = 'ficus cotton_rose rubber_tree brassica scan24 drums chair scan65 bonsai flowers'.split()
OUT = ROOT / 'outputs/iter2'
CACHE = ROOT / '.cache/iter2'

def dump(path, record):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, default=convert, allow_nan=False))
    tmp.replace(path)

def png(path, rgb):
    Image.fromarray((np.clip(rgb, 0, 1)*255).round().astype('uint8')).save(path)

def quality(rgb, reference):
    tensor = lambda x: torch.as_tensor(x, device='cuda').permute(2,0,1).float()
    mse = float(np.mean((rgb.astype(float)-reference)**2))
    return dict(psnr=-10*np.log10(max(mse, 1e-16)), ssim=float(image_ssim(tensor(rgb),tensor(reference))), mse=mse)

def perceive(b, base):
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(b.cloud,b.v05_network,b.train_views,cfg)
    g = perceive_brep_entities(b.cloud,curves,b.v05_network,b.train_views,cfg,b.stem_graph)
    save_brep_graph(base.with_suffix('.graph.npz'),g)
    return g

def stage(sc, phase):
    d = OUT/'evidence'/sc
    d.mkdir(parents=True, exist_ok=True)
    (OUT/'records').mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    base = CACHE/sc
    ply = OUT/'clamped_plys'/f'{sc}_unified_clamped.ply'
    b = load_scene_bundle(sc, 3, 10000, original_train_rgb=True)
    require_camera_split(b.train_views,'train')
    require_camera_split(b.eval_views,'eval')
    print(sc, phase, len(b.cloud.means),flush=True)
    if phase == 'core':
        g = perceive(b, base)
        curves = g.curves
        config = ClampConfig()
        c,a,m = build_clamped_edge_anchored_cloud(b.cloud,g,config)
        save_anchor_bundle(base.with_suffix('.anchors.npz'),a)
        training = load_scene_bundle(sc, 10000, 0, original_train_rgb=True).train_views
        c,loss = refine_clamped_cloud_gpu(c,a,training,config,
                                            has_silhouette=bool(b.train_views[0].bg_val and (b.train_views[0].alpha < .5).any()))
        save_gaussian_ply(ply,c)
        c = load_gaussian_ply(ply)
        metrics = {}
        for label,mask in [('surface_curve',a.anchors.curve_anchored_mask),('stem_tube',a.anchors.radial_mask)]:
            if mask is None:
                mask = np.zeros(len(a.anchors.indices),bool)
            excess = spread(c,a.anchors.indices[mask],a.anchors.inward_normal_3d[mask])-a.kappa*a.anchors.d_perp[mask] if mask.any() else np.array([])
            count = int(np.sum(excess > 1e-7))
            metrics[label] = dict(rows=int(mask.sum()),violations=count,pct=100*count/max(1,mask.sum()))
        views = {}
        for i,v in enumerate(b.eval_views):
            raw,clamp = render(b.cloud,v)[0],render(c,v)[0]
            views[v.view_name] = {'raw':quality(raw,v.rgb),'clamped':quality(clamp,v.rgb)}
            if i == 0:
                for tag,img in [('ref',v.rgb),('raw',raw),('clamp',clamp)]:
                    png(d/(tag+'.png'),img)
        record = dict(scene=sc,source_ply=str(b.source_ply),reference=b.reference_source,train=[v.view_name for v in b.train_views],
                      refinement_train=[v.view_name for v in training],
                      entities=Counter(e.archetype for e in g.entities),roles=Counter(p.physical_role for p in curves),
                      creases=len(g.shared_creases),attachments=len(g.petiole_attachments),clamping=m,
                      refinement_loss=loss,reload_audit=audit(c,a),constraints=metrics,views=views)
    elif phase == 'verify':
        from hashlib import sha256
        from brep_unified.schema_and_io import cloud_rows,cloud_from_rows
        import trimesh
        import igl
        c = load_gaussian_ply(ply)
        a = load_anchor_bundle(base.with_suffix('.anchors.npz'))
        g = load_brep_graph(base.with_suffix('.graph.npz'))
        anchors = a.anchors
        frozen = np.setdiff1d(np.arange(len(b.cloud.means)),anchors.indices[anchors.clamped | anchors.halo])
        expected = cloud_from_rows(cloud_rows(b.cloud))
        record = dict(ply_sha256=sha256(ply.read_bytes()).hexdigest(),frozen_rows=len(frozen),
                      frozen_max_abs_diff={k:float(np.abs(v[frozen]-getattr(c,k)[frozen]).max(initial=0))
                                           for k,v in vars(expected).items()})
        record['strict_violations']={}
        for label,mask in [('curve',anchors.curve_anchored_mask),('tube',anchors.radial_mask)]:
            if mask is None or not mask.any():
                record['strict_violations'][label]=None
                continue
            excess=spread(c,anchors.indices[mask],anchors.inward_normal_3d[mask])-a.kappa*anchors.d_perp[mask]
            record['strict_violations'][label]=dict(rows=int(mask.sum()),violations=int((excess>0).sum()),maximum_excess=excess.max())
        obj=OUT/'brep_meshes'/sc/'scene.obj'
        if obj.is_file():
            mesh=trimesh.load(obj,force='mesh',process=False)
            active=b.cloud.opacities>=BRepConfig().active_opacity_min
            for e in g.entities:
                active[e.gaussian_indices]=True
            dist=np.sqrt(igl.point_mesh_squared_distance(b.cloud.means[active].astype(float),mesh.vertices,mesh.faces)[0])
            diagonal=np.linalg.norm(np.ptp(b.cloud.means,axis=0))
            record['all_active_distance']=dict(rows=len(dist),mean_pct=100*dist.mean()/diagonal,
                                               p90_pct=100*np.percentile(dist,90)/diagonal)
    elif phase == 'compare':
        from brep_unified.schema_and_io import STEM_ROOT
        candidates = {
            'surface':ROOT.parent/'brep_edge_gs_v01/outputs/iter2'/f'{sc}_brep_clamped.ply',
            'stem':STEM_ROOT/'outputs/iter3/clamped_plys'/f'{sc}_rest.ply',
        }
        record = {}
        for line,path in candidates.items():
            if path.is_file():
                prior = load_gaussian_ply(path)
                scores = [quality(render(prior,v)[0],v.rgb) for v in b.eval_views]
                record[line] = dict(source=str(path),**{k:np.mean([m[k] for m in scores]) for k in ('psnr','ssim')})
    else:
        from iter2_evidence import measure
        g = load_brep_graph(base.with_suffix('.graph.npz'))
        a = load_anchor_bundle(base.with_suffix('.anchors.npz'))
        record = measure(phase,sc,b,g,a,load_gaussian_ply(ply),ply,d)
    dump(OUT/'records'/f'{sc}_{phase}.json', record)
    print(sc,phase,'done',flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase',choices=['core','mesh','optical','edit','compare','verify','figures'])
    p.add_argument('scenes',nargs='*',choices=None)
    args = p.parse_args()
    for phase in [args.phase] if args.phase else ['core','mesh','optical','edit','compare','verify','figures']:
        if phase == 'figures':
            from iter2_figures import assemble
            assemble()
            continue
        selected = {'core':SCENES,'compare':SCENES,'verify':SCENES,'mesh':SCENES[:7],'optical':SCENES[:4],'edit':[SCENES[i] for i in (0,1,2,4,5)]}[phase]
        for sc in args.scenes or selected:
            if sc in selected:
                stage(sc,phase)
