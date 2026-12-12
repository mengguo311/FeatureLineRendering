"""Measurements from round-tripped clouds and meshes."""
from dataclasses import replace
import cv2
import numpy as np
from PIL import Image
from brep_unified.schema_and_io import STEM, PATCH, SHELL, ROOT, save_gaussian_ply, load_gaussian_ply
from brep_unified.scene_loader import render_gaussian_cloud_gpu as render
from brep_unified.edge_roles import project
from brep_unified.compact_brep_exporter import export_compact_brep, rasterize
from brep_unified.stem.geometry import topology
from run_unified_iter2_fusion import OUT, png

def mesh_evidence(sc,b,g,a,c,ply,d):
    path = OUT/'brep_meshes'/sc/'scene.obj'
    bake_cloud = c
    training = b.train_views
    if sc == "chair":
        from brep_unified.scene_loader import load_scene_bundle
        training = load_scene_bundle(sc, 10000, 0).train_views
        bake_cloud = b.cloud
    observations = [] if b.stem_graph else [
        (view,*render(bake_cloud,view,custom_rgb=bake_cloud.rgb_dc,return_depth=True)) for view in training]
    mesh,atlas,m = export_compact_brep(g,bake_cloud,path,b.source_ply,ply,observations=observations, all_chart_sides=(sc == "chair"),
                                      byte_budget=3_000_000 if sc == "chair" else 4_500_000)
    view = b.eval_views[0]
    border = np.concatenate([view.rgb[0], view.rgb[-1], view.rgb[:, 0], view.rgb[:, -1]])
    background = 1.0 if (border.min(1) > 0.94).mean() > 0.20 else view.bg_val
    rgb,wire,z = rasterize(mesh,atlas,view,background)
    m.update(bake_views=[obs[0].view_name for obs in observations], preview_background=background)
    paths = [s.polyline_3d for s in g.shared_creases]
    ink = visible_trims(paths,view,z)
    wire[cv2.dilate(ink,np.ones((2,2),'uint8')).astype(bool)] = [182,24,64]
    Image.fromarray(rgb).save(d/'mesh.png')
    Image.fromarray(wire).save(d/'wire.png')
    if b.stem_graph:
        verts,faces,group = [],[],None
        for line in path.read_text().splitlines():
            tokens = line.split()
            if tokens[0]=='v':
                verts.append(tokens[1:])
            elif tokens[0]=='g':
                group=tokens[1]
            elif tokens[0]=='f' and group=='branching_stem':
                faces.append([int(v.split('/')[0])-1 for v in tokens[1:]])
        ids,f = np.unique(faces,return_inverse=True)
        xyz,f = np.array(verts,float)[ids],f.reshape(-1,3)
        stem = b.stem_graph
        np.testing.assert_array_equal(xyz,stem.source_points(stem.mesh_metadata['vertices']))
        np.testing.assert_array_equal(f,stem.mesh_metadata['triangles'])
        m['reloaded_topology'] = topology(xyz,f)
        m['crossing_audit_verified_by_exact_geometry_identity'] = True
    return m

def measure(phase,sc,b,g,a,c,ply,d):
    if phase=='mesh':
        return mesh_evidence(sc,b,g,a,c,ply,d)
    if phase=='optical':
        return optical(sc,b,g,a,c,d)
    from iter2_edits import edit_evidence
    return edit_evidence(sc,b,g,a,c,d)

def gradient(rgb):
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gy, gx = np.gradient(lum)
    return np.hypot(gx, gy)


def visible_trims(paths, view, depth):
    mask = np.zeros((view.height, view.width), np.uint8)
    for path in paths:
        uv, z = project(path, view)
        lo, hi = np.minimum(uv[:-1], uv[1:]), np.maximum(uv[:-1], uv[1:])
        keep = (
            (hi >= 0).all(1) & (lo < [view.width, view.height]).all(1) & (z[:-1] > 0.01) & (z[1:] > 0.01)
        )
        a, b = uv[:-1][keep], uv[1:][keep]
        if not len(a):
            continue
        k = np.clip(np.ceil(np.linalg.norm(b - a, axis=1)), 1, 4096).astype(int) + 1
        idx = np.repeat(np.arange(len(k)), k)
        t = (np.arange(len(idx)) - np.repeat(np.cumsum(k) - k, k)) / (k[idx] - 1)
        xy = np.rint(a[idx] + t[:, None] * (b - a)[idx]).astype(int)
        zz = 1 / ((1 - t) / z[:-1][keep][idx] + t / z[1:][keep][idx])
        on = (xy >= 0).all(1) & (xy < [view.width, view.height]).all(1)
        x, y = xy[on].T
        hit = abs(zz[on] - depth[y, x]) < 0.035 * zz[on]
        mask[y[hit], x[hit]] = 1
    return mask


def optical_camera(view, x, y):
    return replace(
        view,
        width=512,
        height=512,
        fx=view.fx * 8,
        fy=view.fy * 8,
        cx=255.5 + 8 * (view.cx - x),
        cy=255.5 + 8 * (view.cy - y),
    )


def gap_mask(raw_alpha, clamped_alpha):
    core = cv2.erode(np.uint8(raw_alpha > 0.95), np.ones((5, 5), np.uint8))
    return core & (clamped_alpha < 0.15)


def zoom_metrics(pair, silhouette, trim):
    raw, alpha = pair[0]
    # Identical sampling band and profiles for both columns, located from baseline.
    lum = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
    band = cv2.dilate(trim, np.ones((17, 17), "uint8")).astype(bool)
    if not band.any():
        raise ValueError("Empty physical-boundary band")
    field = alpha if silhouette and (alpha[band] < 0.5).any() and (alpha[band] > 0.5).any() else lum
    gy, gx = np.gradient(cv2.GaussianBlur(field, (0, 0), 1.2))
    mag = np.hypot(gx, gy)
    ridge = (mag >= cv2.dilate(mag, np.ones((5, 5), "uint8")) - 1e-8) & (
        mag > max(0.003, np.quantile(mag, 0.8))
    )
    ridge &= band
    ys, xs = np.where(ridge)
    sel = (xs >= 18) & (xs < 494) & (ys >= 18) & (ys < 494)
    xs, ys = xs[sel], ys[sel]
    offset = np.arange(-16, 16.01, 0.25, dtype="f")
    px = (xs[:, None] + offset * gx[ys, xs, None] / mag[ys, xs, None]).astype("f")
    py = (ys[:, None] + offset * gy[ys, xs, None] / mag[ys, xs, None]).astype("f")
    profiles = []
    for rgb, a in pair:
        img = a if field is alpha else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        profiles.append(cv2.remap(img, px, py, cv2.INTER_LINEAR) if len(px) else np.empty_like(px))
    # Measure central increasing transitions using common baseline end levels.
    lo, hi = profiles[0][:, :8].mean(1), profiles[0][:, -8:].mean(1)
    valid = hi - lo > 0.08
    widths = []
    for p in profiles:
        near = (p - lo[:, None]) / np.maximum(hi - lo, 1e-8)[:, None]

        def crossing(level):
            hit = (near[:, :-1] < level) & (near[:, 1:] >= level)
            j = np.argmin(np.where(hit, abs(offset[:-1]), 999), axis=1)
            row = np.arange(len(j))
            return np.where(
                hit.any(1),
                offset[j]
                + 0.25 * (level - near[row, j]) / np.maximum(near[row, j + 1] - near[row, j], 1e-12),
                np.nan,
            )

        widths.append(crossing(0.9) - crossing(0.1))
    valid &= np.isfinite(widths).all(axis=0) & (np.min(widths, axis=0) > 0)
    result = []
    for (rgb, a), width in zip(pair, widths):
        result.append(
            dict(
                superzoom8x_edge_grad_p90=float(np.percentile(gradient(rgb)[band], 90)),
                soft_alpha_halo_fraction=(float(np.mean((a[band] > 0.05) & (a[band] < 0.85)))),
                w_10_90_px=float(np.median(width[valid])) if valid.any() else None,
                profile_signal="alpha" if field is alpha else "luminance",
                paired_profiles=int(valid.sum()),
                boundary_band_pixels=int(band.sum()),
            )
        )
    return result


def subset(cloud,ids):
    return replace(cloud,**{k:v[ids] for k,v in vars(cloud).items()})

def target_boundary(target,view,depth):
    _,alpha,z = render(target,view,return_depth=True)
    silhouette = np.uint8(alpha > .5)
    edge = cv2.morphologyEx(silhouette,cv2.MORPH_GRADIENT,np.ones((3,3),'uint8'))
    return edge * ((z>0) & (abs(z-depth)<.025*z))

def optical_targets(cloud, g, view, *, crown_up=None):
    """Choose distinct visible bark and blade crops using the raw render only."""
    raw,alpha,depth = render(cloud,view,return_depth=True)
    scores = cv2.GaussianBlur(gradient(raw)+np.hypot(*np.gradient(alpha)),(0,0),1.5)
    result = {}
    for tag,kind in [('bark',STEM),('blade',PATCH)]:
        best = None
        for e in sorted((e for e in g.entities if e.archetype==kind),
                        key=lambda e:len(e.gaussian_indices),reverse=True)[:24]:
            target = subset(cloud,e.gaussian_indices)
            edge = target_boundary(target,view,depth)
            edge[:12] = edge[-12:] = edge[:,:12] = edge[:,-12:] = 0
            ys,xs = np.where(edge)
            if tag=='blade':
                if crown_up is not None:
                    # Locate the visible raw surface in the canonical growth frame.
                    rays = np.column_stack(((xs-view.cx)/view.fx, (ys-view.cy)/view.fy, np.ones(len(xs))))
                    height = view.cam_center @ crown_up + depth[ys,xs]*(rays @ (view.w2c[:3,:3] @ crown_up))
                    crown = height >= np.quantile(cloud.means[cloud.opacities>.03] @ crown_up, .70)
                    ys,xs = ys[crown],xs[crown]
                bx,by=result['bark']['center']
                distinct=(abs(xs-bx)>=64)|(abs(ys-by)>=64)
                ys,xs=ys[distinct],xs[distinct]
            if not len(xs):
                continue
            rank = scores[ys,xs]*np.log1p(len(xs))
            i = rank.argmax()
            if best is None or rank[i]>best[0]:
                best = rank[i],xs[i],ys[i],e.entity_id
        if best is None:
            raise ValueError('No visible '+tag+' contour')
        _,x,y,eid = best
        result[tag] = dict(entity=eid,center=[int(x),int(y)],view=view.view_name)
    return result


def optical(sc,b,g,a,c,d):
    view = b.eval_views[0]
    result = optical_targets(b.cloud, g, view)
    for tag, spec in result.items():
        x,y = spec["center"]
        eid = spec["entity"]
        target = subset(b.cloud,g.entities[eid].gaussian_indices)
        camera = optical_camera(view,x,y)
        raw8,alpha8,depth8 = render(b.cloud,camera,return_depth=True)
        pair = [(raw8,alpha8),render(c,camera)]
        trim = target_boundary(target,camera,depth8)
        values = zoom_metrics(pair, True, trim)
        for label,(rgb,_) in zip(('raw','clamped'),pair):
            png(d/(tag+'_'+label+'.png'),rgb)
        result[tag] = dict(entity=eid,center=[x,y],view=view.view_name,raw=values[0],clamped=values[1],
                           transparent_core_gaps=int(gap_mask(alpha8,pair[1][1]).sum()))
    return result
