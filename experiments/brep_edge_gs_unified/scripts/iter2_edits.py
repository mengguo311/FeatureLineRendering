"""Controlled canopy binding ablation and three object-space edit sequences."""
from dataclasses import replace
from time import perf_counter
import cv2
import numpy as np
from brep_unified.schema_and_io import PLANE, SHELL, PATCH, save_gaussian_ply, load_gaussian_ply
from brep_unified.edge_roles import project
from brep_unified.unified_editor import (prepare_branch_rig,bend_branch_and_canopy,
    deform_freeform_curve_and_cutout,deform_revolution_shell,deform_shared_crease,evaluate_seam_integrity)
from brep_unified.stem.articulated_branch_rig import directives
from brep_unified.cross_domain_npr import stylize_brep_cloud_npr
from brep_unified.unified_clamping import audit,certify_ply_constraints
from brep_unified.baselines_and_ablations import intra_leaf_strain,point_bound_leaf_pose
from run_unified_iter2_fusion import OUT,png,render

def camera(v,center,extent,w=384,h=288):
    scale = w/extent
    return replace(v,width=w,height=h,fx=v.fx*scale,fy=v.fy*scale,
                   cx=(w-1)/2+(v.cx-center[0])*scale,cy=(h-1)/2+(v.cy-center[1])*scale)

def blade_camera(cloud,ids,entity,view,w=384,h=288):
    axes = entity.local_axes.copy()
    axes[2] = np.cross(axes[0],axes[1])
    distance = max(np.linalg.norm(view.cam_center-entity.local_origin),1.)
    origin = entity.local_origin-axes[2]*distance
    w2c = np.eye(4)
    w2c[:3,:3],w2c[:3,3] = axes,-axes@origin
    detail = replace(view,w2c=w2c,c2w=np.linalg.inv(w2c),cam_center=origin)
    uv = project(cloud.means[ids],detail)[0]
    lo,hi = np.quantile(uv,[.002,.998],axis=0)
    return camera(detail,(lo+hi)/2,1.18*max(hi[0]-lo[0],(hi[1]-lo[1])*w/h),w,h)


def export(sc,name,c,bundle):
    certify_ply_constraints(c,bundle)
    return load_gaussian_ply(save_gaussian_ply(OUT/'edited_plys'/f'{sc}_{name}.ply',c))

def ablation(sc,c,g,a,rig,v,d):
    commands = directives(rig,28)
    op = bend_branch_and_canopy(c,g,a,commands,rig=rig)
    original = None
    if sc == 'cotton_rose':
        original_split = point_bound_leaf_pose(c,op.cloud,g,a,rig,commands)
        original = dict(knn=intra_leaf_strain(c,original_split,g,a),unified=intra_leaf_strain(c,op.cloud,g,a))
        # Stress the mechanism by selecting the subtree bisecting the most
        # same-entity pairs, using only rest coordinates and source ownership.
        leaves = [a.anchors.indices[a.anchors.entity_id==p.leaf_id] for p in g.petiole_attachments]
        owners = [rig.enter[rig.bind[ids]] for ids in leaves]
        def straddling(edge):
            child = rig.child[edge]
            n = [np.count_nonzero((rig.enter[child]<=k)&(k<rig.end[child])) for k in owners]
            return sum(i*(len(k)-i) for i,k in zip(n,owners))
        edge = max(rig.primary,key=straddling)
        direction = np.diff(rig.nodes[rig.edges[edge]],axis=0)[0]
        axis = np.cross(direction,np.eye(3)[abs(direction).argmin()])
        commands = [(edge,axis/np.linalg.norm(axis),28.)]
        op = bend_branch_and_canopy(c,g,a,commands,rig=rig)
    cold_ms = op.elapsed_ms
    sample_ms = []
    for _ in range(5):
        op = bend_branch_and_canopy(c,g,a,commands,rig=rig)
        sample_ms.append(op.elapsed_ms)
    split = point_bound_leaf_pose(c,op.cloud,g,a,rig,commands)
    unified = intra_leaf_strain(c,op.cloud,g,a)
    knn = intra_leaf_strain(c,split,g,a)
    # Register a lower-foliage detail to entity rows that the two bindings move differently.
    ids = a.anchors.indices[np.isin(a.anchors.entity_id,[p.leaf_id for p in g.petiole_attachments])]
    uv,z = project(op.cloud.means[ids],v)
    weight = np.linalg.norm(op.cloud.means[ids]-split.means[ids],axis=1)
    use=(z>0)&(uv[:,1]>=np.median(uv[:,1]))&(weight>1e-6)&(uv>=0).all(1)&(uv<[v.width,v.height]).all(1)
    if not use.any():
        use=(weight>1e-6)&(z>0)
    _,_,depth=render(op.cloud,v,return_depth=True)
    x,y=uv.round().astype(int).T
    z_front=depth[np.clip(y,0,v.height-1),np.clip(x,0,v.width-1)]
    visible=(z>0)&(x>=0)&(x<v.width)&(y>=0)&(y<v.height)&(abs(z-z_front)<.035*z)
    owner=a.anchors.entity_id[np.isin(a.anchors.entity_id,[p.leaf_id for p in g.petiole_attachments])]
    best=None
    for eid in np.unique(owner):
        mask=(owner==eid)&visible
        if mask.sum()<20:
            continue
        split_fraction=(weight[mask]>1e-4).mean()
        if split_fraction==0:
            continue
        lo,hi=np.quantile(uv[mask],[.015,.985],axis=0)
        center=(lo+hi)/2
        strain=np.std(weight[mask])
        score=strain*np.sqrt(mask.sum())*(1 if center[1]>=np.median(uv[:,1]) else .15)
        if best is None or score>best[0]:
            best=score,eid,center,max(hi[0]-lo[0],(hi[1]-lo[1])*4/3)
    if best is None:
        raise ValueError("No visible moving leaf in the selected view")
    _,detail_entity,center,extent=best
    detail=camera(v,center,max(1.25*extent,.15*v.width))
    leaf_ids=a.anchors.indices[a.anchors.entity_id==detail_entity]
    from iter2_evidence import subset
    for tag,cloud in [('knn',split),('entity',op.cloud)]:
        png(d/(tag+'_detail.png'),render(cloud,detail)[0])
        png(d/(tag+'_full.png'),render(cloud,v)[0])
        png(d/(tag+'_leaf.png'),render(subset(cloud,leaf_ids),detail)[0])
    return dict(default_control=original,commands=commands,knn=knn,unified=unified,pose_latency_ms=float(np.median(sample_ms)),cold_ms=cold_ms,pose_samples_ms=sample_ms,
                fork_gap=op.fork_gap,violations=audit(op.cloud,op.bundle),detail_center=center,detail_entity=detail_entity,detail_extent=extent)

def edit_evidence(sc,b,g,a,c,d):
    v = b.eval_views[0]
    result = {}
    center = [v.cx,v.cy]
    extent = v.width
    if b.stem_graph:
        rig = prepare_branch_rig(c,g,a)
        result['bend'] = ablation(sc,c,g,a,rig,v,d)
        if sc=='cotton_rose':
            return result
        def pose(t):
            return bend_branch_and_canopy(c,g,a,angle=(25 if sc=='ficus' else 28)*t,rig=rig)
        if sc=='ficus':
            peak = pose(1)
            def rank(e):
                ids = e.gaussian_indices
                movement = np.linalg.norm(peak.cloud.means[ids]-c.means[ids],axis=1).mean()
                if movement<.005 or len(ids)<100:
                    return 0.
                from iter2_evidence import subset
                view = blade_camera(c,ids,e,b.train_views[0],120,120)
                _,alpha = render(subset(c,ids),view)
                contours,_ = cv2.findContours((alpha>.6).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    return 0.
                dominant = max(contours,key=cv2.contourArea)
                area = cv2.contourArea(dominant)
                solidity = area/max(cv2.contourArea(cv2.convexHull(dominant)),1)
                return movement*np.sqrt(len(ids))*solidity**5*area/sum(max(cv2.contourArea(ct),1) for ct in contours)
            leaf = max((e for e in g.entities if e.archetype==PATCH),key=rank)
            uv = (c.means[leaf.gaussian_indices]-leaf.local_origin)@leaf.local_axes[:2].T
            centers = [np.median(uv[abs(uv[:,0]-u)<=np.quantile(abs(uv[:,0]-u),.2)],axis=0)
                       for u in np.quantile(uv[:,0],[.32,.68])]
            radius = .16*np.ptp(np.quantile(uv,[.05,.95],axis=0),axis=0).min()
            def apply(t):
                op = pose(t)
                if t>0:
                    op = deform_freeform_curve_and_cutout(op.cloud,op.graph,op.bundle,leaf.entity_id,
                        sdf=lambda x: np.minimum.reduce([np.linalg.norm(x-pt,axis=1) for pt in centers])-radius*t)
                return op
            result['leaf_id'] = leaf.entity_id
        else:
            apply = pose
        style = 'watercolor_botanical_studio'
    elif sc=='drums':
        shell = max((e for e in g.entities if e.archetype==SHELL),key=lambda e:len(e.gaussian_indices))
        def apply(t):
            return deform_revolution_shell(c,g,a,shell.entity_id,1+.3*t,tilt_deg=20*t)
        style = 'impasto_oil_tangential'
        center = project(c.means[shell.gaussian_indices],v)[0].mean(0)
        extent = .70*v.width
        result['shell_id']=shell.entity_id
    else:
        candidates = [s for s in g.shared_creases if all(g.entities[i].archetype==PLANE for i in (s.entity_a,s.entity_b))]
        train = b.train_views[0]
        def rank(s):
            uv,z = project(s.polyline_3d,train)
            x,y = uv.round().astype(int).T
            seen = (x>=0)&(x<train.width)&(y>=0)&(y<train.height)&(z>0)
            if not seen.any():
                return 0
            return s.length_world*(abs(z[seen]-train.front_depth[y[seen],x[seen]])<.03*z[seen]).mean()
        seam = max(candidates,key=rank)
        shift = -train.c2w[:3,1]*.18*seam.length_world
        def apply(t):
            return deform_shared_crease(c,g,a,seam.crease_id,lambda x:np.broadcast_to(t*shift,x.shape))
        style = 'architectural_ink_wash'
        uv,z = project(seam.polyline_3d,v)
        center = uv.mean(0)
        extent = max(.33*v.width,np.ptp(uv,axis=0).max()*2.2)
        result['crease_id']=seam.crease_id
    op = apply(1)
    start = perf_counter()
    op = apply(1)
    result.update(peak_latency_ms=1000*(perf_counter()-start),removed_rows=op.removed_rows)
    if sc=='ficus':
        fg = c.opacities>.03
        uv = np.vstack([project(cloud.means[fg],v)[0] for cloud in (c,op.cloud)])
        lo,hi=np.quantile(uv,[.001,.999],axis=0)
        center,extent=(lo+hi)/2,1.12*max(hi[0]-lo[0],(hi[1]-lo[1])*4/3)
    display = camera(v,center,extent)
    if sc=='scan24':
        ids = a.anchors.indices[np.isin(a.anchors.entity_id,[seam.entity_a,seam.entity_b])]
        result['pair']=evaluate_seam_integrity(op,c,b.eval_views,ids)
    if sc=='ficus':
        ids = np.concatenate([e.gaussian_indices for e in g.entities if e.archetype==SHELL])
        result['shell_max_motion']=np.linalg.norm(op.cloud.means[ids]-c.means[ids],axis=1).max()
        from iter2_evidence import subset
        blade_ids = a.anchors.indices[a.anchors.entity_id==leaf.entity_id]
        for name,cloud,entity in [('rest',c,leaf),('peak',op.cloud,op.graph.entities[leaf.entity_id])]:
            camera_leaf = blade_camera(cloud,blade_ids,entity,v)
            png(d/('blade_cut_'+name+'.png'),render(subset(cloud,blade_ids),camera_leaf)[0])
    op.cloud = export(sc,'pose',op.cloud,op.bundle)
    result['post_pose_violations']=audit(op.cloud,op.bundle)
    png(d/'edit_rest.png',render(c,display)[0])
    png(d/'edit_peak.png',render(op.cloud,display)[0])
    if sc!='rubber_tree':
        npr = stylize_brep_cloud_npr(op.cloud,op.graph,op.bundle,style,view=None)
        npr = export(sc,'npr',npr,op.bundle)
        png(d/'edit_npr.png',render(npr,display)[0])
        result.update(style=style,voxel_resolution=96,npr_violations=audit(npr,op.bundle))
    for i in range(13):
        t=(1-np.cos(i*np.pi/12))/2
        frame_pose = None if i==0 else op if i==12 else apply(t)
        cloud = c if frame_pose is None else frame_pose.cloud
        if sc=='ficus':
            entity = leaf if frame_pose is None else frame_pose.graph.entities[leaf.entity_id]
            view = blade_camera(cloud,blade_ids,entity,v,112,84)
            png(d/f'blade_frame_{i:02}.png',render(subset(cloud,blade_ids),view)[0])
        png(d/f'frame_{i:02}.png',render(cloud,display)[0])
    return result
