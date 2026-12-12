"""Compose figures from stored vanilla renders and textured-mesh rasterizations."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image,ImageDraw,ImageFont
from run_unified_iter2_fusion import OUT, SCENES, dump

ORDER='scan24 drums chair scan65 ficus cotton_rose rubber_tree brassica bonsai flowers'.split()
PLANTS=SCENES[:4]
MESHES='scan24 drums chair ficus cotton_rose rubber_tree brassica'.split()
def label(sc):
    return sc.replace('_',' ')
def panel(ax,sc,key):
    ax.imshow(Image.open(OUT/'evidence'/sc/(key+'.png')),interpolation='antialiased')
    ax.set(xticks=[],yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.18,facecolor='white')
    plt.close(fig)

def optical(report):
    fig=plt.figure(figsize=(12,11))
    grid=fig.add_gridspec(4,5,width_ratios=[1,1,1,1,1.7],wspace=.1,hspace=.18)
    for i,sc in enumerate(PLANTS):
        for j,key in enumerate(['bark_raw','bark_clamped','blade_raw','blade_clamped']):
            ax=fig.add_subplot(grid[i,j]);panel(ax,sc,key)
            if j==0: ax.set_ylabel(label(sc),fontsize=12,weight='bold')
            if i==0: ax.set_title(['Bark · raw','Bark · unified','Blade · raw','Blade · unified'][j])
    ax=fig.add_subplot(grid[:2,4])
    y=np.arange(10)
    for n,tag,color in [(0,'raw','#8e9bad'),(1,'clamped','#147d70')]:
        val=[report[s]['quality'][tag]['psnr'] for s in ORDER]
        ax.barh(y+.32*n,val,height=.32,label=tag,color=color)
    ax.set(yticks=y+.16,yticklabels=list(map(label,ORDER)),xlabel='Held-out PSNR (dB)')
    ax.yaxis.tick_right()
    ax.invert_yaxis(); ax.legend(frameon=False,fontsize=8)
    ax=fig.add_subplot(grid[2:,4])
    ax.set_axis_off()
    data=[[label(s),*[('—' if r['rows']==0 else f"{r['pct']:.2f}%") for r in report[s]['core']['constraints'].values()]] for s in ORDER]
    table=ax.table(cellText=data,colLabels=['Scene','Curve','Tube'],loc='center',cellLoc='left')
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1.12,1.55)
    for (r,c),cell in table.get_celld().items():
        cell.set_linewidth(.3); cell.set_edgecolor('#b8c4c1')
        if r==0: cell.set_facecolor('#dcece7')
    ax.text(.5,.91,'Reloaded bound violations',ha='center',transform=ax.transAxes,fontsize=12)
    fig.suptitle('Joint stem and leaf constraints at 8× optical magnification',fontsize=19,y=.95,weight='bold')
    save(fig,'iter2_joint_stem_leaf_8x_clamping')

def edits(report):
    fig,axes=plt.subplots(4,3,figsize=(12,12),layout='constrained')
    for i,s in enumerate(['rubber_tree','cotton_rose']):
        for ax,k,title in zip(axes[i],['entity_full','knn_detail','entity_detail'],['28° whole-entity pose','Point-kNN · detail','Entity binding · same detail']):
            panel(ax,s,k);ax.set_title(title,fontsize=12)
        axes[i,0].set_ylabel(label(s),weight='bold')
        for j,tag in [(1,'knn'),(2,'unified')]:
            r=report[s]['edit']['bend'][tag]
            inset=axes[i,j].inset_axes([.65,0,.35,.36])
            panel(inset,s,['knn_leaf','entity_leaf'][j-1]);inset.set_title('Selected entity',fontsize=7)
            axes[i,j].set_xlabel(f"Pair-distance RMSE  {r['intra_leaf_strain_rmse']:.6f}")
    for i,s in enumerate(['ficus','scan24'],2):
        for j,(key,title) in enumerate(zip(['edit_rest','edit_peak','edit_npr'],
                ['Rest','25° bend + leaf cutout' if i==2 else 'Coupled facade lift','Voxel watercolor' if i==2 else 'Voxel ink-wash'])):
            ax=axes[i,j];panel(ax,s,key);ax.set_title(title,fontsize=12)
            if i==2 and j<2:
                inset=ax.inset_axes([.64,0,.36,.34]);panel(inset,s,'blade_cut_'+['rest','peak'][j])
                inset.set_title('Selected blade',fontsize=8)
        axes[i,0].set_ylabel(label(s),weight='bold')
    fig.suptitle('Leaf binding under articulation and composable object-space edits',fontsize=18,weight='bold')
    save(fig,'iter2_entity_vs_knn_bending_and_composable_edit')

def meshes(report):
    fig,axes=plt.subplots(7,4,figsize=(10,16),layout='constrained')
    for i,s in enumerate(MESHES):
        for j,key in enumerate(['ref','clamp','mesh','wire']):
            ax=axes[i,j];panel(ax,s,key)
            if i==0: ax.set_title(['Reference RGB','Clamped SH3','Textured B-Rep','Topology'][j],fontsize=12)
            if j==0: ax.set_ylabel(label(s),weight='bold')
            if j==2:
                r=report[s]['mesh'];ax.set_xlabel(f"{r['brep_mesh_total_mb']:.3f} MB   ·   {r['compression_ratio']:.1f}×")
    fig.suptitle('Compact textured meshes across seven scenes',fontsize=18,weight='bold')
    fig.legend(handles=[Patch(color=color,label=name) for name,color in zip(
        ['Planar','Shell','Stem','Freeform','Residual','Crease'],['#388cc7','#d78227','#0c9a4e','#24999f','#657489','#b61840'])],
        loc='outside lower center',ncols=6,frameon=False)
    save(fig,'iter2_7scene_5archetype_compact_meshes')

def gif():
    scenes=['scan24','drums','ficus','rubber_tree']
    titles=['scan24   /   Coupled facade lift','drums   /   Cymbal flare and tilt',
            'ficus   /   Branch bend and cutout','rubber tree   /   Entity-bound bend']
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    frames=[]
    for i in list(range(13))+list(range(11,0,-1)):
        canvas=Image.new('RGB',(768,632),'#16232a')
        draw=ImageDraw.Draw(canvas)
        for j,(s,title) in enumerate(zip(scenes,titles)):
            x,y=384*(j%2),316*(j//2)
            canvas.paste(Image.open(OUT/'evidence'/s/f'frame_{i:02}.png'),(x,y+28))
            if s=='ficus':
                canvas.paste(Image.open(OUT/'evidence'/s/f'blade_frame_{i:02}.png'),(x+272,y+232))
            draw.text((x+11,y+5),title,font=font,fill='white')
        frames.append(canvas.quantize(256,dither=Image.Dither.NONE))
    dest=OUT/'iter2_unified_composable_showcase.gif'
    frames[0].save(dest,save_all=True,append_images=frames[1:],duration=90,loop=0,disposal=1)
    with Image.open(dest) as animation:
        assert animation.n_frames==24 and animation.info['loop']==0
        for i in (0,6,12,18):
            animation.seek(i); animation.convert('RGB').save(OUT/'evidence'/f'gif_keyframe_{i}.png')
    assert dest.stat().st_size<6_000_000
    return dict(frames=24,frame_ms=90,bytes=dest.stat().st_size)

def assemble():
    report={}
    for sc in ORDER:
        row={}
        for phase in ['core','mesh','optical','edit','compare','verify']:
            path=OUT/'records'/f'{sc}_{phase}.json'
            if path.exists():row[phase]=json.loads(path.read_text())
        views=row['core']['views']
        row['quality']={k:{metric:np.mean([v[k][metric] for v in views.values()]) for metric in ['psnr','ssim']} for k in ['raw','clamped']}
        report[sc]=row
    optical(report);edits(report);meshes(report)
    animation=gif()
    dump(OUT/'UNIFIED_ITER2_FUSION_REPORT.json',dict(scenes=report,gif=animation))
    tables(report,animation)

def tables(report,gif_stats):
    cols=['PLANAR_TRIMMED_PATCH','REVOLUTION_OR_SWEPT_SHELL','BRANCHING_STEM_GRAPH',
          'FREEFORM_CURVE_PATCH','VOLUMETRIC_RESIDUAL_CLUSTER']
    lines=['# Unified fusion measurements','',
           'Perception used three training views per scene and the published bridged forest where available. '
           'Refinement used the registered training roster for 60 optimizer steps. RGB scores are per-view means across the entire held-out roster. '
           'The prior column uses the best available single-line PLY rendered under the same loader, cameras, and references.','',
           '| Scene | Plane / shell / stem / patch / residual | Petioles / creases | Refine / eval views | PSNR raw → unified | Prior dB | SSIM raw → unified | Curve / tube violations |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for sc,r in report.items():
        core,q=r['core'],r['quality']
        counts='/'.join(str(core['entities'].get(k,0)) for k in cols)
        strict=r['verify']['strict_violations']
        rates=' · '.join('—' if x is None else f"{x['violations']}/{x['rows']}" for x in strict.values())
        prior=max(v['psnr'] for v in r['compare'].values())
        lines.append(f"| {sc} | {counts} | {core['attachments']} / {core['creases']} | {len(core['refinement_train'])} / {len(core['views'])} | {q['raw']['psnr']:.2f} → {q['clamped']['psnr']:.2f} | {prior:.2f} | {q['raw']['ssim']:.5f} → {q['clamped']['ssim']:.5f} | {rates} |")
    lines+=['','The reference is original held-out RGB for the two scans, drums, chair and ficus. '
            'Cotton rose and rubber tree use held-out orbit RGB. Brassica, bonsai and flowers use canonical source-model reference renders.','',
            '## Optical 8× edge measurements','',
            'Each pair uses the same full-scene optical camera and baseline-selected visible target boundary. '
            'Halo is the fraction of band pixels with alpha between 0.05 and 0.85. '
            'Core gaps count alpha below 0.15 inside the eroded raw opaque core.','',
            '| Scene | Target | Gradient P90 raw → unified | Width in px raw → unified | Halo % raw → unified | Paired profiles | Core gaps |',
            '|---|---|---:|---:|---:|---:|---:|']
    for sc in PLANTS:
        for tag,r in report[sc]['optical'].items():
            cells=[]
            for k,scale,fmt in [('superzoom8x_edge_grad_p90',1,'.5f'),('w_10_90_px',1,'.2f'),('soft_alpha_halo_fraction',100,'.2f')]:
                cells.append(' → '.join(format(r[phase][k]*scale,fmt) for phase in ['raw','clamped']))
            lines.append('| '+' | '.join([sc,tag,*cells,str(r['raw']['paired_profiles']),str(r['transparent_core_gaps'])])+' |')
    lines+=['','## Branch bending at 28°','',
            '| Scene | Within-entity pairs | kNN RMSE / max | Entity RMSE / max | Fork gap | Violations | Pose ms |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for sc in PLANTS[:3]:
        r=report[sc]['edit']['bend']
        def strain(which):
            v=r[which]
            return f"{v['intra_leaf_strain_rmse']:.3g} / {v['intra_leaf_max_split']:.3g}"
        lines.append(f"| {sc} | {r['knn']['pairs']:,} | {strain('knn')} | {strain('unified')} | {r['fork_gap']:.5f} | {r['violations']} | {r['pose_latency_ms']:.1f} |")
    lines+=['','Distances use source units. The timed pose starts from a prepared rig. '
            'Cotton rose uses the branch that bisects the most within-entity pairs in rest geometry. Its default-command control is included in JSON.','',
            '## Compact mesh round trips','',
            '| Scene | Package bytes | Raw bytes / package | Active coverage % | All-active mean / P90 (% diagonal) | Stem components at χ=2 | Crossing faces % |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for sc in MESHES:
        r=report[sc]['mesh'];m=report[sc]['verify']['all_active_distance']
        stem=r.get('reloaded_topology'); crossing=r['stem_audits']
        lines.append(f"| {sc} | {sum(r['bytes'].values()):,} | {r['compression_ratio']:.3f}× | {r['surface_gaussian_coverage_pct']:.3f} | {m['mean_pct']:.4f} / {m['p90_pct']:.4f} | {stem['euler_characteristics'].count(2) if stem else '—'} | {format(100*crossing[0]['audit']['affected_face_fraction'],'.5f') if crossing else '—'} |")
    lines+=['','Each OBJ reloaded with its MTL and diffuse atlas. Stem triangles and source-space vertices match the verified upstream manifold mesh exactly. '
            'Coverage counts active source Gaussians represented by a meshed entity. '
            'Point distances use an exact nearest-triangle query over every active source mean.','',
            '## Composable edits','',
            '| Scene | Geometry | NPR | Reloaded pose / NPR violations |','|---|---|---|---:|']
    desc={'ficus':'25° bend, stationary shells, two blade holes','scan24':'Coupled shared-crease facade lift','drums':'1.30× cymbal flare and 20° tilt'}
    for sc,geometry in desc.items():
        e=report[sc]['edit']
        lines.append(f"| {sc} | {geometry} | {e['style'].replace('_',' ')} | {e['post_pose_violations']} / {e['npr_violations']} |")
    e=report['scan24']['edit']
    lines+=['', f"The facade lift took {e['peak_latency_ms']:.0f} ms. The incident pair had a maximum seam gap of {e['pair']['seam_gap_3d_max']:.5f} "
            f"and {e['pair']['seam_crack_pixels_2d']} tracked crack pixels. "
            f"The 24-frame GIF loops at {1000/gif_stats['frame_ms']:.2f} fps and occupies {gif_stats['bytes']:,} bytes."]
    (OUT/'UNIFIED_ITER2_TABLES.md').write_text('\n'.join(lines)+'\n')
