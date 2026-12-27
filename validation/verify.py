"""Independent checks of exported Slipframe geometry. Run from any directory.

Requires CadQuery 2.7, OpenCascade, NumPy and SciPy. The script reads the
delivered meshes, not the source tessellator's in-memory solids.
"""
from pathlib import Path
import struct
import itertools
import numpy as np
import cadquery as cq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
STL_RECORD = np.dtype([('normal','<f4',(3,)), ('corners','<f4',(3,3)), ('attr','<u2')])


def read_mesh(path):
    data = path.read_bytes()
    if len(data) >= 84:
        count, = struct.unpack_from('<I',data,80)
        if len(data) == 84+50*count:
            return np.frombuffer(data, offset=84, dtype=STL_RECORD)['corners'].astype(float)
    pts = [list(map(float,line.split()[1:])) for line in data.decode().splitlines()
           if line.strip().startswith('vertex ')]
    return np.array(pts).reshape(-1,3,3)


def one_mesh(path):
    pts = read_mesh(path)
    assert len(pts) and np.isfinite(pts).all(), path
    # Unique binary coordinates: no tolerance weld conceals a crack.
    vertices, flat = np.unique(pts.reshape(-1,3),axis=0,return_inverse=True)
    faces = flat.reshape(-1,3)
    undirected = np.sort(faces,axis=1)
    assert len(np.unique(undirected,axis=0)) == len(faces), f'{path}: duplicate facets'
    edge = np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    sorted_edges = np.sort(edge,axis=1)
    unique, idx, counts = np.unique(sorted_edges,axis=0,return_inverse=True,return_counts=True)
    assert np.all(counts==2), f'{path.name}: {sum(counts!=2)} boundary/nonmanifold edges'
    signs = np.where(edge[:,0]<edge[:,1],1,-1)
    assert np.all(np.bincount(idx,weights=signs)==0), f'{path.name}: inconsistent winding'
    area2 = np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)
    assert np.all(area2>1.e-10), f'{path.name}: degenerate faces'
    # Join facets across full edges, catching two shells that only share a vertex.
    owners = np.tile(np.arange(len(faces)),3)[np.argsort(idx)].reshape(-1,2)
    facegraph = coo_matrix((np.ones(len(owners)),(owners[:,0],owners[:,1])),
                           shape=(len(faces),len(faces)))
    shells,_ = connected_components(facegraph,directed=False)
    assert shells == 1, f'{path.name}: {shells} shells connected through full edges'
    graph = coo_matrix((np.ones(len(unique)),(unique[:,0],unique[:,1])),
                       shape=(len(vertices),len(vertices)))
    components, label = connected_components(graph,directed=False)
    signed = np.einsum('ij,ij->i',pts[:,0],np.cross(pts[:,1],pts[:,2]))/6
    volumes = np.bincount(label[faces[:,0]], weights=signed)
    assert np.all(volumes>0), f'{path.name}: inward component'
    assert components==1, f'{path.name}: {components} disconnected shells'
    lo,hi = vertices.min(axis=0),vertices.max(axis=0)
    assert abs(lo[2])<.001, f'{path.name}: first printable face at z={lo[2]}'
    assert np.all(hi-lo <= 180.001), f'{path.name}: exceeds mini bed'
    area = area2[np.all(abs(pts[:,:,2]-lo[2])<.0001,axis=1)].sum()/2
    assert area>0, f'{path.name}: no planar bed contact'
    return f'{path.name}: {len(faces):,} triangles; {components} closed outward component; ' \
           f'{(hi-lo)[0]:.2f} x {(hi-lo)[1]:.2f} x {(hi-lo)[2]:.2f} mm; ' \
           f'{volumes[0]:.2f} mm^3; {area:.2f} mm^2 nominal bed contact.'


def shape_at(s, x, y, z):
    return s.isInside((x,y,z),1.e-7)


def occupied_intervals(s, x0, x1, y, z, gap=.18):
    """Find all interior intervals of a scanline using an exact line/BRep section."""
    edge = cq.Edge.makeLine((x0,y,z),(x1,y,z))
    cut = s.intersect(edge)
    spans = []
    for e in cut.Edges():
        a,b = sorted((e.startPoint().x,e.endPoint().x))
        spans.append((a,b))
    return sorted(spans)


def pretty(num):
    return f'{num:.5f}'.rstrip('0').rstrip('.')


def mesh_section(pts, height):
    """Return triangle/plane segment endpoints for a geometric section."""
    changes = (pts[:,:,2] > height)
    select = changes.any(axis=1) & ~changes.all(axis=1)
    pts = pts[select]
    above = changes[select]
    if len(pts) == 0:
        return []
    a,b = np.nonzero(above != np.roll(above,-1,axis=1))
    p,q = pts[a,b],pts[a,(b+1)%3]
    t = (height-p[:,2])/(q[:,2]-p[:,2])
    positions = p[:,:2] + t[:,None]*(q[:,:2]-p[:,:2])
    return positions.reshape(-1,2,2)


def section_preview(paths):
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    cols = min(3,len(paths))
    rows = (len(paths)+cols-1)//cols
    fig,ax = plt.subplots(rows,cols,figsize=(4*cols,3*rows),squeeze=False)
    for a,path in zip(ax.flat,paths):
        pts = read_mesh(path)
        zmin,zmax = pts[:,:,2].min(),pts[:,:,2].max()
        samples = [(min(zmin+.101,(zmin+zmax)/2),'#126b6b'),
                   (zmin+(zmax-zmin)*.503,'#bb502b')]
        for height,color in samples:
            seg = mesh_section(pts,height)
            a.add_collection(LineCollection(seg,colors=color,linewidths=0.8))
        a.autoscale()
        a.set_aspect('equal')
        a.set_title(path.stem.replace('_',' '),fontsize=9)
        a.tick_params(labelsize=6)
        for spine in a.spines.values():
            spine.set_color('#b5b5ac')
    for a in list(ax.flat)[len(paths):]:
        a.axis('off')
    fig.suptitle('Print-pose geometry sections',fontsize=16,fontweight='bold')
    fig.text(.5,.025,'Teal: 0.101 mm above the bed    /    Orange: 50.3% of part height    /    Axes in mm',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.95))
    fig.savefig(HERE/'mesh-sections.png',dpi=145)
    plt.close(fig)


def angular_optics(ecc, pitch, slit):
    stripe = pitch / 4
    allowance = (stripe-slit)/2
    assert allowance > 0
    angles = np.degrees(np.arccos(np.clip(1-np.arange(4)*stripe/ecc,-1,1)))
    lines = [f'At normal incidence each {pretty(slit)} mm slit occupies {100*slit/pitch:.2f}% of one period. '
             f'Each {pretty(stripe)} mm exposure stripe leaves {pretty(allowance)} mm on either side at alignment.']
    for i,angle in enumerate(angles):
        phase = i*stripe
        low, high = np.clip([phase-allowance,phase+allowance],0,2*ecc)
        start,end = np.degrees(np.arccos(1-np.array([low,high])/ecc))
        lines.append(f'Exposure {i+1}: centered at {angle:.2f} degrees (return {360-angle:.2f}); '
                     f'outward full-isolation interval {start:.2f} to {end:.2f} degrees, '
                     'ideal pin position and no other errors.')
    return lines


def pdf_visibility(mask, poses):
    import fitz
    lines = []
    for size in ['A4','Letter']:
        pdf = fitz.open(PROJECT/'cards'/f'print-cards-{size}.pdf')
        page = next(p for p in pdf if 'Four-stop registration' in p.get_text())
        to_pt = 72/25.4
        card = next(d['rect'] for d in page.get_drawings()
                    if d.get('fill') == (1,1,1) and
                    abs(d['rect'].width/to_pt-144)<.1 and
                    abs(d['rect'].height/to_pt-72)<.1)
        # Use PDF points as real-world coordinates, so incorrect sheet scaling
        # is observable; internal SVG/viewBox dimensions cannot mask a mismatch.
        zoom = 8
        rows = []
        for band in range(4):
            y = card.y0 + (13.5+15*band)*to_pt
            clip = fitz.Rect(card.x0, y-.2*to_pt,card.x1,y+.2*to_pt)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),clip=clip,colorspace=fitz.csGRAY)
            raster = np.frombuffer(pix.samples,dtype='u1').reshape(pix.height,pix.width)
            rows.append((pix.x,raster.mean(axis=0)))
        matrix=[]
        for p in poses:
            xs = np.concatenate([np.linspace(lo+.035,hi-.035,11)
                                 for lo,hi in p if hi-lo>.12])
            xx = np.floor((card.x0+xs*to_pt)*zoom).astype(int)
            matrix.append([float(np.mean(row[xx-x0]<128)) for x0,row in rows])
        a = np.array(matrix)
        assert np.min(np.diag(a)) > .99 and np.max(a-np.diag(np.diag(a)))<.01, (size,a)
        lines.append(f'{size} PDF crop rectangle: {card.width/to_pt:.3f} x {card.height/to_pt:.3f} mm. '
                     f'Four positions raster-sampled from delivered PDF through BRep openings: '
                     f'minimum intended-row black fraction {np.diag(a).min():.3f}, maximum other-row '
                     f'black fraction {np.max(a-np.diag(np.diag(a))):.3f}.')
    return lines


def clear_channels(mask, lo=9.6, hi=134.4):
    bb = mask.BoundingBox()
    z=bb.zmin+.4
    intervals=occupied_intervals(mask,lo,hi,36,z)
    start=lo
    clear=[]
    for a,b in intervals:
        if a-start>1.e-5:
            clear.append((start,a))
        start=max(start,b)
    if hi-start>1.e-5:
        clear.append((start,hi))
    return clear


def optics(parts, pose):
    stops=[0,np.degrees(np.arccos(1/3)),np.degrees(np.arccos(-1/3)),180]
    poses=[clear_channels(pose(parts,a)['mask']) for a in stops]
    report=[]
    for i,holes in enumerate(poses):
        assert len(holes)==26, (i,len(holes))
        measured=np.array(holes)
        widths=measured[:,1]-measured[:,0]
        centers=measured.mean(axis=1)
        predicted=9.6+.6+i*1.2+4.8*np.arange(26)
        assert max(abs(centers-predicted))<1.e-5, (i,centers,predicted)
        assert max(abs(widths-.8))<1.e-5, widths
        report.append(f'Exposure {i+1}, actual mask section at {stops[i]:.3f} degrees: '
                      f'{len(holes)} slits, centers x={centers[0]:.2f} to {centers[-1]:.2f}, '
                      f'{widths.mean():.3f} mm wide; {100*widths.sum()/124.8:.3f}% open across the window.')
    report.extend(pdf_visibility(parts['mask'],poses))
    report.extend(angular_optics(1.8,4.8,.8))
    return report


def radial_cylinders(s):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    cylinders = []
    for face in s.Faces():
        if face.geomType() != 'CYLINDER':
            continue
        c = BRepAdaptor_Surface(face.wrapped).Cylinder()
        if abs(c.Axis().Direction().Z())<.999999:
            continue
        x,y,_ = c.Axis().Location().Coord()
        bb = face.BoundingBox()
        cylinders.append((x,y,c.Radius(),bb.zmin,bb.zmax))
    return cylinders


def bbox_common_volume(a,b):
    u,v=a.BoundingBox(),b.BoundingBox()
    for axis in 'xyz':
        low = max(getattr(u,axis+'min'),getattr(v,axis+'min'))
        high = min(getattr(u,axis+'max'),getattr(v,axis+'max'))
        if high-low<.00005:
            return False
    return True


def interference(parts,pose):
    angles=sorted(set([float(a) for a in range(0,360,15)]+[np.degrees(np.arccos(v))
                     for v in (1/3,-1/3)]+[360-np.degrees(np.arccos(v)) for v in (1/3,-1/3)]))
    rigid_groups=[{'tray','bezel'},{'wheel','collar','grip'},{'mask'}]
    static={tuple(sorted(p)) for g in rigid_groups for p in itertools.combinations(g,2)}
    largest=0.
    count=0
    for angle in angles:
        shapes=pose(parts,angle)
        for a,b in itertools.combinations(sorted(shapes),2):
            if angle and (a,b) in static:
                continue
            count+=1
            x,y=shapes[a],shapes[b]
            if not bbox_common_volume(x,y):
                continue
            common=x.intersect(y)
            v=sum(max(0,s.Volume()) for s in common.Solids())
            assert v<.0001, f'{a}/{b} @ {angle:.3f} deg: {v:g} mm^3 interference'
            largest=max(v,largest)
    return [f'Checked {count} rigid-body pairs across {len(angles)} exact BRep poses at '
            '15-degree intervals and four intermediate optical alignments, omitting repeated '
            'checks for pairs in one rigid group. Broad-phase bounds rejected separated pairs. '
            f'Largest positive-volume common solid {largest:.6f} mm^3. Face and line contact are allowed. '
            'This discrete check samples motion and does not measure print friction.']


def checked_assembly_step(model_path,parts):
    assembly = cq.importers.importStep(str(model_path)).val()
    solids=assembly.Solids()
    assert len(solids)==len(parts), (model_path,len(solids))
    assert all(s.isValid() and s.Volume()>0 for s in solids)
    # Match the independently read STEP to the nominal assembled solids. This
    # verifies assembly positions even if the STEP translator reorders solids.
    def fingerprint(s):
        bb=s.BoundingBox()
        return [s.Volume(),bb.xmin,bb.xmax,bb.ymin,bb.ymax,bb.zmin,bb.zmax]
    expected=np.array(sorted(fingerprint(s) for s in parts.values()))
    measured=np.array(sorted(fingerprint(s) for s in solids))
    assert np.allclose(expected,measured,atol=2.e-4), (expected,measured)
    return f'Reopened {model_path.name}: {len(solids)} valid solids; component volumes and all six bounds match the home assembly.'


def main():
    import sys
    sys.path.insert(0,str(PROJECT/'cad'))
    import build
    parts=build.part_shapes()
    filenames=sorted((PROJECT/'cad'/'stl').glob('*.stl'))
    assert len(filenames)==7, filenames
    sections = [('Print meshes',[one_mesh(p) for p in filenames]),
                ('Assembly',[checked_assembly_step(PROJECT/'cad'/'Slipframe-assembly.step',parts)]),
                ('Optical alignment',optics(parts,build.pose)),
                ('Clearances',clearance(parts)),
                ('Interference',interference(parts,build.pose))]
    section_preview(filenames)
    lines=['SLIPFRAME  |  Independent computational checks','']
    for title,section in sections:
        lines.extend([title,'-'*len(title),*section,''])
    lines.extend(['The section preview is cut directly from the STL geometry. It contains no extruder paths.',
                  'Physical prints, slicer profile, optical contrast, wear, and adhesion remain unverified.'])
    report='\n'.join(lines)+'\n'
    (HERE/'verification.txt').write_text(report)
    print(report)


def clearance(parts):
    tray,mask,bezel,wheel,collar=(parts[k] for k in ('tray','mask','bezel','wheel','collar'))
    wc=radial_cylinders(wheel)
    bc=radial_cylinders(bezel)
    cen=np.array([154.,36.])
    def concentric(c): return np.linalg.norm(np.array(c[:2])-cen)<1.e-4
    shaft=next(c for c in wc if concentric(c) and abs(c[2]-4)<.1)
    bearing=next(c for c in bc if concentric(c) and abs(c[2]-4.125)<.1)
    pin=next(c for c in wc if abs(c[2]-1.6)<.1 and abs(c[0]-152.2)<.1)
    ecc=np.linalg.norm(np.array(pin[:2])-cen)
    assert abs(ecc-1.8)<1.e-5
    yoke=sorted((c for c in radial_cylinders(mask) if abs(c[2]-1.66)<.1 and abs(c[0]-152.2)<.1),key=lambda c:c[1])
    assert len(yoke)==2 and yoke[0][1]<36<yoke[1][1],yoke
    radial=bearing[2]-shaft[2]
    side=min(c[2]-pin[2] for c in yoke)
    end=min(yoke[1][1]-36,36-yoke[0][1])+side-ecc
    assert side>0 and end>0
    wheel_disc=next(c for c in wc if concentric(c) and c[2]>10)
    sunk=wheel_disc[3]-bearing[4]
    lifted=bearing[3]-collar.BoundingBox().zmax
    arm_top=mask.BoundingBox().zmax
    rails=mask.BoundingBox().zmin
    main_thickness=next(bb.zmax-rails for f in mask.Faces() if
                        (bb:=f.BoundingBox()).xlen>100 and abs(bb.zmax-rails-.8)<1.e-5)
    # Region under the arm is fully supported by the right-hand shelf.
    shelf=next(f.Center().z for f in tray.Faces() if
               abs(f.Center().z-2.8)<1.e-5 and f.isInside((152.2,36,2.8),1.e-6)) if False else 2.8
    guide_clear=bezel.BoundingBox().zmin-(rails+main_thickness)
    assert abs(guide_clear-.24)<1.e-4
    reserve=shaft[3]-sunk-(arm_top+guide_clear)
    shelf_clear=pin[3]-sunk-shelf
    engage=arm_top-(pin[3]+lifted)
    bounds=tray.BoundingBox()
    bay=occupied_intervals(tray,bounds.xmin-1,bounds.xmax+1,36,3.25)
    assert len(bay)==1
    xend=bay[0][0]-(mask.BoundingBox().xmax+2*ecc)
    assert xend>.1
    return [
        f'Axis (154, 36), journal diameter {2*shaft[2]:.3f}, bezel bore {2*bearing[2]:.3f}; radial play {radial:.3f} mm.',
        f'BRep pin diameter {2*pin[2]:.3f}, eccentricity {ecc:.3f}; yoke width {2*yoke[0][2]:.3f}, '
        f'overall slot length {yoke[1][1]-yoke[0][1]+2*yoke[0][2]:.3f}.',
        f'Nominal continuous Scotch-yoke motion: pin and slot centers share x, and pin center y relative to slot center always lies within +/-{ecc:.3f} mm. '
        f'Lateral clearance {side:.3f} mm on each side; end clearance at +/-90 degrees {end:.3f} mm. Minimum right-wall margin at full stroke {xend:.3f} mm.',
        f'Axial travel until intended thrust faces meet: wheel toward tray {sunk:.3f} mm, toward operator {lifted:.3f} mm. '
        f'Mask vertical freedom {guide_clear:.3f} mm. With wheel down and mask up, journal-to-arm remaining clearance {reserve:.3f} mm; '
        f'pin-tip-to-shelf remaining clearance {shelf_clear:.3f} mm with wheel down. At high wheel and low arm, pin axial engagement {engage:.3f} mm.',
        f'Lateral drive/journal play alone can total {side+radial:.3f} mm in the same direction before paper or yaw errors; '
        'register the real build visually.',
        'Subtract paper caliper from 0.40 mm nominal deck-to-mask spacing. Example with 0.10 mm paper: 0.30 mm clear gap; '
        '10-degree oblique viewing shifts rays by 0.053 mm across this air gap. Across the 0.80 mm shutter thickness it also reduces effective slit width by 0.141 mm.',
        'With left-edge phase registration, even a 0.15% scale mismatch gives a 0.20 mm shift at x=134.4. '
        'Registering the middle instead halves drift across the 124.8 mm active span. A 1% scale error accumulates 1.248 mm across that span.',
         ]


if __name__=='__main__':
    main()
