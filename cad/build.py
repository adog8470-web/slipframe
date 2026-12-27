"""Parametric Slipframe player, millimetres. Run with CadQuery 2.7.
The origin is the lower left of a fully seated 144 x 72 paper card.
Positive Z points towards the viewer. Angles are CCW looking at the front.
"""
from pathlib import Path
import json
import math
import cadquery as cq

OUTPUT = Path(__file__).resolve().parent
CENTER = (154.0, 36.0)
ECCENTRIC = 1.8
WINDOW = (9.6, 6.0, 134.4, 66.0)
SLIT = 0.8
PITCH = 4.8
PHASE_ZERO = 0.6

def box(x0, y0, z0, x1, y1, z1):
    return cq.Solid.makeBox(x1-x0, y1-y0, z1-z0, cq.Vector(x0,y0,z0))

def cyl(x, y, z, radius, height):
    return cq.Solid.makeCylinder(radius, height, cq.Vector(x,y,z))

def rounded(x0, y0, x1, y1, z, t, radius):
    w = cq.Workplane('XY').box(x1-x0, y1-y0, t, centered=(False,False,False))
    return w.edges('|Z').fillet(radius).val().translate((x0,y0,z))

def slot(x,y,z,length,width,angle,height):
    return cq.Workplane('XY').center(x,y).slot2D(length,width,angle).extrude(height).val().translate((0,0,z))

def outline(z,t):
    return rounded(-5,-5,167,77,z,t,3.0)

def compound(shapes):
    return cq.Compound.makeCompound(shapes)

def part_shapes():
    """Six as-assembled solids at the home position, keyed by part name."""
    locators=[(-1.4,-3.4),(163.2,-3.4),(-1.4,75.4),(163.2,75.4)]
    floor=outline(0,2.4).cut(slot(18,36,-.1,28,12,0,2.7))
    # Low shelves support the mask rails outside the paper. The right shelf
    # forms the hard paper datum. The left card mouth is deliberately open.
    shelves=[box(-5,-5,2.4,167,0,2.8),box(-5,72.35,2.4,167,77,2.8),
             box(144,0,2.4,167,72.35,2.8)]
    walls=[box(-5,-5,2.8,167,-2,5.6),box(-5,74,2.8,167,77,5.6),
           box(164.5,-2,2.8,167,74,5.6)]
    tray=floor.fuse(*shelves,*walls).intersect(outline(0,5.6))
    for x,y in locators:
        tray=tray.fuse(cyl(x,y,5.6,1.10,1.0))
    tray=tray.clean()
    shutter=rounded(3.2,-1.8,140.3,73.8,2.8,.8,.8)
    slots=[]
    for n in range(1,30):
        center=PHASE_ZERO+n*PITCH
        if center+SLIT/2 < 140.3:
            slots.append(box(center-SLIT/2,2.15,2.7,center+SLIT/2,69.85,3.7))
    shutter=shutter.cut(compound(slots))
    arm=rounded(138,30.1,157.2,41.9,2.8,1.4,2)
    mask=shutter.fuse(arm).cut(slot(152.2,36,2.7,7.46,3.32,90,2.0)).clean()
    face=outline(5.6,2.0)
    face=face.cut(rounded(*WINDOW,5.45,2.3,1.5)).cut(cyl(*CENTER,5.5,4.125,2.2))
    face=face.cut(compound([cyl(x,y,5.55,1.32,2.1) for x,y in locators]))
    # Back ribs keep the shutter parallel to the card. The face prints down.
    ribs=[box(4,-1.45,3.84,142,1.45,5.6),box(4,70.55,3.84,142,73.45,5.6)]
    bezel=face.fuse(*ribs)
    logo=cq.Workplane('XY').text('SLIPFRAME',3.9,.7,font='DejaVu Sans',kind='bold',
                                  halign='left',valign='center',combine=False).val()
    bezel=bezel.cut(logo.translate((10,0.4,7.14)))
    for a in [0,math.degrees(math.acos(1/3)),math.degrees(math.acos(-1/3)),180]:
        mark=box(165.1,35.64,7.17,166.22,36.36,7.8).rotate((*CENTER,0),(*CENTER,1),a)
        bezel=bezel.cut(mark)
    bezel=bezel.clean()
    wheel=cyl(*CENTER,7.72,10.35,2.8)
    for i in range(18):
        angle=math.tau*i/18
        wheel=wheel.cut(cyl(154+10.93*math.cos(angle),36+10.93*math.sin(angle),7.65,1.04,3.05))
    wheel=wheel.fuse(cyl(*CENTER,4.80,4.0,2.92),cyl(152.2,36,3.15,1.6,1.65))
    wheel=wheel.cut(cyl(160.7,36,7.60,2.05,3.05)).clean()
    collar=cyl(*CENTER,4.72,5.65,.78).cut(cyl(*CENTER,4.62,4.11,.98))
    grip=cyl(160.7,36,7.92,1.94,2.60).fuse(cyl(160.7,36,10.52,3.05,5.6)).clean()
    return dict(tray=tray,mask=mask,bezel=bezel,wheel=wheel,collar=collar,grip=grip)

def pose(parts,angle_degrees):
    ang=math.radians(angle_degrees)
    dx=ECCENTRIC*(1-math.cos(ang))
    return {n: (s.translate((dx,0,0)) if n=='mask' else s.rotate((*CENTER,0),(*CENTER,1),angle_degrees)
                if n in ('wheel','collar','grip') else s) for n,s in parts.items()}

def for_print(name,shape):
    s=shape.rotate((0,0,0),(1,0,0),180) if name in ('bezel','wheel','grip') else shape
    b=s.BoundingBox()
    return s.translate((-b.xmin,-b.ymin,-b.zmin))

def fit_coupon():
    # A support-free, actual-size mask segment with the same 0.8 mm thickness
    # and slit phase as the player. Datum on the left, the first slit centre
    # is x=5.4 mm. Clip to the registration card and slide it by hand.
    panel=box(0,0,0,48,23,.8)
    return panel.cut(compound([box(PHASE_ZERO+n*PITCH-SLIT/2,2,-.1,PHASE_ZERO+n*PITCH+SLIT/2,21,.9)
                               for n in range(1,10)])).clean()

def bounds(s):
    b=s.BoundingBox()
    return [round(v,4) for v in (b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax)]

def main():
    for name in ['stl','assembly-mesh']:
        (OUTPUT/name).mkdir(parents=True,exist_ok=True)
    parts=part_shapes()
    assembly=cq.Assembly(name='Slipframe')
    colors={'tray':(.19,.28,.26),'mask':(.075,.085,.08),'bezel':(.81,.78,.68),
            'wheel':(.78,.31,.16),'collar':(.31,.31,.29),'grip':(.24,.27,.25)}
    info={}
    for name,s in parts.items():
        assert s.isValid() and len(s.Solids())==1,name
        assembly.add(s,name=name,color=cq.Color(*colors[name]))
        printshape=for_print(name,s)
        for shape,path in [(s,OUTPUT/'assembly-mesh'/f'{name}.stl'),(printshape,OUTPUT/'stl'/f'{name}.stl')]:
            cq.exporters.export(shape,str(path),tolerance=.025,angularTolerance=.10)
        info[name]={'assembly_bounds_mm':bounds(s),'print_bounds_mm':bounds(printshape),'volume_mm3':round(s.Volume(),3)}
    assembly.save(str(OUTPUT/'Slipframe-assembly.step'))
    cq.exporters.export(fit_coupon(),str(OUTPUT/'stl'/'optical-coupon.stl'),tolerance=.02)
    (OUTPUT/'dimensions.json').write_text(json.dumps({'units':'mm','crank_center':CENTER,'eccentricity':ECCENTRIC,
        'card':[144,72],'window_xyxy':WINDOW,'mask_pitch':PITCH,'mask_slit':SLIT,'card_origin':[0,0,2.4],
        'first_slit_lattice_center_x':PHASE_ZERO,'parts':info},indent=2))
    print('Exported',len(parts),'valid solids and coupon')
if __name__=='__main__':
    main()
