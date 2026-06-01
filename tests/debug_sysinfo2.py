"""Debug system_info and paraxial - attempt 2."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from optiland.samples import CookeTriplet
from optiland.optic import Optic

# 1. to_dict() output
print("=== CookeTriplet to_dict() ===")
ct = CookeTriplet()
d = ct.to_dict()
print(f"  Keys: {list(d.keys())}")
print(f"  Surfaces count: {len(d.get('surfaces', []))}")
if 'surfaces' in d:
    for i, s in enumerate(d['surfaces'][:3]):
        print(f"  S{i}: {s}")
print()

# 2. Try info()
print("=== CookeTriplet info() ===")
try:
    info_str = ct.info()
    print(info_str[:500])
except Exception as e:
    print(f"  info() failed: {e}")
    # Try capturing to string
    import io as sio
    buf = sio.StringIO()
    try:
        old = sys.stdout
        sys.stdout = buf
        ct.info()
        sys.stdout = old
        print(buf.getvalue()[:500])
    except:
        sys.stdout = old
        print("  capture also failed")
print()

# 3. Build prescription table manually
print("=== Manual prescription extraction ===")
for i, s in enumerate(ct.surfaces):
    # Get radius
    r = None
    if hasattr(s, 'geometry'):
        g = s.geometry
        if hasattr(g, 'radius'):
            r = g.radius
        elif hasattr(g, 'c'):
            r = 1.0/g.c if g.c != 0 else float('inf')
    # Get thickness - from to_dict
    t = d['surfaces'][i].get('thickness', '?') if i < len(d['surfaces']) else '?'
    mat = d['surfaces'][i].get('material', '?') if i < len(d['surfaces']) else '?'
    rad = d['surfaces'][i].get('radius', '?') if i < len(d['surfaces']) else '?'
    conic = d['surfaces'][i].get('conic', 0) if i < len(d['surfaces']) else 0
    print(f"  S{i}: R={rad}, t={t}, mat={mat}, conic={conic}, is_stop={s.is_stop}")
print()

# 4. Singlet paraxial debug with traceback
print("=== Singlet paraxial ===")
lens = Optic()
lens.add_surface(index=0, radius=float('inf'), thickness=5.0, material='N-BK7')
lens.add_surface(index=1, radius=-52.5, thickness=50.0, material='air', conic=-0.5)
lens.surfaces[1].is_stop = True
lens.set_aperture(aperture_type='EPD', value=35.0)
lens.set_field_type('angle')
lens.add_field(y=0.0)
lens.add_wavelength(value=0.520, is_primary=True)

import traceback
try:
    efl = lens.paraxial.f2()
    print(f"  EFL: {efl}")
except Exception as e:
    print(f"  EFL failed: {e}")
    traceback.print_exc()

try:
    fno = lens.paraxial.FNO()
    print(f"  FNO: {fno}")
except Exception as e:
    print(f"  FNO failed: {e}")

# Try wavefront
print()
print("=== Singlet wavefront ===")
try:
    from optiland.wavefront import OPD
    opd = OPD(lens, fields=(0, 0), wavelength='primary', num_rays=64)
    fig, ax = opd.view()
    print("  OPD OK")
except Exception as e:
    print(f"  OPD failed: {e}")
    traceback.print_exc()

# Try with different aperture setup - maybe imageFNO works better
print()
print("=== Singlet with imageFNO ===")
lens2 = Optic()
lens2.add_surface(index=0, radius=float('inf'), thickness=5.0, material='N-BK7')
lens2.add_surface(index=1, radius=-52.5, thickness=50.0, material='air', conic=-0.5)
lens2.surfaces[1].is_stop = True
lens2.set_aperture(aperture_type='imageFNO', value=2.8)
lens2.set_field_type('angle')
lens2.add_field(y=0.0)
lens2.add_wavelength(value=0.520, is_primary=True)

try:
    efl = lens2.paraxial.f2()
    fno = lens2.paraxial.FNO()
    epd = lens2.paraxial.EPD()
    print(f"  EFL: {efl}, FNO: {fno}, EPD: {epd}")
except Exception as e:
    print(f"  Paraxial failed: {e}")
    traceback.print_exc()

try:
    from optiland.wavefront import OPD
    opd = OPD(lens2, fields=(0, 0), wavelength='primary', num_rays=64)
    fig, ax = opd.view()
    print("  OPD OK!")
except Exception as e:
    print(f"  OPD failed: {e}")
    traceback.print_exc()
