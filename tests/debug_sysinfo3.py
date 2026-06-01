"""Debug system_info and paraxial - final."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from optiland.samples import CookeTriplet
from optiland.optic import Optic
import traceback

# 1. Capture info() output
print("=== Capturing info() ===")
ct = CookeTriplet()
buf = io.StringIO()
old_stdout = sys.stdout
sys.stdout = buf
ct.info()
sys.stdout = old_stdout
info_text = buf.getvalue()
print(info_text[:600])
print(f"  Length: {len(info_text)} chars")
print()

# 2. to_dict surface_group key
print("=== to_dict surface_group ===")
d = ct.to_dict()
sg = d.get('surface_group', {})
print(f"  surface_group keys: {list(sg.keys())[:5]}")
surfaces = sg.get('surfaces', [])
print(f"  Number of surfaces: {len(surfaces)}")
if surfaces:
    print(f"  S0 keys: {list(surfaces[0].keys())}")
    for i, s in enumerate(surfaces[:3]):
        print(f"  S{i}: R={s.get('radius')}, t={s.get('thickness')}, mat={s.get('material')}")
print()

# 3. Singlet paraxial - the real issue
print("=== Singlet paraxial debug ===")
lens = Optic()
lens.add_surface(index=0, radius=float('inf'), thickness=5.0, material='N-BK7')
lens.add_surface(index=1, radius=-52.5, thickness=50.0, material='air', conic=-0.5)
lens.surfaces[1].is_stop = True
lens.set_aperture(aperture_type='EPD', value=35.0)
lens.set_field_type('angle')
lens.add_field(y=0.0)
lens.add_wavelength(value=0.520, is_primary=True)

# Capture info
buf2 = io.StringIO()
sys.stdout = buf2
lens.info()
sys.stdout = old_stdout
print(buf2.getvalue())

# Paraxial
try:
    efl = lens.paraxial.f2()
    print(f"  EFL: {efl}")
except Exception as e:
    print(f"  EFL error: {e}")
    traceback.print_exc()

# Try wavefront with explicit traceback
print()
print("=== Singlet OPD ===")
try:
    from optiland.wavefront import OPD
    opd = OPD(lens, fields=(0, 0), wavelength='primary', num_rays=32)
    fig, ax = opd.view()
    print("  OPD OK!")
except Exception as e:
    print(f"  OPD failed: {e}")
    traceback.print_exc()

# 4. What about a biconvex singlet?
print()
print("=== Biconvex singlet (R1=50, R2=-50) ===")
lens3 = Optic()
lens3.add_surface(index=0, radius=50.0, thickness=5.0, material='N-BK7')
lens3.add_surface(index=1, radius=-50.0, thickness=30.0, material='air')
lens3.surfaces[1].is_stop = True
lens3.set_aperture(aperture_type='EPD', value=20.0)
lens3.set_field_type('angle')
lens3.add_field(y=0.0)
lens3.add_wavelength(value=0.520, is_primary=True)

try:
    efl = lens3.paraxial.f2()
    fno = lens3.paraxial.FNO()
    print(f"  EFL: {efl}, FNO: {fno}")
except Exception as e:
    print(f"  Paraxial failed: {e}")
    traceback.print_exc()

try:
    from optiland.wavefront import OPD
    opd = OPD(lens3, fields=(0, 0), wavelength='primary', num_rays=32)
    fig, ax = opd.view()
    print("  OPD OK!")
except Exception as e:
    print(f"  OPD failed: {e}")
    traceback.print_exc()
