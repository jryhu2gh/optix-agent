"""Debug system_info and paraxial issues."""
from optiland.samples import CookeTriplet
from optiland.optic import Optic

# 1. What does str(lens) actually return?
print("=== CookeTriplet str() ===")
ct = CookeTriplet()
s = str(ct)
print(repr(s[:200]))
print()

# 2. What methods give useful prescription info?
print("=== CookeTriplet prescription methods ===")
print("dir(ct):", [x for x in dir(ct) if not x.startswith('_') and not callable(getattr(ct, x, None))])
print()

# Try to find useful info methods
for attr in ['info', 'prescription', 'summary', 'to_dict', 'to_json', 'surface_group', 'surfaces']:
    if hasattr(ct, attr):
        val = getattr(ct, attr)
        print(f"ct.{attr}: {type(val).__name__}")
        if callable(val):
            try:
                result = val()
                print(f"  -> {repr(str(result)[:200])}")
            except Exception as e:
                print(f"  -> ERROR: {e}")

print()

# Check surfaces for prescription data
print("=== Surface data ===")
for i, s in enumerate(ct.surfaces):
    r = getattr(s, 'radius', None)
    if r is None and hasattr(s, 'geometry'):
        g = s.geometry
        if hasattr(g, 'cs'):
            r = g.cs.radius
    t = None
    if hasattr(s, 'geometry') and hasattr(s.geometry, 'cs'):
        t = s.geometry.cs.thickness
    mat = getattr(s, 'material_post', None)
    mat_name = mat.name if hasattr(mat, 'name') else str(mat)
    print(f"  S{i}: R={r}, t={t}, mat={mat_name}, is_stop={s.is_stop}, type={s.surface_type}")
print()

# 3. Test singlet paraxial
print("=== Singlet paraxial debug ===")
lens = Optic()
lens.add_surface(index=0, radius=50.0, thickness=5.0, material='N-BK7')
lens.add_surface(index=1, radius=float('inf'), thickness=30.0, material='air')
lens.surfaces[1].is_stop = True
lens.set_aperture(aperture_type='EPD', value=20.0)
lens.set_field_type('angle')
lens.add_field(y=0.0)
lens.add_wavelength(value=0.520, is_primary=True)

print(f"  Num surfaces: {len(lens.surfaces)}")
for i, s in enumerate(lens.surfaces):
    print(f"  S{i}: is_stop={s.is_stop}, type={s.surface_type}")

try:
    efl = lens.paraxial.f2()
    print(f"  EFL: {efl}")
except Exception as e:
    print(f"  EFL failed: {type(e).__name__}: {e}")

try:
    fno = lens.paraxial.FNO()
    print(f"  FNO: {fno}")
except Exception as e:
    print(f"  FNO failed: {type(e).__name__}: {e}")

# Try with objectNA aperture (for collimation)
print()
print("=== Singlet with objectNA ===")
lens2 = Optic()
lens2.add_surface(index=0, radius=float('inf'), thickness=5.0, material='N-BK7')
lens2.add_surface(index=1, radius=-52.5, thickness=50.0, material='air')
lens2.surfaces[1].is_stop = True
lens2.set_aperture(aperture_type='EPD', value=35.0)
lens2.set_field_type('angle')
lens2.add_field(y=0.0)
lens2.add_field(y=10.0)
lens2.add_wavelength(value=0.520, is_primary=True)

try:
    efl = lens2.paraxial.f2()
    print(f"  EFL: {efl}")
except Exception as e:
    print(f"  EFL failed: {type(e).__name__}: {e}")

try:
    fno = lens2.paraxial.FNO()
    print(f"  FNO: {fno}")
except Exception as e:
    print(f"  FNO failed: {type(e).__name__}: {e}")

try:
    from optiland.analysis import SpotDiagram
    spot = SpotDiagram(lens2)
    fig, ax = spot.view()
    print("  spot OK")
except Exception as e:
    print(f"  spot failed: {type(e).__name__}: {e}")

try:
    from optiland.wavefront import OPD
    opd = OPD(lens2, fields=(0, 0), wavelength='primary', num_rays=64)
    fig, ax = opd.view()
    print("  OPD OK")
except Exception as e:
    print(f"  OPD failed: {type(e).__name__}: {e}")

# Try with conic
print()
print("=== Singlet with conic, R=-52.5, K=-0.5 ===")
lens3 = Optic()
lens3.add_surface(index=0, radius=float('inf'), thickness=5.0, material='N-BK7')
lens3.add_surface(index=1, radius=-52.5, thickness=50.0, material='air', conic=-0.5)
lens3.surfaces[1].is_stop = True
lens3.set_aperture(aperture_type='EPD', value=35.0)
lens3.set_field_type('angle')
lens3.add_field(y=0.0)
lens3.add_wavelength(value=0.520, is_primary=True)

try:
    efl = lens3.paraxial.f2()
    fno = lens3.paraxial.FNO()
    print(f"  EFL: {efl}, FNO: {fno}")
except Exception as e:
    print(f"  Paraxial failed: {type(e).__name__}: {e}")

import traceback
try:
    from optiland.wavefront import OPD
    opd = OPD(lens3, fields=(0, 0), wavelength='primary', num_rays=64)
    fig, ax = opd.view()
    print("  OPD OK")
except Exception as e:
    print(f"  OPD failed: {type(e).__name__}: {e}")
    traceback.print_exc()
