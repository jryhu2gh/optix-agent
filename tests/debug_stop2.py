"""Debug stop surface - attempt 2."""
from optiland.optic import Optic

print("=== Method 1: add_surface + manual is_stop ===")
lens = Optic()
lens.add_surface(index=0, radius=50.0, thickness=5.0, material='N-BK7')
lens.add_surface(index=1, radius=-100.0, thickness=30.0, material='air')

# The object surface is lens.surfaces[0], our first surface is lens.surfaces[1]
# Try setting stop on surface 1 (our first lens surface)
lens.surfaces[1].is_stop = True
for i, s in enumerate(lens.surfaces):
    print(f"  Surface {i}: is_stop={s.is_stop}")

lens.set_aperture(aperture_type='EPD', value=35.0)
lens.set_field_type('angle')
lens.add_field(y=0.0)
lens.add_wavelength(value=0.520, is_primary=True)
try:
    print(f"  EFL: {lens.paraxial.f2()}")
    print(f"  FNO: {lens.paraxial.FNO()}")
except Exception as e:
    print(f"  Paraxial failed: {e}")
try:
    fig, ax = lens.draw()
    print("  draw() OK!")
except Exception as e:
    print(f"  draw() failed: {e}")
try:
    from optiland.analysis import SpotDiagram
    spot = SpotDiagram(lens)
    fig, ax = spot.view()
    print("  spot OK!")
except Exception as e:
    print(f"  spot failed: {e}")
print()

print("=== Method 2: surfaces.add with index ===")
lens2 = Optic()
lens2.surfaces.add(index=1, radius=50.0, thickness=5.0, material='N-BK7', is_stop=True)
lens2.surfaces.add(index=2, radius=-100.0, thickness=30.0, material='air')
for i, s in enumerate(lens2.surfaces):
    print(f"  Surface {i}: is_stop={s.is_stop}")

lens2.set_aperture(aperture_type='EPD', value=35.0)
lens2.set_field_type('angle')
lens2.add_field(y=0.0)
lens2.add_wavelength(value=0.520, is_primary=True)
try:
    print(f"  EFL: {lens2.paraxial.f2()}")
    print(f"  FNO: {lens2.paraxial.FNO()}")
except Exception as e:
    print(f"  Paraxial failed: {e}")
try:
    fig, ax = lens2.draw()
    print("  draw() OK!")
except Exception as e:
    print(f"  draw() failed: {e}")
try:
    from optiland.analysis import SpotDiagram
    spot = SpotDiagram(lens2)
    fig, ax = spot.view()
    print("  spot OK!")
except Exception as e:
    print(f"  spot failed: {e}")
