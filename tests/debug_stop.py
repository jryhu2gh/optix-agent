"""Debug the stop surface issue in Optiland."""
from optiland.samples import CookeTriplet
from optiland.optic import Optic

# Look at CookeTriplet structure
print("=== CookeTriplet ===")
lens = CookeTriplet()
for i, s in enumerate(lens.surfaces):
    print(f"  Surface {i}: is_stop={s.is_stop}, type={s.surface_type}")
print(f"  Total surfaces: {len(lens.surfaces)}")
print()

# Try creating a singlet properly
print("=== Creating singlet with add_surface ===")
lens2 = Optic()
lens2.add_surface(index=0, radius=50.0, thickness=5.0, material='N-BK7', is_stop=True)
lens2.add_surface(index=1, radius=-100.0, thickness=30.0, material='air')
print(f"  Total surfaces: {len(lens2.surfaces)}")
for i, s in enumerate(lens2.surfaces):
    print(f"  Surface {i}: is_stop={s.is_stop}, type={s.surface_type}")
print()

# Look at the add_surface source to understand is_stop handling
import inspect
src = inspect.getsource(Optic.add_surface)
# Find is_stop references
for line_no, line in enumerate(src.split('\n'), 1):
    if 'is_stop' in line or 'stop' in line.lower():
        print(f"  Line {line_no}: {line.strip()}")
print()

# Try using the new API
print("=== Using surfaces.add() API ===")
lens3 = Optic()
lens3.surfaces.add(radius=50.0, thickness=5.0, material='N-BK7', is_stop=True)
lens3.surfaces.add(radius=-100.0, thickness=30.0, material='air')
print(f"  Total surfaces: {len(lens3.surfaces)}")
for i, s in enumerate(lens3.surfaces):
    print(f"  Surface {i}: is_stop={s.is_stop}, type={s.surface_type}")

lens3.set_aperture(aperture_type='EPD', value=35.0)
lens3.set_field_type('angle')
lens3.add_field(y=0.0)
lens3.add_wavelength(value=0.520, is_primary=True)

try:
    fig, ax = lens3.draw()
    print("  draw() succeeded!")
except Exception as e:
    print(f"  draw() failed: {e}")

print(f"  EFL: {lens3.paraxial.f2()}")
print(f"  FNO: {lens3.paraxial.FNO()}")
