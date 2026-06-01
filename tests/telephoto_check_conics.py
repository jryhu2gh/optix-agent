"""Check conic values on the corrected design."""
import sys, os, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optiland.optic import Optic

# Build with known conic to verify
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=10.0, thickness=2.5, material='N-BK7', conic=-0.5)
lens.add_surface(index=2, radius=np.inf, thickness=0.0, material='air')
lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

s = lens.surfaces.surfaces[1]
print(f"Test: set conic=-0.5 -> geometry.k = {s.geometry.k}")
if hasattr(s.geometry.k, 'value'):
    print(f"  k.value = {s.geometry.k.value}")
else:
    print(f"  k is plain float: {float(s.geometry.k)}")
