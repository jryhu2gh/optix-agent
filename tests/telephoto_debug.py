"""Debug: find working starting point for telephoto collimator."""
import os, sys, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optiland.optic import Optic

def make_lens(r_pos, r_neg, gap, bfd):
    """Create a two-element telephoto and return EFL."""
    lens = Optic()
    lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
    lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
    lens.add_surface(index=2, radius=r_pos, thickness=2.5, material='N-LAK9', conic=0.0)
    lens.add_surface(index=3, radius=-r_pos, thickness=gap, material='air', conic=0.0)
    lens.add_surface(index=4, radius=-r_neg, thickness=1.5, material='N-SF11', conic=0.0)
    lens.add_surface(index=5, radius=r_neg, thickness=bfd, material='air', conic=0.0)
    lens.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')
    lens.set_aperture(aperture_type='EPD', value=10.0)
    lens.set_field_type(field_type='angle')
    lens.add_field(y=0.0)
    lens.add_wavelength(value=0.520, is_primary=True)
    lens.update()
    f2 = lens.paraxial.F2()
    p2 = lens.paraxial.P2()
    efl = f2 - p2
    return efl, f2, p2

# Test 1: Just a single positive element (no negative)
print("=== Single positive element test ===")
lens1 = Optic()
lens1.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens1.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
lens1.add_surface(index=2, radius=16.5, thickness=2.5, material='N-LAK9', conic=0.0)
lens1.add_surface(index=3, radius=-16.5, thickness=20.0, material='air', conic=0.0)
lens1.add_surface(index=4, radius=np.inf, thickness=0.0, material='air')
lens1.set_aperture(aperture_type='EPD', value=10.0)
lens1.set_field_type(field_type='angle')
lens1.add_field(y=0.0)
lens1.add_wavelength(value=0.520, is_primary=True)
lens1.update()
f2 = lens1.paraxial.F2()
p2 = lens1.paraxial.P2()
print(f"  F2={f2:.3f}, P2={p2:.3f}, EFL={f2-p2:.3f}mm")

# Test 2: Sweep the full telephoto with fixed R values
print("\n=== Telephoto sweep: R_pos=16.5, R_neg=10 ===")
for gap in [4, 6, 8, 10, 12]:
    bfd = max(20.0 - 0.1 - 2.5 - gap - 1.5, 1.0)
    try:
        efl, f2, p2 = make_lens(16.5, 10.0, gap, bfd)
        track = 0.1 + 2.5 + gap + 1.5 + bfd
        print(f"  gap={gap:5.1f}, BFD={bfd:5.1f}, F2={f2:8.2f}, P2={p2:8.2f}, EFL={efl:8.2f}, track={track:.1f}")
    except Exception as e:
        print(f"  gap={gap}: ERROR {e}")

# Test 3: Different R_neg values
print("\n=== Sweep R_neg with gap=8 ===")
for r_neg in [8, 10, 12, 15, 20, 30]:
    bfd = max(20.0 - 0.1 - 2.5 - 8 - 1.5, 1.0)
    try:
        efl, f2, p2 = make_lens(16.5, r_neg, 8.0, bfd)
        print(f"  R_neg={r_neg:5.1f}, EFL={efl:8.2f}")
    except Exception as e:
        print(f"  R_neg={r_neg}: ERROR {e}")

# Test 4: Different R_pos values with R_neg=10, gap=8
print("\n=== Sweep R_pos with R_neg=10, gap=8 ===")
for r_pos in [10, 12, 14, 16, 18, 20, 25]:
    bfd = max(20.0 - 0.1 - 2.5 - 8 - 1.5, 1.0)
    try:
        efl, f2, p2 = make_lens(r_pos, 10.0, 8.0, bfd)
        print(f"  R_pos={r_pos:5.1f}, EFL={efl:8.2f}")
    except Exception as e:
        print(f"  R_pos={r_pos}: ERROR {e}")

# Test 5: Asymmetric element (not symmetric biconvex/biconcave)
print("\n=== Asymmetric elements ===")
lens2 = Optic()
lens2.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens2.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
# Positive: plano-convex (strong single curved surface)
lens2.add_surface(index=2, radius=10.0, thickness=3.0, material='N-LAK9', conic=0.0)
lens2.add_surface(index=3, radius=np.inf, thickness=8.0, material='air', conic=0.0)  # plano rear
# Negative: plano-concave
lens2.add_surface(index=4, radius=-8.0, thickness=1.5, material='N-SF11', conic=0.0)
lens2.add_surface(index=5, radius=np.inf, thickness=7.4, material='air', conic=0.0)  # plano rear
lens2.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')
lens2.set_aperture(aperture_type='EPD', value=10.0)
lens2.set_field_type(field_type='angle')
lens2.add_field(y=0.0)
lens2.add_wavelength(value=0.520, is_primary=True)
lens2.update()
f2 = lens2.paraxial.F2()
p2 = lens2.paraxial.P2()
print(f"  Plano-convex + plano-concave: F2={f2:.2f}, P2={p2:.2f}, EFL={f2-p2:.2f}mm")
print(f"  Track={0.1+3+8+1.5+7.4:.1f}mm")
