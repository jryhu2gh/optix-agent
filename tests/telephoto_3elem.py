"""3-element telephoto collimator: EFL=35mm, track=20mm, EPD=10mm, 520nm.

Elements:
  1. Strong positive (N-LAK9) — main converging power
  2. Negative meniscus (N-SF11) — telephoto compression
  3. Field corrector (N-BK7) near source — corrects astigmatism/coma

Start from the optimized 2-element prescription:
  S2: R=9.80, t=2.5, N-LAK9, K=-0.73
  S3: R=-73.3, t=8.0, air
  S4: R=-5.47, t=1.5, N-SF11, K=-5.0
  S5: R=13.6, t=7.9, air  <-- split this into: air + corrector + BFD

Target total track: 20mm (from stop to source)
"""
import os, sys, warnings, numpy as np, matplotlib
warnings.filterwarnings('ignore')
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optiland.optic import Optic
from optiland.optimization.problem import OptimizationProblem
import optiland.optimization.optimizer.scipy as optmod

out_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'plots')

def get_efl(lens):
    return lens.paraxial.F2() - lens.paraxial.P2()

def print_rx(lens):
    ns = len(lens.surfaces.surfaces)
    print(f"\n{'Surf':>4} {'Radius':>12} {'Thickness':>10} {'Material':>10} {'Conic':>10}")
    for i in range(ns):
        s = lens.surfaces.surfaces[i]
        r = s.geometry.radius
        t = float(getattr(s.geometry, 'thickness', getattr(s, 'thickness', 0.0)) or 0.0)
        mat = getattr(s, 'material_post', None)
        mat_name = mat.name if mat and hasattr(mat, 'name') else 'air'
        k = float(s.geometry.k) if hasattr(s.geometry, 'k') else 0.0
        r_str = f"{r:.4f}" if abs(r) < 1e6 else "Inf"
        print(f"{i:4d} {r_str:>12} {t:10.4f} {mat_name:>10} {k:10.4f}")

def make_problem(lens, variables, extra_edge_surfaces=None):
    """Build optimization problem."""
    wl = lens.wavelengths.primary_wavelength.value
    ns = len(lens.surfaces.surfaces)
    prob = OptimizationProblem(lens)
    for vtype, sn, lo, hi in variables:
        prob.add_variable(lens, vtype, surface_number=sn, min_val=lo, max_val=hi)
    # EFL
    prob.add_operand(operand_type='f2', target=35.0, weight=20.0,
                     input_data={'optic': lens})
    # Dense spot sampling
    for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
        prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                         input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                     'wavelength': wl, 'num_rays': 6,
                                     'surface_number': ns - 1})
    # Edge thickness for all glass elements
    edge_surfs = extra_edge_surfaces or []
    for sn, min_et in [(2, 0.8), (4, 0.3)] + edge_surfs:
        prob.add_operand(operand_type='edge_thickness', min_val=min_et, weight=0.5,
                         input_data={'optic': lens, 'surface_number': sn})
    return prob

# ================================================================
# BUILD 3-ELEMENT SYSTEM
# ================================================================
# Split old S5 BFD (7.9mm) into: 3.5mm air + 1.0mm corrector + 3.4mm BFD
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
# Element 1: positive (from optimized 2-elem design)
lens.add_surface(index=2, radius=9.80, thickness=2.5, material='N-LAK9', conic=-0.73)
lens.add_surface(index=3, radius=-73.3, thickness=8.0, material='air', conic=0.0)
# Element 2: negative (from optimized 2-elem design)
lens.add_surface(index=4, radius=-5.47, thickness=1.5, material='N-SF11', conic=-5.0)
lens.add_surface(index=5, radius=13.6, thickness=3.5, material='air', conic=0.0)
# Element 3: field corrector (weak meniscus, concave toward source)
lens.add_surface(index=6, radius=50.0, thickness=1.0, material='N-BK7', conic=0.0)
lens.add_surface(index=7, radius=60.0, thickness=3.4, material='air', conic=0.0)
# Image (source) plane
lens.add_surface(index=8, radius=np.inf, thickness=0.0, material='air')

lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_field(y=1.15)
lens.add_field(y=1.637)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

efl0 = get_efl(lens)
fno0 = lens.paraxial.FNO()
print(f"3-element start: EFL={efl0:.2f}mm, f/{fno0:.2f}")
print(f"Track: {0.1+2.5+8.0+1.5+3.5+1.0+3.4:.1f}mm")

# ================================================================
# STAGE 1: LS on radii of corrector + all spacings + conics
# ================================================================
print("\n" + "="*60)
print("STAGE 1: LeastSquares - corrector shape + spacings + conics")
print("="*60)

vars_s1 = [
    # Corrector radii (main new degrees of freedom)
    ('radius', 6, -200.0, 200.0),
    ('radius', 7, -200.0, 200.0),
    # Air gaps (redistribute space within 20mm track)
    ('thickness', 5, 1.0, 6.0),    # air before corrector
    ('thickness', 7, 1.0, 6.0),    # BFD after corrector
    # Existing element radii (allow re-optimization)
    ('radius', 2, 6.0, 20.0),
    ('radius', 3, -200.0, -15.0),
    ('radius', 4, -12.0, -4.0),
    ('radius', 5, 5.0, 30.0),
    # Conics on key surfaces
    ('conic', 2, -3.0, 1.0),
    ('conic', 4, -10.0, 2.0),
    ('conic', 6, -10.0, 10.0),     # corrector conic
]
prob1 = make_problem(lens, vars_s1, extra_edge_surfaces=[(6, 0.3)])
m0 = prob1.rss()
print(f"Initial merit: {m0:.4f}")

prev = m0
for i in range(1, 10):
    try:
        opt = optmod.LeastSquares(prob1)
        opt.optimize()
        lens.update()
        m = prob1.rss()
        efl = get_efl(lens)
        k2 = float(lens.surfaces.surfaces[2].geometry.k)
        k4 = float(lens.surfaces.surfaces[4].geometry.k)
        k6 = float(lens.surfaces.surfaces[6].geometry.k)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, K2={k2:.3f} K4={k4:.3f} K6={k6:.3f}")
        if abs(m - prev) < 0.0005 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i} failed: {e}")
        break

# ================================================================
# STAGE 2: DualAnnealing on conics (global search)
# ================================================================
print("\n" + "="*60)
print("STAGE 2: DualAnnealing - global conic search")
print("="*60)

vars_s2 = [
    ('conic', 2, -3.0, 1.0),
    ('conic', 4, -10.0, 2.0),
    ('conic', 5, -20.0, 20.0),
    ('conic', 6, -10.0, 10.0),
    ('conic', 7, -20.0, 20.0),
]
prob2 = make_problem(lens, vars_s2, extra_edge_surfaces=[(6, 0.3)])
print(f"Before DA: {prob2.rss():.4f}")
try:
    opt2 = optmod.DualAnnealing(prob2)
    opt2.optimize()
    lens.update()
    m2 = prob2.rss()
    print(f"After DA: {m2:.4f}")
except Exception as e:
    print(f"DA failed: {e}")

# ================================================================
# STAGE 3: Final joint LS polish
# ================================================================
print("\n" + "="*60)
print("STAGE 3: Final joint LeastSquares polish")
print("="*60)

vars_s3 = [
    ('radius', 2, 6.0, 20.0),
    ('radius', 3, -200.0, -15.0),
    ('radius', 4, -12.0, -4.0),
    ('radius', 5, 5.0, 30.0),
    ('radius', 6, -200.0, 200.0),
    ('radius', 7, -200.0, 200.0),
    ('thickness', 5, 1.0, 6.0),
    ('thickness', 7, 1.0, 6.0),
    ('conic', 2, -3.0, 1.0),
    ('conic', 4, -10.0, 2.0),
    ('conic', 6, -10.0, 10.0),
]
prob3 = make_problem(lens, vars_s3, extra_edge_surfaces=[(6, 0.3)])
print(f"Before: {prob3.rss():.4f}")
prev = prob3.rss()
for i in range(1, 8):
    try:
        opt = optmod.LeastSquares(prob3)
        opt.optimize()
        lens.update()
        m = prob3.rss()
        efl = get_efl(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}")
        if abs(m - prev) < 0.0003 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i} failed: {e}")
        break

# ================================================================
# FINAL RESULTS
# ================================================================
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()
track = sum(
    float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 8)
)
merit_final = prob3.rss()

print(f"\n{'='*60}")
print(f"3-ELEMENT TELEPHOTO COLLIMATOR - FINAL")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Merit:           {merit_final:.4f}")
print_rx(lens)

from optiland.optimization.operand.lens import LensOperand
for si in [2, 4, 6]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except Exception as e:
        print(f"Edge S{si}: {e}")

# -- Plots --
fig1, _ = lens.draw()
fig1.suptitle(f"3-Element Telephoto - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
              f"track={track:.1f}mm, merit={merit_final:.4f}", fontsize=9, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_3elem_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"3-Element Telephoto - Spot (merit={merit_final:.4f})",
              fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_3elem_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
