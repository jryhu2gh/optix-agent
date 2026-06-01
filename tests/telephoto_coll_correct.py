"""Telephoto collimator aberration correction.

Start from optimized spherical design, add aspherics via DualAnnealing
global search on conics, then polish with LeastSquares.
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
        try:
            k = float(s.geometry.conic)
        except:
            k = 0.0
        r_str = f"{r:.4f}" if abs(r) < 1e6 else "Inf"
        print(f"{i:4d} {r_str:>12} {t:10.4f} {mat_name:>10} {k:10.4f}")

# -- Build from optimized spherical design --
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
lens.add_surface(index=2, radius=10.790, thickness=2.5, material='N-LAK9', conic=0.0)
lens.add_surface(index=3, radius=-66.293, thickness=7.996, material='air', conic=0.0)
lens.add_surface(index=4, radius=-7.446, thickness=1.5, material='N-SF11', conic=0.0)
lens.add_surface(index=5, radius=18.624, thickness=7.9, material='air', conic=0.0)
lens.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')

lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_field(y=1.15)
lens.add_field(y=1.637)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

efl0 = get_efl(lens)
print(f"Spherical baseline: EFL={efl0:.2f}mm, f/{lens.paraxial.FNO():.2f}")

wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

def make_problem(lens, variables):
    """Build optimization problem with given variables."""
    prob = OptimizationProblem(lens)
    for vtype, sn, lo, hi in variables:
        prob.add_variable(lens, vtype, surface_number=sn, min_val=lo, max_val=hi)
    # EFL constraint
    prob.add_operand(operand_type='f2', target=35.0, weight=20.0,
                     input_data={'optic': lens})
    # Dense spot sampling across field
    for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
        prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                         input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                     'wavelength': wl, 'num_rays': 6,
                                     'surface_number': ns - 1})
    # Edge thickness constraints
    prob.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                     input_data={'optic': lens, 'surface_number': 2})
    prob.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                     input_data={'optic': lens, 'surface_number': 4})
    return prob

# ============================================================
# STAGE 1: Quick LS pass on conics (find local minimum)
# ============================================================
print("\n" + "="*60)
print("STAGE 1: LeastSquares on conics")
print("="*60)

conic_vars = [
    ('conic', 2, -15.0, 5.0),
    ('conic', 3, -50.0, 50.0),
    ('conic', 4, -15.0, 15.0),
    ('conic', 5, -50.0, 50.0),
]
prob1 = make_problem(lens, conic_vars)
print(f"Initial merit: {prob1.rss():.4f}")

opt1 = optmod.LeastSquares(prob1)
opt1.optimize()
lens.update()
m1 = prob1.rss()
print(f"After LS: merit={m1:.4f}, EFL={get_efl(lens):.2f}mm")

# ============================================================
# STAGE 2: DualAnnealing global search on conics
# ============================================================
print("\n" + "="*60)
print("STAGE 2: DualAnnealing on conics (global search)")
print("="*60)

prob2 = make_problem(lens, conic_vars)
print(f"Starting merit: {prob2.rss():.4f}")

opt2 = optmod.DualAnnealing(prob2)
opt2.optimize()
lens.update()
m2 = prob2.rss()
print(f"After DA: merit={m2:.4f}, EFL={get_efl(lens):.2f}mm")

# ============================================================
# STAGE 3: Joint radii+conics LS polish
# ============================================================
print("\n" + "="*60)
print("STAGE 3: Joint radii+conics LS polish")
print("="*60)

joint_vars = [
    ('radius', 2, 6.0, 25.0),
    ('radius', 3, -200.0, -10.0),
    ('radius', 4, -15.0, -4.0),
    ('radius', 5, 5.0, 50.0),
    ('conic', 2, -15.0, 5.0),
    ('conic', 3, -50.0, 50.0),
    ('conic', 4, -15.0, 15.0),
    ('conic', 5, -50.0, 50.0),
]
prob3 = make_problem(lens, joint_vars)
print(f"Starting merit: {prob3.rss():.4f}")

prev_m = prob3.rss()
for i in range(1, 6):
    try:
        opt = optmod.LeastSquares(prob3)
        opt.optimize()
        lens.update()
        m = prob3.rss()
        efl = get_efl(lens)
        print(f"  LS pass {i}: merit={m:.4f}, EFL={efl:.2f}mm")
        if abs(m - prev_m) < 0.001:
            break
        prev_m = m
    except Exception as e:
        print(f"  LS pass {i} failed: {e}")
        break

merit_final = prob3.rss()

# ============================================================
# FINAL RESULTS
# ============================================================
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()
track = sum(
    float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 6)
)

print(f"\n{'='*60}")
print(f"FINAL CORRECTED TELEPHOTO COLLIMATOR")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Final merit:     {merit_final:.4f}")
print_rx(lens)

# Edge thicknesses
from optiland.optimization.operand.lens import LensOperand
for si in [2, 4]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except Exception as e:
        print(f"Edge S{si}: {e}")

# -- Final plots --
fig1, _ = lens.draw()
fig1.suptitle(f"Telephoto Collimator Corrected - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
              f"track={track:.1f}mm", fontsize=10, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_coll_corrected_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"Telephoto Collimator Corrected (merit={merit_final:.4f})",
              fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_coll_corrected_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
