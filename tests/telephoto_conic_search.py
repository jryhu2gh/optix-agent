"""Manual conic search for the telephoto collimator.

Test if conics actually affect the merit, then grid-search K2 and K4.
"""
import os, sys, warnings, numpy as np, matplotlib
warnings.filterwarnings('ignore')
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optiland.optic import Optic
from optiland.optimization.problem import OptimizationProblem

out_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'plots')

def get_efl(lens):
    return lens.paraxial.F2() - lens.paraxial.P2()

def build_lens(k2=0, k3=0, k4=0, k5=0,
               r2=10.491, r3=-66.196, r4=-7.151, r5=14.473):
    lens = Optic()
    lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
    lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
    lens.add_surface(index=2, radius=r2, thickness=2.5, material='N-LAK9', conic=k2)
    lens.add_surface(index=3, radius=r3, thickness=7.996, material='air', conic=k3)
    lens.add_surface(index=4, radius=r4, thickness=1.5, material='N-SF11', conic=k4)
    lens.add_surface(index=5, radius=r5, thickness=7.9, material='air', conic=k5)
    lens.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')
    lens.set_aperture(aperture_type='EPD', value=10.0)
    lens.set_field_type(field_type='angle')
    lens.add_field(y=0.0)
    lens.add_field(y=1.15)
    lens.add_field(y=1.637)
    lens.add_wavelength(value=0.520, is_primary=True)
    lens.update()
    return lens

def compute_merit(lens):
    wl = lens.wavelengths.primary_wavelength.value
    ns = len(lens.surfaces.surfaces)
    prob = OptimizationProblem(lens)
    prob.add_operand(operand_type='f2', target=35.0, weight=20.0,
                     input_data={'optic': lens})
    for hy in [0.0, 0.4, 0.7, 1.0]:
        prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                         input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                     'wavelength': wl, 'num_rays': 6,
                                     'surface_number': ns - 1})
    return prob.rss()

# Test 1: Does conic on S2 affect merit?
print("=== Conic sensitivity test ===")
base = build_lens()
base_merit = compute_merit(base)
print(f"K=0 baseline: merit={base_merit:.4f}, EFL={get_efl(base):.2f}")

for k in [-5, -3, -2, -1, -0.5, -0.1, 0.5, 1, 2]:
    try:
        lens = build_lens(k2=k)
        m = compute_merit(lens)
        efl = get_efl(lens)
        print(f"  K2={k:6.1f}: merit={m:.4f}, EFL={efl:.2f}mm {'***' if m < base_merit else ''}")
    except:
        print(f"  K2={k:6.1f}: failed (ray trace error)")

# Test 2: Conic on S4
print("\n=== K4 sensitivity ===")
for k in [-5, -3, -2, -1, -0.5, 0.5, 1, 2]:
    try:
        lens = build_lens(k4=k)
        m = compute_merit(lens)
        efl = get_efl(lens)
        print(f"  K4={k:6.1f}: merit={m:.4f}, EFL={efl:.2f}mm {'***' if m < base_merit else ''}")
    except:
        print(f"  K4={k:6.1f}: failed")

# Test 3: 2D grid search K2 x K4
print("\n=== 2D grid search K2 x K4 ===")
best_m = base_merit
best_k2, best_k4 = 0, 0
for k2 in np.arange(-5, 1.5, 0.5):
    for k4 in np.arange(-5, 3, 0.5):
        try:
            lens = build_lens(k2=k2, k4=k4)
            m = compute_merit(lens)
            if m < best_m:
                best_m = m
                best_k2, best_k4 = k2, k4
                efl = get_efl(lens)
                print(f"  NEW BEST: K2={k2:.1f}, K4={k4:.1f}, merit={m:.4f}, EFL={efl:.2f}")
        except:
            pass

print(f"\nBest: K2={best_k2:.1f}, K4={best_k4:.1f}, merit={best_m:.4f}")

# Test 4: Fine search around best
print("\n=== Fine search ===")
for k2 in np.arange(best_k2 - 0.5, best_k2 + 0.6, 0.1):
    for k4 in np.arange(best_k4 - 0.5, best_k4 + 0.6, 0.1):
        try:
            lens = build_lens(k2=k2, k4=k4)
            m = compute_merit(lens)
            if m < best_m:
                best_m = m
                best_k2, best_k4 = k2, k4
                efl = get_efl(lens)
                print(f"  NEW BEST: K2={k2:.2f}, K4={k4:.2f}, merit={m:.4f}, EFL={efl:.2f}")
        except:
            pass

print(f"\nFinal best: K2={best_k2:.2f}, K4={best_k4:.2f}, merit={best_m:.4f}")

# Build final lens with best conics and optimize radii
print("\n=== Final: LS polish with best conics ===")
lens_f = build_lens(k2=best_k2, k4=best_k4)
wl = lens_f.wavelengths.primary_wavelength.value
ns = len(lens_f.surfaces.surfaces)

import optiland.optimization.optimizer.scipy as optmod
prob_f = OptimizationProblem(lens_f)
prob_f.add_variable(lens_f, 'radius', surface_number=2, min_val=6.0, max_val=25.0)
prob_f.add_variable(lens_f, 'radius', surface_number=3, min_val=-200.0, max_val=-10.0)
prob_f.add_variable(lens_f, 'radius', surface_number=4, min_val=-15.0, max_val=-4.0)
prob_f.add_variable(lens_f, 'radius', surface_number=5, min_val=5.0, max_val=50.0)
prob_f.add_variable(lens_f, 'conic', surface_number=2, min_val=-10.0, max_val=3.0)
prob_f.add_variable(lens_f, 'conic', surface_number=4, min_val=-10.0, max_val=5.0)
prob_f.add_operand(operand_type='f2', target=35.0, weight=20.0,
                   input_data={'optic': lens_f})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob_f.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                       input_data={'optic': lens_f, 'Hx': 0.0, 'Hy': hy,
                                   'wavelength': wl, 'num_rays': 6,
                                   'surface_number': ns - 1})
prob_f.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                   input_data={'optic': lens_f, 'surface_number': 2})
prob_f.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                   input_data={'optic': lens_f, 'surface_number': 4})

print(f"Before LS: {prob_f.rss():.4f}")
for i in range(5):
    opt = optmod.LeastSquares(prob_f)
    opt.optimize()
    lens_f.update()
    m = prob_f.rss()
    print(f"  LS pass {i+1}: {m:.4f}, EFL={get_efl(lens_f):.2f}")
    if m < 0.01:
        break

merit_final = prob_f.rss()
efl_f = get_efl(lens_f)
fno_f = lens_f.paraxial.FNO()
track = sum(
    float(getattr(lens_f.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens_f.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 6)
)

print(f"\n{'='*60}")
print(f"FINAL CORRECTED DESIGN")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Final merit:     {merit_final:.4f}")

ns = len(lens_f.surfaces.surfaces)
print(f"\n{'Surf':>4} {'Radius':>12} {'Thickness':>10} {'Material':>10} {'Conic':>10}")
for i in range(ns):
    s = lens_f.surfaces.surfaces[i]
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

from optiland.optimization.operand.lens import LensOperand
for si in [2, 4]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens_f, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except:
        pass

# Plots
fig1, _ = lens_f.draw()
fig1.suptitle(f"Telephoto Collimator Corrected - f/{fno_f:.1f}, EFL={efl_f:.1f}mm",
              fontsize=10, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_coll_corrected_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens_f)
fig2, _ = spot.view()
fig2.suptitle(f"Corrected Spot (merit={merit_final:.4f})", fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_coll_corrected_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
