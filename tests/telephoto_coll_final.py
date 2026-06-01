"""Final telephoto collimator: start with grid-search best conics, full optimization.

Grid search found K2=-0.5 is the sweet spot. Build with that, then jointly
optimize radii + conics to get the best corrected design.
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

# -- Build with K2=-0.5 starting point (from grid search) --
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
lens.add_surface(index=2, radius=10.491, thickness=2.5, material='N-LAK9', conic=-0.5)
lens.add_surface(index=3, radius=-66.196, thickness=7.996, material='air', conic=0.0)
lens.add_surface(index=4, radius=-7.151, thickness=1.5, material='N-SF11', conic=-0.1)
lens.add_surface(index=5, radius=14.473, thickness=7.9, material='air', conic=0.0)
lens.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')

lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_field(y=1.15)
lens.add_field(y=1.637)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

print(f"Start: EFL={get_efl(lens):.2f}mm, f/{lens.paraxial.FNO():.2f}")
print(f"Conics: K2={lens.surfaces.surfaces[2].geometry.k:.4f}, "
      f"K4={lens.surfaces.surfaces[4].geometry.k:.4f}")

wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

# -- Stage 1: LS polish (radii + conics, 6 vars) --
print("\n=== STAGE 1: LeastSquares (radii + conics) ===")
prob1 = OptimizationProblem(lens)
prob1.add_variable(lens, 'radius', surface_number=2, min_val=6.0, max_val=25.0)
prob1.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-10.0)
prob1.add_variable(lens, 'radius', surface_number=4, min_val=-15.0, max_val=-4.0)
prob1.add_variable(lens, 'radius', surface_number=5, min_val=5.0, max_val=50.0)
prob1.add_variable(lens, 'conic', surface_number=2, min_val=-5.0, max_val=2.0)
prob1.add_variable(lens, 'conic', surface_number=4, min_val=-5.0, max_val=5.0)

prob1.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob1.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
prob1.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 2})
prob1.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 4})

print(f"Initial: {prob1.rss():.4f}")
prev = prob1.rss()
for i in range(1, 10):
    opt = optmod.LeastSquares(prob1)
    opt.optimize()
    lens.update()
    m = prob1.rss()
    efl = get_efl(lens)
    k2 = lens.surfaces.surfaces[2].geometry.k
    k4 = lens.surfaces.surfaces[4].geometry.k
    print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, K2={float(k2):.4f}, K4={float(k4):.4f}")
    if abs(m - prev) < 0.0005 or m < 0.01:
        break
    prev = m

# -- Stage 2: DualAnnealing on conics only for global refinement --
print("\n=== STAGE 2: DualAnnealing (conics only, global) ===")
prob2 = OptimizationProblem(lens)
prob2.add_variable(lens, 'conic', surface_number=2, min_val=-5.0, max_val=2.0)
prob2.add_variable(lens, 'conic', surface_number=3, min_val=-20.0, max_val=20.0)
prob2.add_variable(lens, 'conic', surface_number=4, min_val=-5.0, max_val=5.0)
prob2.add_variable(lens, 'conic', surface_number=5, min_val=-20.0, max_val=20.0)

prob2.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob2.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
prob2.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 2})
prob2.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 4})

print(f"Before DA: {prob2.rss():.4f}")
opt2 = optmod.DualAnnealing(prob2)
opt2.optimize()
lens.update()
m_da = prob2.rss()
k2 = float(lens.surfaces.surfaces[2].geometry.k)
k3 = float(lens.surfaces.surfaces[3].geometry.k)
k4 = float(lens.surfaces.surfaces[4].geometry.k)
k5 = float(lens.surfaces.surfaces[5].geometry.k)
print(f"After DA: {m_da:.4f}, K2={k2:.4f}, K3={k3:.4f}, K4={k4:.4f}, K5={k5:.4f}")

# -- Stage 3: Final LS polish --
print("\n=== STAGE 3: Final LS polish (all) ===")
prob3 = OptimizationProblem(lens)
prob3.add_variable(lens, 'radius', surface_number=2, min_val=6.0, max_val=25.0)
prob3.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-10.0)
prob3.add_variable(lens, 'radius', surface_number=4, min_val=-15.0, max_val=-4.0)
prob3.add_variable(lens, 'radius', surface_number=5, min_val=5.0, max_val=50.0)
prob3.add_variable(lens, 'conic', surface_number=2, min_val=-5.0, max_val=2.0)
prob3.add_variable(lens, 'conic', surface_number=4, min_val=-5.0, max_val=5.0)

prob3.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob3.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
prob3.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 2})
prob3.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                  input_data={'optic': lens, 'surface_number': 4})

print(f"Before: {prob3.rss():.4f}")
prev = prob3.rss()
for i in range(1, 6):
    opt = optmod.LeastSquares(prob3)
    opt.optimize()
    lens.update()
    m = prob3.rss()
    print(f"  Pass {i}: merit={m:.4f}")
    if abs(m - prev) < 0.0005:
        break
    prev = m

# ============================================================
# FINAL REPORT
# ============================================================
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()
track = sum(
    float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 6)
)
merit_final = prob3.rss()

print(f"\n{'='*60}")
print(f"FINAL CORRECTED TELEPHOTO COLLIMATOR")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Merit:           {merit_final:.4f}")
print_rx(lens)

from optiland.optimization.operand.lens import LensOperand
for si in [2, 4]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except:
        pass

# -- Plots --
fig1, _ = lens.draw()
fig1.suptitle(f"Telephoto Collimator - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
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
