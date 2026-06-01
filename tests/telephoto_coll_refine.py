"""Refine telephoto collimator: optimize conics on the spherical design that
already has EFL=35mm and track=20mm.

Prescription from pass 1:
  S2: R=16.574, t=2.5, N-LAK9, K=0
  S3: R=-16.567, t=7.996, air
  S4: R=-7.991, t=1.5, N-SF11, K=0
  S5: R=7.993, t=7.9, air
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

# ── Build from optimized spherical design ──
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
lens.add_surface(index=2, radius=16.574, thickness=2.5, material='N-LAK9', conic=0.0)
lens.add_surface(index=3, radius=-16.567, thickness=7.996, material='air', conic=0.0)
lens.add_surface(index=4, radius=-7.991, thickness=1.5, material='N-SF11', conic=0.0)
lens.add_surface(index=5, radius=7.993, thickness=7.9, material='air', conic=0.0)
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

# ── Optimization: ONLY conics + radii (keep thicknesses fixed for track) ──
wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

prob = OptimizationProblem(lens)

# Variables: 4 conics + 4 radii (8 vars, but this time we add more operands)
prob.add_variable(lens, 'conic', surface_number=2, min_val=-15.0, max_val=5.0)
prob.add_variable(lens, 'conic', surface_number=3, min_val=-15.0, max_val=15.0)
prob.add_variable(lens, 'conic', surface_number=4, min_val=-15.0, max_val=15.0)
prob.add_variable(lens, 'conic', surface_number=5, min_val=-15.0, max_val=5.0)
prob.add_variable(lens, 'radius', surface_number=2, min_val=10.0, max_val=30.0)
prob.add_variable(lens, 'radius', surface_number=3, min_val=-30.0, max_val=-10.0)
prob.add_variable(lens, 'radius', surface_number=4, min_val=-15.0, max_val=-4.0)
prob.add_variable(lens, 'radius', surface_number=5, min_val=4.0, max_val=15.0)

# Operands: EFL + spots at multiple fields + edge thickness (10 operands > 8 vars)
prob.add_operand(operand_type='f2', target=35.0, weight=20.0,
                 input_data={'optic': lens})

for hy in [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]:
    prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                     input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                 'wavelength': wl, 'num_rays': 6,
                                 'surface_number': ns - 1})

prob.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                 input_data={'optic': lens, 'surface_number': 2})
prob.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                 input_data={'optic': lens, 'surface_number': 4})

initial_merit = prob.rss()
print(f"Initial merit: {initial_merit:.4f}")

# Multiple LeastSquares passes
for pass_num in range(1, 6):
    try:
        opt = optmod.LeastSquares(prob)
        opt.optimize()
        lens.update()
        merit = prob.rss()
        efl = get_efl(lens)
        print(f"Pass {pass_num}: merit={merit:.4f}, EFL={efl:.2f}mm")
        if merit < 0.1:
            break
    except Exception as e:
        print(f"Pass {pass_num} failed: {e}")
        break

# ── Final results ──
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()
track = sum(
    float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 6)
)

print(f"\n{'='*60}")
print(f"TELEPHOTO COLLIMATOR — ASPHERIC DESIGN")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Final merit:     {merit:.4f}")

# Prescription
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

# Edge thicknesses
from optiland.optimization.operand.lens import LensOperand
for si in [2, 4]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except Exception as e:
        print(f"Edge S{si}: {e}")

# ── Plots ──
fig1, _ = lens.draw()
fig1.suptitle(f"Telephoto Collimator — f/{fno_f:.1f}, EFL={efl_f:.1f}mm, track={track:.1f}mm",
              fontsize=10, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_coll_final_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"Telephoto Collimator — Spot (merit={merit:.4f})", fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_coll_final_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
