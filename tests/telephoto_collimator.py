"""Telephoto collimator: EFL=35mm, total track≈20mm, EPD=10mm, λ=520nm.

Starting point from parameter sweep:
  R_pos=±16.5mm (N-LAK9 biconvex), R_neg=±8mm (N-SF11 biconcave)
  gap=8mm, BFD=7.9mm → EFL≈33.7mm, track=20mm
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
os.makedirs(out_dir, exist_ok=True)

def get_efl(lens):
    return lens.paraxial.F2() - lens.paraxial.P2()

# ── Build starting point ──
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
lens.add_surface(index=2, radius=16.5, thickness=2.5, material='N-LAK9', conic=0.0)
lens.add_surface(index=3, radius=-16.5, thickness=8.0, material='air', conic=0.0)
lens.add_surface(index=4, radius=-8.0, thickness=1.5, material='N-SF11', conic=0.0)
lens.add_surface(index=5, radius=8.0, thickness=7.9, material='air', conic=0.0)
lens.add_surface(index=6, radius=np.inf, thickness=0.0, material='air')

lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_field(y=1.15)
lens.add_field(y=1.637)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

efl0 = get_efl(lens)
fno0 = lens.paraxial.FNO()
print(f"Starting: EFL={efl0:.2f}mm, f/{fno0:.2f}, track=20.0mm")

# ── Baseline layout ──
fig0, _ = lens.draw()
fig0.suptitle(f"Telephoto Collimator — Start (EFL={efl0:.1f}mm)", fontsize=10, y=1.02)
fig0.savefig(os.path.join(out_dir, "telephoto_coll_start_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig0)

# ── Optimization ──
prob = OptimizationProblem(lens)

# Variables: 4 radii + air gap + BFD + 2 conics
prob.add_variable(lens, 'radius', surface_number=2, min_val=8.0, max_val=35.0)
prob.add_variable(lens, 'radius', surface_number=3, min_val=-35.0, max_val=-8.0)
prob.add_variable(lens, 'radius', surface_number=4, min_val=-20.0, max_val=-3.0)
prob.add_variable(lens, 'radius', surface_number=5, min_val=3.0, max_val=20.0)
prob.add_variable(lens, 'thickness', surface_number=3, min_val=3.0, max_val=14.0)   # air gap
prob.add_variable(lens, 'thickness', surface_number=5, min_val=2.0, max_val=14.0)   # BFD
prob.add_variable(lens, 'conic', surface_number=2, min_val=-10.0, max_val=5.0)      # front of +
prob.add_variable(lens, 'conic', surface_number=4, min_val=-10.0, max_val=5.0)      # front of -

# Operands using the Optiland API
wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

# EFL target
prob.add_operand(operand_type='f2', target=35.0, weight=15.0,
                 input_data={'optic': lens})

# RMS spot for each field (Hy is normalized: 0, 0.7, 1.0)
for hy_norm in [0.0, 0.7, 1.0]:
    prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                     input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy_norm,
                                 'wavelength': wl, 'num_rays': 6,
                                 'surface_number': ns - 1})

# Edge thickness constraints
prob.add_operand(operand_type='edge_thickness', min_val=0.8, weight=0.5,
                 input_data={'optic': lens, 'surface_number': 2})
prob.add_operand(operand_type='edge_thickness', min_val=0.3, weight=0.5,
                 input_data={'optic': lens, 'surface_number': 4})

initial_merit = prob.rss()
print(f"Initial merit: {initial_merit:.4f}")

# Pass 1: LeastSquares
print("\nPass 1: LeastSquares...")
try:
    opt1 = optmod.LeastSquares(prob)
    opt1.optimize()
    lens.update()
    merit1 = prob.rss()
    efl1 = get_efl(lens)
    print(f"  Merit={merit1:.4f}, EFL={efl1:.2f}mm")
except Exception as e:
    print(f"  LS failed: {e}")
    merit1 = initial_merit

# Pass 2: Second LeastSquares pass (LS is fast and reliable for this)
print("Pass 2: LeastSquares (re-run)...")
try:
    opt2 = optmod.LeastSquares(prob)
    opt2.optimize()
    lens.update()
    merit2 = prob.rss()
    efl2 = get_efl(lens)
    print(f"  Merit={merit2:.4f}, EFL={efl2:.2f}mm")
except Exception as e:
    print(f"  LS2 failed: {e}")
    merit2 = merit1

merit3 = merit2

# ── Final results ──
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()

# Track from surface thicknesses
track = 0.0
for i in range(1, 6):
    s = lens.surfaces.surfaces[i]
    t = getattr(s.geometry, 'thickness', None)
    if t is None:
        t = getattr(s, 'thickness', 0.0)
    track += float(t) if t is not None else 0.0

print(f"\n{'='*60}")
print(f"TELEPHOTO COLLIMATOR — FINAL DESIGN")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Final merit:     {merit3:.4f}")

# Prescription
print(f"\n{'Surf':>4} {'Radius':>12} {'Thickness':>10} {'Material':>10} {'Conic':>10}")
for i in range(len(lens.surfaces.surfaces)):
    s = lens.surfaces.surfaces[i]
    r = s.geometry.radius
    t = getattr(s.geometry, 'thickness', None)
    if t is None:
        t = getattr(s, 'thickness', 0.0)
    t = float(t) if t is not None else 0.0
    mat = getattr(s, 'material_post', None)
    mat_name = mat.name if mat and hasattr(mat, 'name') else 'air'
    try:
        k = float(s.geometry.conic) if hasattr(s.geometry, 'conic') else 0.0
    except:
        k = 0.0
    r_str = f"{r:.4f}" if abs(r) < 1e6 else "Inf"
    print(f"{i:4d} {r_str:>12} {t:10.4f} {mat_name:>10} {k:10.4f}")

# Edge thicknesses
from optiland.optimization.operand.lens import LensOperand
print(f"\nEdge thicknesses:")
for si in [2, 4]:
    try:
        et = LensOperand.edge_thickness(lens, si)
        print(f"  S{si}: {et:.3f} mm")
    except Exception as e:
        print(f"  S{si}: error ({e})")

# ── Final plots ──
fig1, _ = lens.draw()
fig1.suptitle(f"Telephoto Collimator — f/{fno_f:.1f}, EFL={efl_f:.1f}mm, track={track:.1f}mm",
              fontsize=10, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_coll_final_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"Telephoto Collimator — Spot (merit={merit3:.4f})", fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_coll_final_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
