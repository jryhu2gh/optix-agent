"""Insert corrector elements into the working 2-element telephoto - V2.

V1 failed because:
  - Air gaps went negative (surfaces overlapping)
  - BFD exploded to 31mm (total track = 38mm, not 20mm)
  - Corrector/flattener stayed flat (R ~ 1e6)
  - Extreme conics (K = -378)

V2 fixes:
  - Start corrector/flattener with moderate radii (not 1e6)
  - Tighter air gap bounds (min 0.5mm)
  - Add total track constraint via air gap bounds summing to ~20mm
  - Bound conics to [-5, 5]
  - Two-phase: (1) LS on radii+spacings only, (2) LS on radii+conics+spacings

2-element base design (merit=0.043):
  S2: R=9.80, t=2.5, N-LAK9, K=-0.73    (8mm air gap)
  S4: R=-5.47, t=1.5, N-SF11, K=-5.0     (7.9mm BFD)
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

def get_track(lens):
    return sum(
        float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                      getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
        for i in range(1, 10)
    )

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

# ================================================================
# BUILD: 2-element base + 2 inserted correctors
# ================================================================
# Start with moderate curvature (not flat) so optimizer has gradients
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
# Stop
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
# Element 1: positive (from optimized 2-element)
lens.add_surface(index=2, radius=9.80, thickness=2.5, material='N-LAK9', conic=-0.73)
lens.add_surface(index=3, radius=-73.3, thickness=2.5, material='air', conic=0.0)
# CORRECTOR: weak meniscus (N-SK16) - start with slight curvature
lens.add_surface(index=4, radius=50.0, thickness=1.5, material='N-SK16', conic=0.0)
lens.add_surface(index=5, radius=60.0, thickness=4.0, material='air', conic=0.0)
# Element 3: negative (from optimized 2-element)
lens.add_surface(index=6, radius=-5.47, thickness=1.5, material='N-SF11', conic=-5.0)
lens.add_surface(index=7, radius=13.6, thickness=3.0, material='air', conic=0.0)
# FIELD FLATTENER: weak meniscus (N-BK7)
lens.add_surface(index=8, radius=-30.0, thickness=1.0, material='N-BK7', conic=0.0)
lens.add_surface(index=9, radius=-35.0, thickness=3.9, material='air', conic=0.0)
# Image
lens.add_surface(index=10, radius=np.inf, thickness=0.0, material='air')

lens.set_aperture(aperture_type='EPD', value=10.0)
lens.set_field_type(field_type='angle')
lens.add_field(y=0.0)
lens.add_field(y=1.15)
lens.add_field(y=1.637)
lens.add_wavelength(value=0.520, is_primary=True)
lens.update()

efl0 = get_efl(lens)
track0 = get_track(lens)
print(f"Starting: EFL={efl0:.2f}mm, f/{lens.paraxial.FNO():.2f}, track={track0:.1f}mm")
print_rx(lens)

wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

# ================================================================
# STAGE 1: Shape all radii + redistribute spacings (LS)
# Keep conics fixed at starting values first
# ================================================================
print("\n" + "="*60)
print("STAGE 1: Shape radii + spacings (conics fixed)")
print("="*60)

prob1 = OptimizationProblem(lens)
# All 8 curved radii
prob1.add_variable(lens, 'radius', surface_number=2, min_val=7.0, max_val=18.0)
prob1.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-20.0)
prob1.add_variable(lens, 'radius', surface_number=4, min_val=-200.0, max_val=200.0)
prob1.add_variable(lens, 'radius', surface_number=5, min_val=-200.0, max_val=200.0)
prob1.add_variable(lens, 'radius', surface_number=6, min_val=-12.0, max_val=-4.0)
prob1.add_variable(lens, 'radius', surface_number=7, min_val=5.0, max_val=30.0)
prob1.add_variable(lens, 'radius', surface_number=8, min_val=-200.0, max_val=200.0)
prob1.add_variable(lens, 'radius', surface_number=9, min_val=-200.0, max_val=200.0)
# Air gaps - tightly bounded to keep total track ~20mm
# Total air = 0.1 + 2.5 + 4.0 + 3.0 + 3.9 = 13.5mm  (glass = 6.5mm, total = 20mm)
# Allow redistribution but keep each gap positive and total reasonable
prob1.add_variable(lens, 'thickness', surface_number=3, min_val=1.0, max_val=5.0)   # air between elem 1 & corrector
prob1.add_variable(lens, 'thickness', surface_number=5, min_val=1.0, max_val=6.0)   # air between corrector & elem 3
prob1.add_variable(lens, 'thickness', surface_number=7, min_val=1.0, max_val=5.0)   # air between elem 3 & flattener
prob1.add_variable(lens, 'thickness', surface_number=9, min_val=1.5, max_val=6.0)   # BFD

# Operands: EFL + spots + edge thickness
prob1.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob1.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob1.add_operand(operand_type='edge_thickness', min_val=met, weight=0.3,
                      input_data={'optic': lens, 'surface_number': sn})

m0 = prob1.rss()
print(f"Initial: {m0:.4f}")

prev = m0
for i in range(1, 15):
    try:
        opt = optmod.LeastSquares(prob1)
        opt.optimize()
        lens.update()
        m = prob1.rss()
        efl = get_efl(lens)
        track = get_track(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, track={track:.1f}")
        if abs(m - prev) < 0.0003 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i} failed: {e}")
        break

print_rx(lens)

# ================================================================
# STAGE 2: Add conics (LS, bounded)
# ================================================================
print("\n" + "="*60)
print("STAGE 2: Add conics via LS (bounded [-5, 5])")
print("="*60)

prob2 = OptimizationProblem(lens)
# All radii again
prob2.add_variable(lens, 'radius', surface_number=2, min_val=7.0, max_val=18.0)
prob2.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-20.0)
prob2.add_variable(lens, 'radius', surface_number=4, min_val=-200.0, max_val=200.0)
prob2.add_variable(lens, 'radius', surface_number=5, min_val=-200.0, max_val=200.0)
prob2.add_variable(lens, 'radius', surface_number=6, min_val=-12.0, max_val=-4.0)
prob2.add_variable(lens, 'radius', surface_number=7, min_val=5.0, max_val=30.0)
prob2.add_variable(lens, 'radius', surface_number=8, min_val=-200.0, max_val=200.0)
prob2.add_variable(lens, 'radius', surface_number=9, min_val=-200.0, max_val=200.0)
# Spacings
prob2.add_variable(lens, 'thickness', surface_number=3, min_val=1.0, max_val=5.0)
prob2.add_variable(lens, 'thickness', surface_number=5, min_val=1.0, max_val=6.0)
prob2.add_variable(lens, 'thickness', surface_number=7, min_val=1.0, max_val=5.0)
prob2.add_variable(lens, 'thickness', surface_number=9, min_val=1.5, max_val=6.0)
# Conics on front surfaces of each element (bounded tightly)
prob2.add_variable(lens, 'conic', surface_number=2, min_val=-5.0, max_val=2.0)
prob2.add_variable(lens, 'conic', surface_number=4, min_val=-5.0, max_val=5.0)
prob2.add_variable(lens, 'conic', surface_number=6, min_val=-8.0, max_val=2.0)
prob2.add_variable(lens, 'conic', surface_number=8, min_val=-5.0, max_val=5.0)

# Same operands
prob2.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob2.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob2.add_operand(operand_type='edge_thickness', min_val=met, weight=0.3,
                      input_data={'optic': lens, 'surface_number': sn})

print(f"Before: {prob2.rss():.4f}")
prev = prob2.rss()
for i in range(1, 15):
    try:
        opt = optmod.LeastSquares(prob2)
        opt.optimize()
        lens.update()
        m = prob2.rss()
        efl = get_efl(lens)
        track = get_track(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, track={track:.1f}")
        if abs(m - prev) < 0.0003 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i}: {e}")
        break

# ================================================================
# STAGE 3: DualAnnealing on conics only (quick, 100 iter)
# ================================================================
print("\n" + "="*60)
print("STAGE 3: DualAnnealing on conics only (100 iter)")
print("="*60)

prob3 = OptimizationProblem(lens)
prob3.add_variable(lens, 'conic', surface_number=2, min_val=-5.0, max_val=2.0)
prob3.add_variable(lens, 'conic', surface_number=4, min_val=-5.0, max_val=5.0)
prob3.add_variable(lens, 'conic', surface_number=6, min_val=-8.0, max_val=2.0)
prob3.add_variable(lens, 'conic', surface_number=8, min_val=-5.0, max_val=5.0)

prob3.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob3.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob3.add_operand(operand_type='edge_thickness', min_val=met, weight=0.3,
                      input_data={'optic': lens, 'surface_number': sn})

print(f"Before DA: {prob3.rss():.4f}")
opt3 = optmod.DualAnnealing(prob3)
opt3.optimize(maxiter=100)
lens.update()
print(f"After DA: {prob3.rss():.4f}")

# Quick LS polish after DA
for i in range(3):
    optmod.LeastSquares(prob3).optimize()
    lens.update()
print(f"After LS polish: {prob3.rss():.4f}")

# ================================================================
# STAGE 4: Final joint LS polish
# ================================================================
print("\n" + "="*60)
print("STAGE 4: Final joint polish (radii + conics + spacings)")
print("="*60)

prob4 = OptimizationProblem(lens)
# All radii
for sn, lo, hi in [(2,7,18), (3,-200,-20), (4,-200,200), (5,-200,200),
                    (6,-12,-4), (7,5,30), (8,-200,200), (9,-200,200)]:
    prob4.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)
# Spacings
prob4.add_variable(lens, 'thickness', surface_number=3, min_val=1.0, max_val=5.0)
prob4.add_variable(lens, 'thickness', surface_number=5, min_val=1.0, max_val=6.0)
prob4.add_variable(lens, 'thickness', surface_number=7, min_val=1.0, max_val=5.0)
prob4.add_variable(lens, 'thickness', surface_number=9, min_val=1.5, max_val=6.0)
# Conics
for sn in [2, 4, 6, 8]:
    prob4.add_variable(lens, 'conic', surface_number=sn, min_val=-5.0, max_val=5.0)

prob4.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob4.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob4.add_operand(operand_type='edge_thickness', min_val=met, weight=0.3,
                      input_data={'optic': lens, 'surface_number': sn})

print(f"Before: {prob4.rss():.4f}")
prev = prob4.rss()
for i in range(1, 10):
    try:
        opt = optmod.LeastSquares(prob4)
        opt.optimize()
        lens.update()
        m = prob4.rss()
        efl = get_efl(lens)
        track = get_track(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, track={track:.1f}")
        if abs(m - prev) < 0.0003 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i}: {e}")
        break

# ================================================================
# FINAL
# ================================================================
efl_f = get_efl(lens)
fno_f = lens.paraxial.FNO()
track = get_track(lens)
merit_final = prob4.rss()

print(f"\n{'='*60}")
print(f"4-ELEMENT TELEPHOTO (inserted v2) - FINAL")
print(f"{'='*60}")
print(f"EFL:             {efl_f:.2f} mm")
print(f"f/number:        f/{fno_f:.2f}")
print(f"Total track:     {track:.2f} mm")
print(f"Telephoto ratio: {track/efl_f:.3f}")
print(f"Merit:           {merit_final:.4f}")
print_rx(lens)

from optiland.optimization.operand.lens import LensOperand
for si in [2, 4, 6, 8]:
    try:
        et = float(np.asarray(LensOperand.edge_thickness(lens, si)).flat[0])
        print(f"Edge S{si}: {et:.3f} mm")
    except:
        pass

# Plots
fig1, _ = lens.draw()
fig1.suptitle(f"4-Elem Telephoto v2 - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
              f"track={track:.1f}mm", fontsize=9, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_4elem_v2_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"4-Elem Telephoto v2 Spot (merit={merit_final:.4f})",
              fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_4elem_v2_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
