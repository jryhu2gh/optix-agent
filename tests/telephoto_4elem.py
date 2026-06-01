"""4-element telephoto collimator: EFL=35mm, track~20mm, EPD=10mm, 520nm.

Topology: + corrector - field_flattener
  1. Strong positive (N-LAK9) -- main power
  2. Weak corrector (N-SK16) -- placed mid-group for coma correction
  3. Strong negative (N-SF11) -- telephoto compression
  4. Field flattener (N-BK7) -- near source, corrects astigmatism

Total track budget: 20mm
  Stop gap: 0.1mm
  Elem 1: 2.5mm glass
  Air 1: 2.5mm
  Elem 2: 1.5mm glass (corrector)
  Air 2: 3.0mm
  Elem 3: 1.5mm glass
  Air 3: 2.5mm
  Elem 4: 1.0mm glass (field flattener)
  BFD: 5.4mm
  = 20.0mm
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

# ================================================================
# BUILD 4-ELEMENT SYSTEM
# ================================================================
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
# Stop
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
# Elem 1: positive (N-LAK9) - main power
lens.add_surface(index=2, radius=10.0, thickness=2.5, material='N-LAK9', conic=-0.5)
lens.add_surface(index=3, radius=-70.0, thickness=2.0, material='air', conic=0.0)
# Elem 2: corrector (N-SK16, n=1.62) - weak, for coma
lens.add_surface(index=4, radius=30.0, thickness=1.5, material='N-SK16', conic=0.0)
lens.add_surface(index=5, radius=20.0, thickness=2.5, material='air', conic=0.0)
# Elem 3: negative (N-SF11) - telephoto
lens.add_surface(index=6, radius=-6.0, thickness=1.5, material='N-SF11', conic=-3.0)
lens.add_surface(index=7, radius=15.0, thickness=2.5, material='air', conic=0.0)
# Elem 4: field flattener (N-BK7) - near source
lens.add_surface(index=8, radius=-20.0, thickness=1.0, material='N-BK7', conic=0.0)
lens.add_surface(index=9, radius=-25.0, thickness=4.4, material='air', conic=0.0)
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
track0 = sum(
    float(getattr(lens.surfaces.surfaces[i].geometry, 'thickness',
                  getattr(lens.surfaces.surfaces[i], 'thickness', 0.0)) or 0.0)
    for i in range(1, 10)
)
print(f"4-element start: EFL={efl0:.2f}mm, f/{lens.paraxial.FNO():.2f}, track={track0:.1f}mm")

# ================================================================
# STAGE 1: Full LeastSquares
# ================================================================
print("\n" + "="*60)
print("STAGE 1: LeastSquares (all radii + spacings + key conics)")
print("="*60)

wl = lens.wavelengths.primary_wavelength.value
ns = len(lens.surfaces.surfaces)

prob1 = OptimizationProblem(lens)

# Variables: 8 radii + 4 air gaps + 3 conics = 15 vars
for sn, lo, hi in [(2, 6, 20), (3, -200, -15)]:
    prob1.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)
for sn, lo, hi in [(4, -100, 100), (5, -100, 100)]:
    prob1.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)
for sn, lo, hi in [(6, -15, -4), (7, 4, 30)]:
    prob1.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)
for sn, lo, hi in [(8, -100, 100), (9, -100, 100)]:
    prob1.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)

# Air gaps (keep glass thicknesses fixed)
prob1.add_variable(lens, 'thickness', surface_number=3, min_val=0.5, max_val=6.0)   # air 1
prob1.add_variable(lens, 'thickness', surface_number=5, min_val=0.5, max_val=6.0)   # air 2
prob1.add_variable(lens, 'thickness', surface_number=7, min_val=0.5, max_val=6.0)   # air 3
prob1.add_variable(lens, 'thickness', surface_number=9, min_val=1.0, max_val=8.0)   # BFD

# Conics on key surfaces
prob1.add_variable(lens, 'conic', surface_number=2, min_val=-3.0, max_val=1.0)
prob1.add_variable(lens, 'conic', surface_number=6, min_val=-10.0, max_val=2.0)
prob1.add_variable(lens, 'conic', surface_number=8, min_val=-10.0, max_val=10.0)

# Operands
prob1.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob1.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob1.add_operand(operand_type='edge_thickness', min_val=met, weight=0.5,
                      input_data={'optic': lens, 'surface_number': sn})

m0 = prob1.rss()
print(f"Initial merit: {m0:.4f}")

prev = m0
for i in range(1, 12):
    try:
        opt = optmod.LeastSquares(prob1)
        opt.optimize()
        lens.update()
        m = prob1.rss()
        efl = get_efl(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}")
        if abs(m - prev) < 0.0003 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i} failed: {e}")
        break

# ================================================================
# STAGE 2: DualAnnealing on conics
# ================================================================
print("\n" + "="*60)
print("STAGE 2: DualAnnealing on all conics")
print("="*60)

prob2 = OptimizationProblem(lens)
for sn in [2, 3, 4, 5, 6, 7, 8, 9]:
    prob2.add_variable(lens, 'conic', surface_number=sn, min_val=-15.0, max_val=15.0)
prob2.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob2.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob2.add_operand(operand_type='edge_thickness', min_val=met, weight=0.5,
                      input_data={'optic': lens, 'surface_number': sn})

print(f"Before DA: {prob2.rss():.4f}")
opt2 = optmod.DualAnnealing(prob2)
opt2.optimize()
lens.update()
print(f"After DA: {prob2.rss():.4f}")

# ================================================================
# STAGE 3: Final LS polish
# ================================================================
print("\n" + "="*60)
print("STAGE 3: Final LS polish (radii + conics)")
print("="*60)

prob3 = OptimizationProblem(lens)
for sn, lo, hi in [(2, 6, 20), (3, -200, -15), (4, -100, 100), (5, -100, 100),
                    (6, -15, -4), (7, 4, 30), (8, -100, 100), (9, -100, 100)]:
    prob3.add_variable(lens, 'radius', surface_number=sn, min_val=lo, max_val=hi)
for sn in [2, 4, 6, 8]:
    prob3.add_variable(lens, 'conic', surface_number=sn, min_val=-10.0, max_val=10.0)
prob3.add_operand(operand_type='f2', target=35.0, weight=20.0,
                  input_data={'optic': lens})
for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
    prob3.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                      input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                  'wavelength': wl, 'num_rays': 6,
                                  'surface_number': ns - 1})
for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
    prob3.add_operand(operand_type='edge_thickness', min_val=met, weight=0.5,
                      input_data={'optic': lens, 'surface_number': sn})

print(f"Before: {prob3.rss():.4f}")
prev = prob3.rss()
for i in range(1, 8):
    try:
        opt = optmod.LeastSquares(prob3)
        opt.optimize()
        lens.update()
        m = prob3.rss()
        print(f"  Pass {i}: merit={m:.4f}, EFL={get_efl(lens):.2f}")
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
    for i in range(1, 10)
)
merit_final = prob3.rss()

print(f"\n{'='*60}")
print(f"4-ELEMENT TELEPHOTO COLLIMATOR - FINAL")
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

# -- Plots --
fig1, _ = lens.draw()
fig1.suptitle(f"4-Elem Telephoto - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
              f"track={track:.1f}mm", fontsize=9, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_4elem_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"4-Elem Telephoto Spot (merit={merit_final:.4f})",
              fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_4elem_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
