"""Insert corrector elements into the working 2-element telephoto - V3.

V2 lessons:
  - Stage 3 (DA + LS polish on conics) reached merit=0.0369
  - Stage 4 (joint LS with trf solver) WORSENED it to 0.0674
  - Corrector stayed nearly flat (R ~ 50mm) - not contributing
  - trf solver with 16 vars / 13 residuals is unstable

V3 strategy:
  - Start corrector with shorter radii (stronger curvature)
  - Only use LeastSquares with bounds ignored (lm method)
  - Split into: (1) shape radii, (2) refine conics, (3) gentle joint polish
  - Keep conics bounded to [-3, 3] to prevent extreme values
  - After DA, do joint polish but with lm method (ignoring bounds)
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

def make_operands(prob, lens, ns, wl):
    """Standard operands: EFL + spots + edge thickness."""
    prob.add_operand(operand_type='f2', target=35.0, weight=20.0,
                     input_data={'optic': lens})
    for hy in [0.0, 0.2, 0.4, 0.6, 0.7, 0.85, 0.95, 1.0]:
        prob.add_operand(operand_type='rms_spot_size', target=0.0, weight=1.0,
                         input_data={'optic': lens, 'Hx': 0.0, 'Hy': hy,
                                     'wavelength': wl, 'num_rays': 6,
                                     'surface_number': ns - 1})
    for sn, met in [(2, 0.8), (4, 0.3), (6, 0.3), (8, 0.3)]:
        prob.add_operand(operand_type='edge_thickness', min_val=met, weight=0.3,
                         input_data={'optic': lens, 'surface_number': sn})

# ================================================================
# BUILD
# ================================================================
lens = Optic()
lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')
lens.add_surface(index=1, radius=np.inf, thickness=0.1, material='air', is_stop=True, conic=0.0)
# Element 1: positive (from best 2-element: R=9.80, K=-0.73)
lens.add_surface(index=2, radius=9.80, thickness=2.5, material='N-LAK9', conic=-0.73)
lens.add_surface(index=3, radius=-73.3, thickness=2.5, material='air', conic=0.0)
# CORRECTOR: meniscus with moderate curvature (N-SK16)
lens.add_surface(index=4, radius=25.0, thickness=1.5, material='N-SK16', conic=0.0)
lens.add_surface(index=5, radius=30.0, thickness=4.0, material='air', conic=0.0)
# Element 3: negative (from best 2-element: R=-5.47, K=-5.0)
lens.add_surface(index=6, radius=-5.47, thickness=1.5, material='N-SF11', conic=-3.0)
lens.add_surface(index=7, radius=13.6, thickness=3.0, material='air', conic=0.0)
# FIELD FLATTENER: meniscus (N-BK7) near image
lens.add_surface(index=8, radius=-15.0, thickness=1.0, material='N-BK7', conic=0.0)
lens.add_surface(index=9, radius=-20.0, thickness=3.9, material='air', conic=0.0)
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
# STAGE 1: Shape all radii + spacings (conics from 2-elem fixed)
# 12 variables, 13 operands -> lm method works
# ================================================================
print("\n" + "="*60)
print("STAGE 1: Shape radii + spacings (12 vars, lm method)")
print("="*60)

prob1 = OptimizationProblem(lens)
# 8 radii
prob1.add_variable(lens, 'radius', surface_number=2, min_val=7.0, max_val=18.0)
prob1.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-20.0)
prob1.add_variable(lens, 'radius', surface_number=4, min_val=-100.0, max_val=100.0)
prob1.add_variable(lens, 'radius', surface_number=5, min_val=-100.0, max_val=100.0)
prob1.add_variable(lens, 'radius', surface_number=6, min_val=-12.0, max_val=-4.0)
prob1.add_variable(lens, 'radius', surface_number=7, min_val=5.0, max_val=30.0)
prob1.add_variable(lens, 'radius', surface_number=8, min_val=-100.0, max_val=100.0)
prob1.add_variable(lens, 'radius', surface_number=9, min_val=-100.0, max_val=100.0)
# 4 air gaps
prob1.add_variable(lens, 'thickness', surface_number=3, min_val=1.0, max_val=5.0)
prob1.add_variable(lens, 'thickness', surface_number=5, min_val=1.0, max_val=6.0)
prob1.add_variable(lens, 'thickness', surface_number=7, min_val=1.0, max_val=5.0)
prob1.add_variable(lens, 'thickness', surface_number=9, min_val=1.5, max_val=6.0)
# = 12 vars

make_operands(prob1, lens, ns, wl)  # 13 operands

m0 = prob1.rss()
print(f"Initial: {m0:.4f}")

prev = m0
for i in range(1, 20):
    try:
        opt = optmod.LeastSquares(prob1)
        opt.optimize()
        lens.update()
        m = prob1.rss()
        efl = get_efl(lens)
        track = get_track(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, track={track:.1f}")
        if abs(m - prev) < 0.0002 or m < 0.005:
            break
        prev = m
    except Exception as e:
        print(f"  Pass {i} failed: {e}")
        break

print_rx(lens)

# ================================================================
# STAGE 2: DA on conics only (4 vars, fast)
# ================================================================
print("\n" + "="*60)
print("STAGE 2: DualAnnealing on conics (4 vars, 150 iter)")
print("="*60)

prob2 = OptimizationProblem(lens)
prob2.add_variable(lens, 'conic', surface_number=2, min_val=-3.0, max_val=1.0)
prob2.add_variable(lens, 'conic', surface_number=4, min_val=-3.0, max_val=3.0)
prob2.add_variable(lens, 'conic', surface_number=6, min_val=-8.0, max_val=1.0)
prob2.add_variable(lens, 'conic', surface_number=8, min_val=-3.0, max_val=3.0)
make_operands(prob2, lens, ns, wl)

print(f"Before DA: {prob2.rss():.4f}")
opt2 = optmod.DualAnnealing(prob2)
opt2.optimize(maxiter=150)
lens.update()
print(f"After DA: {prob2.rss():.4f}")

# LS polish on conics
for i in range(5):
    optmod.LeastSquares(prob2).optimize()
    lens.update()
print(f"After LS polish: {prob2.rss():.4f}")
print_rx(lens)

# ================================================================
# STAGE 3: Joint LS polish (radii + conics, 12 vars for lm)
# Use only the 8 radii + 4 conics = 12 vars (skip thicknesses)
# This lets lm work with 12 vars < 13 residuals
# ================================================================
print("\n" + "="*60)
print("STAGE 3: Joint LS polish (8 radii + 4 conics = 12 vars)")
print("="*60)

prob3 = OptimizationProblem(lens)
prob3.add_variable(lens, 'radius', surface_number=2, min_val=7.0, max_val=18.0)
prob3.add_variable(lens, 'radius', surface_number=3, min_val=-200.0, max_val=-20.0)
prob3.add_variable(lens, 'radius', surface_number=4, min_val=-100.0, max_val=100.0)
prob3.add_variable(lens, 'radius', surface_number=5, min_val=-100.0, max_val=100.0)
prob3.add_variable(lens, 'radius', surface_number=6, min_val=-12.0, max_val=-4.0)
prob3.add_variable(lens, 'radius', surface_number=7, min_val=5.0, max_val=30.0)
prob3.add_variable(lens, 'radius', surface_number=8, min_val=-100.0, max_val=100.0)
prob3.add_variable(lens, 'radius', surface_number=9, min_val=-100.0, max_val=100.0)
prob3.add_variable(lens, 'conic', surface_number=2, min_val=-3.0, max_val=1.0)
prob3.add_variable(lens, 'conic', surface_number=4, min_val=-3.0, max_val=3.0)
prob3.add_variable(lens, 'conic', surface_number=6, min_val=-8.0, max_val=1.0)
prob3.add_variable(lens, 'conic', surface_number=8, min_val=-3.0, max_val=3.0)
# = 12 vars, 13 operands -> lm works

make_operands(prob3, lens, ns, wl)

print(f"Before: {prob3.rss():.4f}")
prev = prob3.rss()
for i in range(1, 10):
    try:
        opt = optmod.LeastSquares(prob3)
        opt.optimize()
        lens.update()
        m = prob3.rss()
        efl = get_efl(lens)
        track = get_track(lens)
        print(f"  Pass {i}: merit={m:.4f}, EFL={efl:.2f}, track={track:.1f}")
        if abs(m - prev) < 0.0002 or m < 0.005:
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
merit_final = prob3.rss()

print(f"\n{'='*60}")
print(f"4-ELEMENT TELEPHOTO (inserted v3) - FINAL")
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
fig1.suptitle(f"4-Elem Telephoto v3 - f/{fno_f:.1f}, EFL={efl_f:.1f}mm, "
              f"track={track:.1f}mm", fontsize=9, y=1.02)
fig1.savefig(os.path.join(out_dir, "telephoto_4elem_v3_layout.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig1)

from optiland.analysis.spot_diagram import SpotDiagram
spot = SpotDiagram(lens)
fig2, _ = spot.view()
fig2.suptitle(f"4-Elem Telephoto v3 Spot (merit={merit_final:.4f})",
              fontsize=10, y=1.02)
fig2.savefig(os.path.join(out_dir, "telephoto_4elem_v3_spot.png"),
             dpi=150, bbox_inches='tight')
plt.close(fig2)

print(f"\nPlots saved to {out_dir}")
print("Done.")
