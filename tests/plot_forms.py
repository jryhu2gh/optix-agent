"""Generate cross-section layouts for all design forms."""
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optiland.optic import Optic

forms_dir = os.path.join(os.path.dirname(__file__), '..', 'src', 'optix', 'design_forms')
out_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'plots')

form_files = [
    'cooke_triplet.json', 'tessar.json', 'double_gauss.json',
    'petzval.json', 'telephoto.json', 'retrofocus.json',
]

for fname in form_files:
    with open(os.path.join(forms_dir, fname)) as f:
        form = json.load(f)

    name = form['name']
    print(f"Building {name}...")

    lens = Optic()
    lens.add_surface(index=0, radius=np.inf, thickness=np.inf, material='air')

    stop_idx = None
    surfaces = form['surfaces']
    for i, s in enumerate(surfaces):
        r = s['radius']
        t = s['thickness'] if s['thickness'] is not None else 40.0
        mat = s.get('material') or 'air'
        lens.add_surface(index=i + 1, radius=r, thickness=t, material=mat, conic=0.0)
        if s.get('is_stop'):
            stop_idx = i + 1

    ns = len(surfaces)
    lens.add_surface(index=ns + 1, radius=np.inf, thickness=0.0, material='air')

    if stop_idx:
        lens.surfaces.surfaces[stop_idx].is_stop = True
    else:
        lens.surfaces.surfaces[1].is_stop = True

    lens.set_aperture(aperture_type=form.get('aperture_type', 'EPD'),
                      value=form['aperture_value'])
    lens.set_field_type(field_type=form.get('field_type', 'angle'))
    for fd in form['fields']:
        lens.add_field(y=fd['Hy'])
    for wl in form['wavelengths']:
        lens.add_wavelength(value=wl, is_primary=(wl == form['wavelengths'][1]))

    lens.update()

    fig, _ = lens.draw()
    disp = form['display_name']
    fno = form['fno']
    efl = form['efl']
    ne = form['num_elements']
    fig.suptitle(f"{disp} (f/{fno}, EFL={efl}mm, {ne} elements)", fontsize=12, y=1.02)
    out_path = os.path.join(out_dir, f"form_{name}.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Saved {out_path}")
    matplotlib.pyplot.close(fig)

print("All done")
