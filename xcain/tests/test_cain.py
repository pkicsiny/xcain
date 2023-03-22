import pytest
from pathlib import Path
import xobjects as xo
import xtrack as xt
import xpart as xp

import json 
from xcain import laser_interaction as xc

INPUT_DIR = Path(__file__).parent / "input"
CAIN_EXECUTABLE = Path(__file__).parent.parent / "cain_executable" / "cain_compiled.gcc"

def test_conversion(_xparticles, tmp_path):
    particles = _xparticles.copy()
    xc.translate_to_cain(particles, tmp_path)
    (Path(tmp_path)/xc.CAIN_BEAM_FILENAME).rename(xc.CAIN_OUTPUT_FILENAME)
    particles = xc.load_cain_files(particles, tmp_path)

    assert particles == _xparticles

@pytest.fixture()
def _xparticles():

    gamma = 357143.591000950953458

    bunch_intensity = 2.37e11
    sigma_z = 2.8*10**-3
    n_part = int(1e4)
    nemitt_x =  1.49e-9*gamma
    nemitt_y = 2.98e-12*gamma
    filename=INPUT_DIR/'nottapered_t_b1_thin_rf'
    with open(f'{filename}.json', 'r', encoding='utf-8') as fid:
        loaded_dct = json.load(fid)
    line = xt.Line.from_dict(loaded_dct)
    context = xo.ContextCpu()
    p0 = xp.Particles(mass0=xp.ELECTRON_MASS_EV, q0=1, p0c=182.5e9, x=0, y=0)
    line.particle_ref = p0
    cputracker = xt.Tracker(_context=context , line=line)
    cputracker.configure_radiation(model='mean')
    cputracker.compensate_radiation_energy_loss()

    particles = xp.generate_matched_gaussian_bunch(
         num_particles=n_part, total_intensity_particles=bunch_intensity,
         nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
         tracker=cputracker)
    yield particles
