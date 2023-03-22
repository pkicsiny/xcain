import pytest
from pathlib import Path
import xobjects as xo
import xtrack as xt
import xpart as xp

import json 
from xcain import laser_interaction as xc

INPUT_DIR = Path(__file__).parent / "input"
CAIN_EXECUTABLE = Path(__file__).parent.parent / "cain_executable" / "cain_compiled.gcc"

EXAMPLE_LASER_PARAMETER = {
        'angle_deg':0,               # in degree
        'pulseE':0.000001,           #laser puse energy [J]
        'sigLrx':1000,                 #/2; % given in [mu m] micro meter like 2 weist w0=28;
        'sigLry':1000,                 #/2; % given in [mu m] micro meter like 2 weist w0=28;
        'laserwl':800,                # laser wavelenth [nm] nano meters
        'sigt':300,                    #pulse length [ps]
        'shifting_laser_x' : 0,  #
        'shifting_laser_y' : 0,  #
        'shifting_laser_s' : 0,  #
        'shifting_laser_t' : 0,  #shifting_laser_t;  %

        'NPH':0, #is Maximum number of laser photons to be absorbed in one process NPH=0 linear, NPH>= 1, use nonlinear formula.

        'N_t_steps':250, #Number of time steps for linear can be 250-300 for non-linear bigger

        #STOKES:  linear [0 0 1]; circular [0 1 0]
        'STOKES_1':0,
        'STOKES_2':0,
        'STOKES_3':1,
    }


def test_conversion(_xparticles, tmp_path):
    particles = _xparticles.copy()
    xc.translate_to_cain(particles, tmp_path)
    (tmp_path/xc.CAIN_BEAM_FILENAME).rename(tmp_path/xc.CAIN_OUTPUT_FILENAME)
    particles = xc.load_cain_files(particles, tmp_path)

    assert particles == _xparticles


def test_run_cain(_xparticles, tmp_path):
    xc.translate_to_cain(_xparticles, tmp_path)
    xc.prepare_cain_input(EXAMPLE_LASER_PARAMETER, _xparticles, 1, tmp_path)
    xc.run_cain(CAIN_EXECUTABLE, tmp_path)

    assert (tmp_path/xc.CAIN_BEAM_FILENAME).exists()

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
