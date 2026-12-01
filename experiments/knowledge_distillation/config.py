"""Grade fixada antes de avaliar o desenvolvimento ou o teste."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42
N_FOLDS = 5
CALIBRATION_FRACTION = 0.20
LAMBDAS = (0., .25, .5, .75, 1.)
FAMILIES = ('categorical', 'gaussian')
AP_GAIN = .01
BOOTSTRAP = 2000
N_BINS = 10
ALPHA = .5
VAR_SMOOTHING = 1e-9
REFERENCE_GROUPS = ('utilizacao', 'atrasos')
