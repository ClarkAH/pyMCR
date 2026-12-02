SETUP = """# --- Setup (the same in every notebook) ---------------------------------------
import os, sys, time, logging
sys.path.insert(0, os.path.abspath(os.path.join('..', '..')))  # use the pyMCR in this repository

import numpy as np                 # arrays and maths
import matplotlib.pyplot as plt    # plotting
import cu_tpr_simulation as sim    # the simulated example experiment (file in this folder)
import pymcr

# pyMCR reports progress through Python's logging system. Show only warnings.
# (This must come after 'import pymcr', which sets its own level.)
logging.getLogger('pymcr').setLevel(logging.WARNING)
plt.rcParams.update({'figure.dpi': 90, 'axes.grid': True, 'grid.alpha': 0.3})"""

MCR_SETTINGS_NOTE = """> **About the McrAR settings used below.** By default McrAR stops early, e.g. as soon as the
> error goes up. In these notebooks we usually set `tol_increase=None, tol_n_increase=None,
> tol_n_above_min=None, tol_err_change=None` so that every fit runs exactly `max_iter`
> iterations. pyMCR always keeps the best iteration (`C_opt_`, `ST_opt_`), so this only costs
> time, and it makes comparisons between methods fair."""
