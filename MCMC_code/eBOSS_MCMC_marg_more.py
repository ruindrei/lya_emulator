## Do MCMC on the eBOSS data
## Marginalized over all params
## Code for comparing to the lyaemu emulator from: https://github.com/sbird/lya_emulator.

import numpy as np
import matplotlib.pyplot as plt


from pathlib import Path
import numpy as np
import h5py


from lya_emulator.lyaemu.likelihood import LikelihoodClass
from cobaya.run import run as cobaya_run



## Make sure the redshift bins match. From 2.6-4.6
## We want to exclude the 2 lower bins for REAL data. 
BASEDIR = "lya_emulator/dtau-48-48/"



L = LikelihoodClass(
    basedir=BASEDIR,
    mean_flux="s",
    max_z=4.6,
    min_z=2.6, ## Start at 2.6
    emulator_class="standard",
    optimise_GP=True,
    emulator_json_file="emulator_params.json",
    emulator_flux_vectors="emulator_flux_vectors_tau1000000.hdf5",
    data_corr=True,
    tau_thresh=1e6,
    use_meant=False,
    traindir="lya_emulator/dtau-48-48/trained_mf",
    HRbasedir=None,
    loo_errors=False,
    sdss="dr14", ## This is the default. Will use the eBOSS DR14 data for the likelihood and the covariance matrix.
)


"""Now let's run MCMC to find the best-fit parameters. """
# Run MCMC to find best-fit LCDM parameters for the simulation data
print("\n" + "="*60)
print("Running MCMC to find best-fit eBOSS (marginalized) parameters...")
print("="*60 + "\n")

# Initialize sim_meant (not used since use_meant=False)
L.sim_meant = None

# Create Cobaya info dict with the data. Since we passed data_power=None, the Likelihood uses the eBOSS dr14 data. 
## Note we don't need to make a raw_data_power array like in the simulation case. 
info = L.make_cobaya_dict(
    data_power=None, ## This will use the default sdss="dr14" data.
    burnin=int(500),
    nsamples=int(200000),
    pscale=20,
    emu_error=True,
    hprior=False,
    oprior=False,
    bhprior=False
)

## For the marginalized run we do not want to specify any of the fixed parameters. 
"""
fixed_params = {
    'dtau0': 0.0,
    'tau0': 1.0,
    'hub': 0.68,
    'herei': 4.0,
    'heref': 2.8,
    'alphaq': 1.7,
    'hireionz': 7.0,
    'bhfeedback': 0.05,
    'omegamh2': 0.1424,
    'a_lls': 0.0,
    'a_dla': 0.0,
    'fSiIII': 0.0
}
for param_name, fixed_value in fixed_params.items():
    info["params"][param_name] = fixed_value
"""

# In this likelihood, "ns" is the emulator's np parameter same thing. 
parameters_of_interest = ["ns", "Ap"]

# Everything else is sampled and marginalized over.
nuisance_parameters = [
    name for name, settings in info["params"].items()
    if name not in parameters_of_interest
    and isinstance(settings, dict)
    and "prior" in settings
]

print("Parameters of interest:", parameters_of_interest)
print("Parameters being marginalized:", nuisance_parameters)

## Set cobaya params.


info.setdefault("sampler", {})

mcmc = info.setdefault("sampler", {}).setdefault("mcmc", {})
## This is not the same thing as the proposed covariance matrix. 
#info["sampler"]["mcmc"]["covmat"] = "lya_emulator/lyaemu/data/boss_dr14_data/Pk1D_cor.dat"
## You could use the prior matrix here, but let cobaya learn the covariance matrix. 
mcmc["measure_speeds"] = True
mcmc["oversample_power"] = 0.4
mcmc["oversample_thin"] = True
mcmc["drag"] = False
mcmc["learn_proposal"] = True
mcmc["max_samples"] = 200000
mcmc["burn_in"] = 500
mcmc["output_every"] = "60s"

info["output"] = "chains_eBOSS_marg_excl_lwr_bns/eBOSS_exclude_lwr_bins"

print("\nCobaya parameter status:")
for name, settings in info["params"].items():
    if isinstance(settings, dict) and "prior" in settings:
        print(f"  SAMPLED: {name:12s} prior={settings['prior']}")
    else:
        print(f"  FIXED/DERIVED: {name:12s} {settings}")


try:
    updated_info, sampler = cobaya_run(info, resume=True)
    print("\nMCMC sampling complete!")
    print("Samples saved to:", info["output"])
except Exception as e:
    print(f"MCMC sampling failed: {e}")

