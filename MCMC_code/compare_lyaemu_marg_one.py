## Compare_lyaemu.py with marginalized params:


## Code for comparing to the lyaemu emulator from: https://github.com/sbird/lya_emulator.

import numpy as np
import matplotlib.pyplot as plt


from pathlib import Path
import numpy as np
import h5py

## The likelihood class is the full likelihood, not the compressed parameters. 
from lya_emulator.lyaemu.likelihood import LikelihoodClass
from cobaya.run import run as cobaya_run
from fake_spectra import spectra as fs
from fake_spectra.fluxstatistics import obs_mean_tau



## Make sure the redshift bins match. From 2.2-4.6
BASEDIR = "lya_emulator/dtau-48-48/"


## For the simulation data, we can use the lower 2.2,2.4 redshift bins, we probably want to exclude them from the eBOSS data, though. 
L = LikelihoodClass(
    basedir=BASEDIR,
    mean_flux="s",
    max_z=4.6,
    min_z=2.2,
    emulator_class="standard",
    optimise_GP=True, ## Required for emulator uncertainties.
    emulator_json_file="emulator_params.json",
    emulator_flux_vectors="emulator_flux_vectors_tau1000000.hdf5",
    data_corr=True,
    tau_thresh=1e6,
    use_meant=False,
    traindir="lya_emulator/dtau-48-48/trained_mf",
    HRbasedir=None, 
    loo_errors=False, ## Don't need leave-one-out. 
    sdss="dr14",
)

#print(L.get_pnames())



## We need z=2.2-4.6 spectra in increments of 0.2 so we have 13 redshift bins.

## File directories
## Change the input on line 96 to the desired spectra data. 
## Spectra are about 7-8 GB folders. 
geff_one_basedir = "Geff_-1.707"
geff_one_basedir_alt = "/project2/glusevi_339/indrei/Geff_-1.707/output" ## I have PART_000 to PART_014 but we need to exclude the first 2 redshift bins. SO PART_002 to PART_014 is the correct range. 
geff_three_basedir = "Geff_-3.5"
geff_four_basedir = "Geff_-4.477"
lcdm_basedir = "LCDM_sim"

## load in the flux power spectrum for the simulation data. 
def load_spectra_flux_power(num, base, z, tau_thresh=1e6):
    spec = fs.Spectra(
        num=int(num),
        base=base,
        cofm=None,
        axis=None,
        reload_file=False,
        savefile="lya_forest_spectra_grid_240.hdf5",
        res=10.0,
    )
    mean_flux = np.exp(-obs_mean_tau(z)) ## Enforce a mean_flux rescaling for each redshift. 
    ks, fp = spec.get_flux_power_1D(mean_flux_desired=mean_flux, tau_thresh=tau_thresh)
    if np.any(np.diff(ks) < 0):
        order = np.argsort(ks)
        ks = ks[order]
        fp = fp[order]
    return ks, fp ## Basic ks and flux power in velocity units. 


## Takes the simulation data and converts it to the emulator order and format so it can be inputted as a data_power argument to the likelihood.
def make_emulator_data_power(base, L, spec_start=2, spec_end=14, tau_thresh=1e6): ## PARTS 2-14 means redshifts 4.6 to 2.2. 
    # L.zout is already the emulator redshift order, descending from 4.6 to 2.2.
    
    z_values = L.zout
    spec_numbers = np.arange(spec_start, spec_end + 1)
    assert len(z_values) == len(spec_numbers), "Need exactly one spectrum per emulator redshift bin"

    data_power = np.zeros((len(z_values), len(L.kf)))
    for i, (num, z) in enumerate(zip(spec_numbers, z_values)):
        ## Interpolate the simulation flux power onto the emulator k-grid.
        ks, fp = load_spectra_flux_power(num, base, z, tau_thresh=tau_thresh)
        data_power[i] = np.interp(L.kf, ks, fp, left=fp[0], right=fp[-1]) 
    return data_power ## This is the simulation flux power input to the emulator likelihood.

## Input the simulation data into the emulator likelihood and create the data_power array in the correct order and shape.
raw_data_power = make_emulator_data_power(geff_one_basedir, L, spec_start=2, spec_end=14, tau_thresh=1e6) 
print("Converted raw spectra to emulator data_power shape:", raw_data_power.shape)
print("Emulator redshift order (L.zout):", L.zout)
print("Emulator k-grid length:", len(L.kf))


"""Run MCMC to find the best-fit parameters. """
# Run MCMC to find best-fit LCDM parameters for the simulation data
print("\n" + "="*60)
print("Running MCMC to find best-fit LCDM parameters...")
print("="*60 + "\n")

# Initialize sim_meant (not used since use_meant=False) Only fit the flux-power spectrum, not the mean flux. Need to set this or it gives an error. 
L.sim_meant = None

# Create Cobaya info dict with the raw data
info = L.make_cobaya_dict(
    data_power=raw_data_power,
    burnin=int(500), ## I choose a small burn-in, mainly because I can remove more burn-in samples from the chain later. 
    nsamples=int(200000),
    pscale=20,
    emu_error=True, ## INCLUDE EMU ERROR
    hprior=False,
    oprior=False,
    bhprior=False
)


## This code runs over all 14 parameters. For fixing everything but Ap and ns, these are the correct simulation parameters. 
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

# In this likelihood, "ns" is the emulator's np, same thing with no running. 
parameters_of_interest = ["ns", "Ap"]

# Everything else is sampled and marginalized over.
## Print out the nuisance parameters to make sure that I'm not fixing any of them, and it will also output the emulator priors. 
nuisance_parameters = [
    name for name, settings in info["params"].items()
    if name not in parameters_of_interest
    and isinstance(settings, dict)
    and "prior" in settings
]

print("Parameters of interest:", parameters_of_interest)
print("Parameters being marginalized:", nuisance_parameters)


## Set up the MCMC
mcmc = info.setdefault("sampler", {}).setdefault("mcmc", {})
## This is not the same thing as the proposed covariance matrix. 
#info["sampler"]["mcmc"]["covmat"] = "lya_emulator/lyaemu/data/boss_dr14_data/Pk1D_cor.dat" Don't do this. 
## Let cobaya learn the updated covariance matrix from the chain. 
## NOTE: The default for the likelihood is to include the eBOSS dr14 "sdss" data covariance matrix + the emulator error covariance matrix.
## This is a default that is in the Likelihood class, on line 125 in likelihood.py. 
mcmc["measure_speeds"] = True
mcmc["oversample_power"] = 0.4
mcmc["oversample_thin"] = True
mcmc["drag"] = False
mcmc["learn_proposal"] = True
mcmc["max_samples"] = 200000
mcmc["burn_in"] = 500
mcmc["output_every"] = "60s"

info["output"] = "chains_geff_one/geff_one_marg"

try:
    updated_info, sampler = cobaya_run(info, resume=True) #allow_changes=True NOTE: Sometimes if you restart the chain on another node it will not resume properly,
                                                          ## This is because different nodes have very slight numerical differences in the power spectra (on the order of 1e-14 to 1e-16 I've checked)
                                                          ## IF this occurs, you can use allow_changes=True and it will resume the chain, the numerical differences will not matter. 
                                                          ## Can also use debug=True to see what the difference is and how small it is. 
    print("\nMCMC sampling complete!")
    print("Samples saved to:", info["output"])
except Exception as e:
    print(f"MCMC sampling failed: {e}")
