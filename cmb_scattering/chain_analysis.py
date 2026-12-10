"""MCMC plots for a folder of chains written by the HPC driver (hpc/submit_chains.sh).

A thin wrapper of cmb_lensing.chain_analysis, which reads the same history file names
(`<name>_map_<map_seed>_chain_<chain>_history.txt`) and makes every plot. This module reads
the true parameters and the patch from the folder's submission_settings.txt, gives the
parameters their symbols, and asks for a Gaussian kernel density estimate per map instead of
a normal (inverse-variance) one.

    python -m cmb_scattering.chain_analysis hpc/sampler_output/<out_dir_name> --burn_in 1000

Output, in `<data_dir>/chain_analysis/`:
    <name>/              per parameter: autocorrelation of every sub-chain, its integrated
                         autocorrelation time (IAT), the traces of each map (every sub-chain
                         thinned by its own IAT, then concatenated), the per-map KDE
                         posteriors, the histogram of per-map means and the product of the
                         per-map posteriors
    joint_information/   z_scores.png (product mean, std and z-score with bootstrap errors,
                         the average per-map z-score with its standard error, R-hat), and the
                         chains' covariance, correlation and triangle plots

Only parameters with a true value are analysed: with PySM dust that is r and the frequency
exponent, since the dust amplitudes and knees are not inputs of the simulation (only r for
d12, sampler.parameters_with_truth). The folder of one sky cutout of a run with
--use_cutouts=true, <out_dir_name>/cutout_<k>, works too; cutout_analysis.py compares the
cutouts. A KDE widens
each map's density by its bandwidth (about 10 % in std at 50 thinned samples), so the product
std is somewhat wider than the samples' own.
"""

import argparse
import os
import cmb_lensing.chain_analysis as lensing_chain_analysis
from cmb_scattering.sampler import PARAM_ORDER, parameters_with_truth

#the driver's audit trail in the data folder: one setting per line as name=value
SETTINGS_FILE_NAME = "submission_settings.txt"
#the analysis goes into this subfolder of the data folder
OUTPUT_DIR_NAME = "chain_analysis"
#the data are polarization only (labels the triangle plot)
POLARIZATION = "P"
#the parameters' symbols in plot titles (mathtext, without the enclosing $), in BK18's
#notation for the dust (BICEP/Keck XIII, https://arxiv.org/abs/2110.00483)
PARAM_SYMBOLS = {"dust_amplitude_ee": "A_d^{EE}",
                 "dust_amplitude_bb": "A_d^{BB}",
                 "dust_knee_ee": "\\alpha_d^{EE}",
                 "dust_knee_bb": "\\alpha_d^{BB}",
                 "r": "r",
                 "frequency_exponent": "\\beta_d"}

def read_settings(data_dir):
    """{name: value string} of every name=value line of the folder's submission_settings.txt
    (for a cutout's folder, the one of the run's folder above it)."""
    settings = {}
    settings_path = os.path.join(data_dir, SETTINGS_FILE_NAME)
    if not os.path.exists(settings_path):
        settings_path = os.path.join(os.path.dirname(os.path.abspath(data_dir)), SETTINGS_FILE_NAME)
    with open(settings_path) as settings_file:
        for line in settings_file:
            name, separator, value = line.strip().partition("=")
            if separator:
                settings[name] = value
    return settings

def ground_truth_from_settings(settings):
    """{name: true value} in PARAM_ORDER. PySM dust has no true dust amplitudes or knees, so
    only r and the frequency exponent have one then (sampler.parameters_with_truth)."""
    true_names = parameters_with_truth(settings["dust_model"], settings["pysm_preset"])
    return {name: float(settings[f"{name}_ground"]) for name in PARAM_ORDER if name in true_names}

def main(data_dir, burn_in):
    """Every plot of the chains in data_dir (the output folder of hpc/submit_chains.sh), into
    `<data_dir>/chain_analysis/`, with burn_in iterations removed from the start of every
    sub-chain. Returns cmb_lensing.chain_analysis.main's results dict."""
    settings = read_settings(data_dir)
    #the symbols reach every title through cmb_lensing.chain_analysis.param_symbol
    lensing_chain_analysis.PARAM_SYMBOLS.update(PARAM_SYMBOLS)
    return lensing_chain_analysis.main(data_dir, nside = int(settings["nside"]),
                                       theta_pix = float(settings["theta_pix"]),
                                       noise = float(settings["noise_level"]),
                                       pol = POLARIZATION, burn_in = burn_in,
                                       ground_truth = ground_truth_from_settings(settings),
                                       out_dir = os.path.join(data_dir, OUTPUT_DIR_NAME),
                                       density = lensing_chain_analysis.KDE_DENSITY,
                                       bootstrap_errors = False)

def parse_arguments():
    parser = argparse.ArgumentParser(description = "MCMC plots for a folder of chains written "
                                                   "by hpc/submit_chains.sh")
    parser.add_argument("data_dir", help = "the driver's output folder, "
                                           "hpc/sampler_output/<out_dir_name>")
    parser.add_argument("--burn_in", type = int, required = True,
                        help = "iterations removed from the start of every sub-chain")
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_arguments()
    main(arguments.data_dir, arguments.burn_in)
