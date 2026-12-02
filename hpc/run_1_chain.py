"""One MCMC chain on one simulated map: the program each run_1_chain.sh job runs.

submit_chains.sh passes every setting as --<name> <value>. The job simulates the data set of
its map (simulate_data with seed map_seed), runs one chain of the chosen sampler on it with
seed chain_seed, and appends the samples of every sampled parameter, and the log-posterior,
to text files in out_dir, one line per iteration:

    <out_dir>/<name>_map_<map_seed>_chain_<chain>_history.txt

When the chain ends it writes map_<map_seed>_chain_<chain>_summary.txt next to them, with
the starting point, the acceptance rates and the run time.

A sampled parameter whose --<name>_init is "random" starts from a draw from its prior (seeded
by chain_seed): uniform in its prior box, or for frequency_exponent its Gaussian prior
truncated to the box. A parameter that is not sampled stays at --<name>_ground unless an
explicit --<name>_init is given.
"""

import argparse
import os
import socket
import time
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.stats import truncnorm
from cmb_scattering.instrument import apodized_border_mask, gaussian_beam
from cmb_scattering.likelihoods import (FREQUENCY_EXPONENT_PRIOR_MEAN,
                                        FREQUENCY_EXPONENT_PRIOR_WIDTH,
                                        log_scattering_coefficients)
from cmb_scattering.sampler import (LOGPOSTERIOR_NAME, PARAM_BOUNDS, PARAM_ORDER,
                                    PYSM_TRUE_PARAMS, SCATTERING_PARAM_ORDER,
                                    sample_gaussian_posterior, sample_scattering_posterior)
from cmb_scattering.simulate_dust import GAUSSIAN_DUST, simulate_data

#the two samplers a job can run: sampler.sample_gaussian_posterior and
#sampler.sample_scattering_posterior
GAUSSIAN_SAMPLER = "gaussian"
SCATTERING_SAMPLER = "scattering"
SAMPLERS = (GAUSSIAN_SAMPLER, SCATTERING_SAMPLER)
HISTORY_FILE_PATTERN = "{name}_map_{map_seed}_chain_{chain}_history.txt"
SUMMARY_FILE_PATTERN = "map_{map_seed}_chain_{chain}_summary.txt"
#both dust knees share one prior box, whose edges are these two settings
KNEE_NAMES = ("dust_knee_ee", "dust_knee_bb")
#the --<name>_init value that asks for a starting point drawn from the prior
RANDOM_INIT = "random"

def true_or_false(value):
    #"true" / "false" from submit_chains.sh
    return value.lower() == "true"

def draw_from_prior(name, bounds, rng):
    """One draw from the prior of parameter `name`: uniform in its flat box, except the
    frequency exponent, whose Gaussian prior (likelihoods.frequency_exponent_logprior) is
    truncated to the box."""
    low, high = bounds
    if name == "frequency_exponent":
        #truncnorm takes the box in units of the width, measured from the mean
        return float(truncnorm.rvs((low - FREQUENCY_EXPONENT_PRIOR_MEAN) / FREQUENCY_EXPONENT_PRIOR_WIDTH,
                                   (high - FREQUENCY_EXPONENT_PRIOR_MEAN) / FREQUENCY_EXPONENT_PRIOR_WIDTH,
                                   loc = FREQUENCY_EXPONENT_PRIOR_MEAN,
                                   scale = FREQUENCY_EXPONENT_PRIOR_WIDTH, random_state = rng))
    return float(rng.uniform(low, high))

def parse_arguments():
    parser = argparse.ArgumentParser(description = "Run one chain on one simulated map.")
    parser.add_argument("--map_seed", type = int)
    parser.add_argument("--chain", type = int)
    parser.add_argument("--chain_seed", type = int)
    parser.add_argument("--out_dir", type = str)
    #the data
    parser.add_argument("--nside", type = int)
    parser.add_argument("--theta_pix", type = float)
    parser.add_argument("--noise_level", type = float)
    parser.add_argument("--dust_model", type = str)
    parser.add_argument("--pysm_preset", type = str)
    parser.add_argument("--use_mask", type = true_or_false)
    parser.add_argument("--mask_taper_fraction", type = float)
    parser.add_argument("--use_beam", type = true_or_false)
    parser.add_argument("--beam_fwhm_arcmin", type = float)
    #the sampler
    parser.add_argument("--sampler", type = str, choices = SAMPLERS)
    parser.add_argument("--gaussian_dust_prior", type = true_or_false)
    parser.add_argument("--scattering_width", type = float)
    parser.add_argument("--num_iterations", type = int)
    parser.add_argument("--log_every", type = int)
    parser.add_argument("--hmc_num_steps", type = int)
    parser.add_argument("--hmc_step_size", type = float)
    parser.add_argument("--dust_knee_min", type = float)
    parser.add_argument("--dust_knee_max", type = float)
    for name in PARAM_ORDER:
        parser.add_argument(f"--{name}_ground", type = float)
        #a number, or RANDOM_INIT
        parser.add_argument(f"--{name}_init", type = str)
        parser.add_argument(f"--{name}_proposal_width", type = float)
        parser.add_argument(f"--sample_{name}", type = true_or_false)
    return parser.parse_args()

if __name__ == "__main__":

    args = vars(parse_arguments())
    print(f"map_seed = {args['map_seed']}, chain = {args['chain']}, "
          f"chain_seed = {args['chain_seed']}, host = {socket.gethostname()}", flush = True)

    #the instrument response; None is the identity
    mask = apodized_border_mask(args["nside"], args["mask_taper_fraction"]) if args["use_mask"] else None
    beam = (gaussian_beam(args["nside"], args["theta_pix"], args["beam_fwhm_arcmin"])
            if args["use_beam"] else None)

    #the data set of this map. PySM dust has no amplitudes or knees, so only r and the
    #frequency exponent are inputs of its simulation (and its dust is the same in every map)
    true_names = PARAM_ORDER if args["dust_model"] == GAUSSIAN_DUST else PYSM_TRUE_PARAMS
    true_params = {name: args[f"{name}_ground"] for name in true_names}
    sim = simulate_data(args["nside"], args["theta_pix"], args["map_seed"],
                        uk_arcmin = args["noise_level"], dust_model = args["dust_model"],
                        pysm_preset = args["pysm_preset"], mask = mask, beam = beam,
                        **true_params)

    #the scattering posterior without the Gaussian dust prior has no dust amplitudes or knees
    if args["sampler"] == SCATTERING_SAMPLER and not args["gaussian_dust_prior"]:
        param_order = SCATTERING_PARAM_ORDER
    else:
        param_order = PARAM_ORDER
    #a parameter left out of the proposal widths is held at its starting value
    proposal_widths = {name: args[f"{name}_proposal_width"] for name in param_order
                       if args[f"sample_{name}"]}
    knee_bounds = (args["dust_knee_min"], args["dust_knee_max"])
    param_bounds = dict(PARAM_BOUNDS, **{name: knee_bounds for name in KNEE_NAMES})

    #the starting point: a sampled parameter starts from a prior draw unless given a value,
    #a fixed one stays at its ground value
    rng = np.random.default_rng(args["chain_seed"])
    param_init = {}
    for name in param_order:
        if args[f"{name}_init"] != RANDOM_INIT:
            param_init[name] = float(args[f"{name}_init"])
        elif name in proposal_widths:
            param_init[name] = draw_from_prior(name, param_bounds[name], rng)
        else:
            param_init[name] = args[f"{name}_ground"]
    print("starting point: " + ", ".join(f"{name} = {value:.4g}"
                                        for name, value in param_init.items()), flush = True)

    #a resubmitted chain starts its history files afresh
    history_paths = {}
    for name in list(proposal_widths) + [LOGPOSTERIOR_NAME]:
        file_name = HISTORY_FILE_PATTERN.format(name = name, map_seed = args["map_seed"],
                                                chain = args["chain"])
        history_paths[name] = os.path.join(args["out_dir"], file_name)
        if os.path.exists(history_paths[name]):
            os.remove(history_paths[name])

    model_arguments = (sim["data"], sim["noise_covariance"], sim["scalar_covariance"],
                       sim["tensor_covariance"], sim["mask"], sim["beam"], param_init)
    chain_arguments = dict(proposal_widths = proposal_widths, param_bounds = param_bounds,
                           num_iterations = args["num_iterations"], seed = args["chain_seed"],
                           frequencies = sim["frequencies"], log_every = args["log_every"],
                           history_paths = history_paths)
    start_time = time.perf_counter()
    if args["sampler"] == GAUSSIAN_SAMPLER:
        _, acceptance_rates, _ = sample_gaussian_posterior(*model_arguments, **chain_arguments)
    else:
        #the target of the scattering loss: the coefficients of this map's true dust field
        target_log_scattering_coefficients = log_scattering_coefficients(sim["dust_field"])
        _, acceptance_rates, _ = sample_scattering_posterior(
            *model_arguments, target_log_scattering_coefficients,
            scattering_width = args["scattering_width"],
            gaussian_dust_prior = args["gaussian_dust_prior"],
            hmc_num_steps = args["hmc_num_steps"], hmc_step_size = args["hmc_step_size"],
            **chain_arguments)
    run_seconds = time.perf_counter() - start_time

    #the chain's acceptance rates and run time (the first iterations include JAX's compilation)
    summary_path = os.path.join(args["out_dir"], SUMMARY_FILE_PATTERN.format(
                                map_seed = args["map_seed"], chain = args["chain"]))
    with open(summary_path, "w") as summary_file:
        summary_file.write(f"map_seed={args['map_seed']}\n")
        summary_file.write(f"chain={args['chain']}\n")
        summary_file.write(f"chain_seed={args['chain_seed']}\n")
        summary_file.write(f"host={socket.gethostname()}\n")
        summary_file.write(f"slurm_job_id={os.environ.get('SLURM_JOB_ID', 'none')}\n")
        summary_file.write(f"num_iterations={args['num_iterations']}\n")
        summary_file.write(f"run_seconds={run_seconds:.1f}\n")
        summary_file.write(f"seconds_per_iteration={run_seconds / args['num_iterations']:.4f}\n")
        for name, value in param_init.items():
            summary_file.write(f"init_{name}={value!r}\n")
        for name, rate in acceptance_rates.items():
            summary_file.write(f"acceptance_rate_{name}={rate:.3f}\n")
    print(f"done in {run_seconds:.0f} s; summary in {summary_path}", flush = True)
