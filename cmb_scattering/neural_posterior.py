"""Neural posterior estimation (NPE): a normalizing flow q(parameters | summary of the data)
trained on simulations, with the sbi package (https://sbi.readthedocs.io, PyTorch).

The steps, each a function here (docs/07_gaussian_neural_posterior.ipynb runs them in order):

    prior_distribution         the samplers' prior as a torch distribution
    simulate_training_set      parameters from the prior, one simulated summary for each
    select_parameters          the columns of the parameters the flow is to learn
    train_posterior            fit the flow, with a validation split and early stopping
    sample_posterior           samples of q(parameters | summary) for a batch of data sets
    heldout_log_probability,   is the training set large enough?
    training_size_scan
    calibration_diagnostics    simulation-based calibration (SBC) ranks and TARP coverage

The training and diagnostic functions only see arrays of parameters and summaries, so they
do not depend on the data model. A simulator is any jittable function
(rng_key, parameter vector) -> summary vector; gaussian_band_power_simulator builds the one
of the Gaussian dust model, whose summary is the binned auto and cross-frequency EE and BB
spectra (band_powers, summary_statistics).

A flow over a subset of the parameters, e.g. (r, beta_d), can be made in two ways, which
answer different questions:

    the others held fixed      gaussian_band_power_simulator(sampled_params = subset) and
                               prior_distribution(sampled_params = subset): only the subset
                               is drawn and simulated, the other parameters stay at their
                               values in samplers.DEFAULT_TRUE_PARAMS. The flow is the
                               posterior of the subset GIVEN those values, which is narrower
                               than the marginal posterior a chain over all parameters gives.
    the others marginalized    simulate with the prior over all of PARAM_ORDER, then give
                               train_posterior the subset's columns (select_parameters) and
                               the subset's prior. The simulations marginalize the others
                               over their prior.

JAX simulates in float64; the flow is trained in float32 on the summaries.
"""

import pickle
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal, Uniform
from sbi.analysis import plot_tarp, sbc_rank_plot
from sbi.diagnostics import run_sbc, run_tarp
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import MultipleIndependent
from cmb_lensing.util import gen_ell_grid, get_fourier_weights
from cmb_scattering.likelihoods import (FREQUENCY_EXPONENT_PRIOR_MEAN,
                                        FREQUENCY_EXPONENT_PRIOR_WIDTH)
from cmb_scattering.samplers import DEFAULT_TRUE_PARAMS, PARAM_BOUNDS, PARAM_ORDER
from cmb_scattering.simulate import FREQUENCIES_GHZ, simulate_gaussian_data

#the parameter with a Gaussian prior (likelihoods.frequency_exponent_logprior); every other
#one is flat in its box
GAUSSIAN_PRIOR_PARAM = "frequency_exponent"

#log-spaced multipole bins of the band powers, from the patch's fundamental to the corner of
#the Fourier grid (bins that hold no mode are dropped)
NUM_BAND_POWER_BINS = 25

#simulations run at once under vmap (about 1 MB of maps each at nside 128)
DEFAULT_SIMULATION_BATCH_SIZE = 64
#seeds of the training and the test set. Each is split into one key per simulation, which
#never coincides with PRNGKey(map_seed) of the HPC maps
TRAINING_SET_SEED = 1_000_000
TEST_SET_SEED = 2_000_000

#the flow: a neural spline flow (Durkan et al. 2019, https://arxiv.org/abs/1906.04032), with
#sbi's default width and depth
DEFAULT_FLOW_MODEL = "nsf"
DEFAULT_HIDDEN_FEATURES = 50
DEFAULT_NUM_TRANSFORMS = 5
#training settings, sbi's defaults: the Adam step, the fraction of simulations held out for
#the validation loss, and the epochs without a better validation loss before stopping
DEFAULT_TRAINING_BATCH_SIZE = 200
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_STOP_AFTER_EPOCHS = 20
DEFAULT_NETWORK_SEED = 0

#posterior samples drawn per data set
DEFAULT_NUM_POSTERIOR_SAMPLES = 1000

LOSS_FIGURE_SIZE = (8, 5)
SCAN_FIGURE_SIZE = (8, 5)
#width and height of one panel of the per-parameter comparison plots
COMPARISON_PANEL_SIZE = 3.5

##############################################################
#PRIOR
##############################################################

def prior_distribution(param_bounds = PARAM_BOUNDS, sampled_params = PARAM_ORDER):
    """The samplers' prior over the parameters in `sampled_params`: flat in each box of
    `param_bounds`, and Gaussian for the frequency exponent. The Gaussian's truncation to its
    box is left out (the default box edges are 11 widths from the mean).

    The simulations need the prior over all of PARAM_ORDER (the default); a flow trained on
    a subset of the parameters needs the prior over that subset."""
    distributions = []
    for name in sampled_params:
        if name == GAUSSIAN_PRIOR_PARAM:
            distributions.append(Normal(torch.tensor([FREQUENCY_EXPONENT_PRIOR_MEAN]),
                                        torch.tensor([FREQUENCY_EXPONENT_PRIOR_WIDTH])))
        else:
            low, high = param_bounds[name]
            #float() so an integer box edge does not make an integer tensor
            distributions.append(Uniform(torch.tensor([float(low)]), torch.tensor([float(high)])))
    return MultipleIndependent(distributions)

def select_parameters(all_parameters, sampled_params):
    """The columns of `sampled_params` from an array of parameter vectors in PARAM_ORDER
    (num_simulations, len(PARAM_ORDER)), in the order of `sampled_params`."""
    return all_parameters[..., [PARAM_ORDER.index(name) for name in sampled_params]]

##############################################################
#SUMMARY STATISTICS
##############################################################

def band_power_bins(nside, theta_pix, num_bins = NUM_BAND_POWER_BINS):
    """(bin_weights, bin_ells): the weights that turn |Fourier mode|^2 into band powers, and
    each bin's mean multipole.

    bin_weights[b] is non-zero on the rfft2 modes of bin b. It holds the Fourier weight of
    each mode (get_fourier_weights), normalized to sum to one over the bin, times the factor
    that turns |mode|^2 into D_ell = ell (ell + 1) C_ell / (2 pi) in uK^2.
    """
    ell_grid, pix_width = gen_ell_grid(nside, theta_pix)
    ell_grid = np.asarray(ell_grid)
    mode_weights = np.broadcast_to(np.asarray(get_fourier_weights(ell_grid.shape)).real,
                                   ell_grid.shape)
    #a Fourier mode has variance nside^2 * C_ell / pix_width^2 (covar_matrix_from_cls)
    to_dl = ell_grid * (ell_grid + 1) / (2 * np.pi) * float(pix_width)**2 / nside**2

    bin_edges = np.geomspace(ell_grid[ell_grid > 0].min(), ell_grid.max(), num_bins + 1)
    #the largest multipole belongs to the last bin
    bin_index = np.clip(np.digitize(ell_grid, bin_edges) - 1, None, num_bins - 1)
    bin_weights, bin_ells = [], []
    for b in range(num_bins):
        in_bin = mode_weights * (bin_index == b)
        if in_bin.sum() > 0:
            bin_weights.append(in_bin / in_bin.sum() * to_dl)
            bin_ells.append(np.sum(in_bin * ell_grid) / in_bin.sum())
    return jnp.asarray(np.array(bin_weights)), np.array(bin_ells)

def cross_band_powers(matrices_1, matrices_2, bin_weights):
    #the binned Re(a_freq1 * conj(b_freq2)) of every pair of channels: (n_bins, n_freq, n_freq)
    return jnp.einsum("aij,bij,nij->nab", matrices_1, jnp.conj(matrices_2), bin_weights).real

def band_powers(data, bin_weights, include_eb = False):
    """The binned D_ell of every pair of channels of a data field (leading frequency axis):
    {"EE": ..., "BB": ...}, each (n_bins, n_freq, n_freq) and symmetric, plus "EB" (E of the
    first channel with B of the second, not symmetric) with include_eb.

    Under a Fourier-diagonal mask the model has no E-B coupling, so the EB spectra carry no
    information on the parameters; they matter under a pixel mask.
    """
    e_matrices, b_matrices = data.polar_matrix_1, data.polar_matrix_2
    spectra = {"EE": cross_band_powers(e_matrices, e_matrices, bin_weights),
               "BB": cross_band_powers(b_matrices, b_matrices, bin_weights)}
    if include_eb:
        spectra["EB"] = cross_band_powers(e_matrices, b_matrices, bin_weights)
    return spectra

def auto_spectra(cross_spectra):
    #the spectrum of each channel with itself: (n_bins, n_freq) from (n_bins, n_freq, n_freq)
    return jnp.diagonal(cross_spectra, axis1 = -2, axis2 = -1)

def correlation_coefficients(cross_spectra, autos_1, autos_2):
    #P_ab / sqrt(P_aa P_bb) for every pair of channels (a, b), per bin; autos_1 are the auto
    #spectra of the first channel's component and autos_2 of the second's
    return cross_spectra / jnp.sqrt(autos_1[:, :, None] * autos_2[:, None, :])

def summary_statistics(spectra):
    """One vector per data set from band_powers' output: the log of every auto spectrum and
    every cross-frequency spectrum as the arctanh of its correlation coefficient,
    P_ab / sqrt(P_aa P_bb).

    This holds the same information as the band powers themselves but stays of order one over
    the whole prior, where the auto spectra range over orders of magnitude. The arctanh
    (Fisher's transformation) spreads out the coefficients near +-1, where dust-dominated
    bins pile up and a standardized coefficient would lose its resolution.
    """
    ee_autos = auto_spectra(spectra["EE"])
    bb_autos = auto_spectra(spectra["BB"])
    ee_correlations = correlation_coefficients(spectra["EE"], ee_autos, ee_autos)
    bb_correlations = correlation_coefficients(spectra["BB"], bb_autos, bb_autos)

    #EE and BB are symmetric in the two channels, so each pair of different channels is kept
    #once: (95, 150), (95, 220), (150, 220) for three channels
    num_frequencies = ee_autos.shape[-1]
    first_channel, second_channel = np.triu_indices(num_frequencies, k = 1)

    summaries = [jnp.log(ee_autos),
                 jnp.arctanh(ee_correlations[:, first_channel, second_channel]),
                 jnp.log(bb_autos),
                 jnp.arctanh(bb_correlations[:, first_channel, second_channel])]
    if "EB" in spectra:
        #E of one channel with B of another: not symmetric, so every pair is kept
        summaries.append(jnp.arctanh(correlation_coefficients(spectra["EB"], ee_autos, bb_autos)))
    return jnp.concatenate([summary.ravel() for summary in summaries])

##############################################################
#SIMULATION
##############################################################

def gaussian_band_power_simulator(scalar_covariance, tensor_covariance, noise_covariance,
                                  bin_weights, frequencies = FREQUENCIES_GHZ,
                                  include_eb = False, sampled_params = PARAM_ORDER):
    """simulator(rng_key, parameters) -> summary vector for the Gaussian dust model with the
    identity mask and beam. `parameters` is a vector in the order of `sampled_params`; every
    other parameter of PARAM_ORDER is held fixed at its value in samplers.DEFAULT_TRUE_PARAMS.
    With rng_key = jax.random.PRNGKey(map_seed) the data are those of simulate_data at that
    seed."""
    fixed_parameters = {name: DEFAULT_TRUE_PARAMS[name] for name in PARAM_ORDER
                        if name not in sampled_params}

    def simulator(rng_key, parameters):
        named_parameters = dict(fixed_parameters, **dict(zip(sampled_params, parameters)))
        data = simulate_gaussian_data(rng_key, scalar_covariance = scalar_covariance,
                                      tensor_covariance = tensor_covariance,
                                      noise_covariance = noise_covariance,
                                      frequencies = frequencies, **named_parameters)
        return summary_statistics(band_powers(data, bin_weights, include_eb))
    return simulator

def simulate_summaries(simulator, parameters, rng_keys, batch_size = DEFAULT_SIMULATION_BATCH_SIZE):
    """The summary of one simulation per row of `parameters` (num_simulations, num_params)
    and per key, as a float32 numpy array. Runs `batch_size` simulations at a time."""
    parameters = jnp.asarray(np.asarray(parameters), dtype = jnp.float64)
    summaries = jax.lax.map(lambda key_and_parameters: simulator(*key_and_parameters),
                            (rng_keys, parameters), batch_size = batch_size)
    return np.asarray(summaries, dtype = np.float32)

def simulate_training_set(simulator, prior, num_simulations, seed = TRAINING_SET_SEED,
                          batch_size = DEFAULT_SIMULATION_BATCH_SIZE):
    """(parameters, summaries): `num_simulations` draws from the prior and the summary of one
    simulation at each, as float32 numpy arrays. `seed` sets both the parameter draws and the
    simulations' keys."""
    torch.manual_seed(seed)
    parameters = prior.sample((num_simulations,)).numpy()
    rng_keys = jax.random.split(jax.random.PRNGKey(seed), num_simulations)
    return parameters, simulate_summaries(simulator, parameters, rng_keys, batch_size)

##############################################################
#TRAINING
##############################################################

def train_posterior(parameters, summaries, prior, seed = DEFAULT_NETWORK_SEED,
                    flow_model = DEFAULT_FLOW_MODEL, hidden_features = DEFAULT_HIDDEN_FEATURES,
                    num_transforms = DEFAULT_NUM_TRANSFORMS,
                    training_batch_size = DEFAULT_TRAINING_BATCH_SIZE,
                    learning_rate = DEFAULT_LEARNING_RATE,
                    validation_fraction = DEFAULT_VALIDATION_FRACTION,
                    stop_after_epochs = DEFAULT_STOP_AFTER_EPOCHS, show_progress_bars = False):
    """Train a flow q(parameters | summary) on a training set. `parameters` and `prior` may
    cover a subset of the simulated parameters (select_parameters, prior_distribution); the
    flow is then the marginal posterior of that subset.

    sbi standardizes the parameters and the summaries, holds `validation_fraction` of the
    simulations out and stops when the validation loss has not improved for
    `stop_after_epochs` epochs. `seed` sets the network's initial weights, the validation
    split and the batch order.

    Returns:
        posterior: sbi's DirectPosterior. Its samples outside the prior's support are rejected.
        losses: {"training": [...], "validation": [...]}, the mean negative log-probability
            per epoch on the two parts of the training set.
    """
    torch.manual_seed(seed)
    flow_builder = posterior_nn(model = flow_model, hidden_features = hidden_features,
                                num_transforms = num_transforms)
    inference = NPE(prior = prior, density_estimator = flow_builder,
                    show_progress_bars = show_progress_bars)
    inference.append_simulations(torch.as_tensor(parameters, dtype = torch.float32),
                                 torch.as_tensor(summaries, dtype = torch.float32))
    inference.train(training_batch_size = training_batch_size, learning_rate = learning_rate,
                    validation_fraction = validation_fraction,
                    stop_after_epochs = stop_after_epochs)
    #sbi keeps the per-epoch losses in the trainer's summary dict
    losses = {"training": [float(loss) for loss in inference._summary["training_loss"]],
              "validation": [float(loss) for loss in inference._summary["validation_loss"]]}
    return inference.build_posterior(), losses

def save_posterior(posterior, path):
    with open(path, "wb") as posterior_file:
        pickle.dump(posterior, posterior_file)

def load_posterior(path):
    with open(path, "rb") as posterior_file:
        return pickle.load(posterior_file)

def sample_posterior(posterior, summaries, num_samples = DEFAULT_NUM_POSTERIOR_SAMPLES):
    """Posterior samples for every row of `summaries`: (num_data_sets, num_samples,
    num_params), as a numpy array."""
    samples = posterior.sample_batched((num_samples,),
                                       x = torch.as_tensor(summaries, dtype = torch.float32),
                                       show_progress_bars = False)
    return samples.transpose(0, 1).numpy()

##############################################################
#IS THE TRAINING SET LARGE ENOUGH?
##############################################################

def heldout_log_probability(posterior, test_parameters, test_summaries):
    """The mean of log q(true parameters | summary) over a test set the flow was not trained
    on: higher is better, and it stops rising once more simulations no longer help.

    This is the flow's own density (the training loss with the sign flipped), without the
    correction for the probability it puts outside the prior's support.
    """
    parameters = torch.as_tensor(test_parameters, dtype = torch.float32)
    summaries = torch.as_tensor(test_summaries, dtype = torch.float32)
    #one parameter vector per data set: a leading sample axis of length one
    log_probabilities = posterior.log_prob_batched(parameters[None], x = summaries,
                                                   norm_posterior = False)
    return float(log_probabilities.mean())

def training_size_scan(parameters, summaries, prior, test_parameters, test_summaries,
                       training_sizes, network_seeds, **training_arguments):
    """heldout_log_probability of a flow trained on the first n simulations of the training
    set, for every n in `training_sizes` and every seed in `network_seeds`:
    (num_sizes, num_seeds). The scatter over seeds is the training noise a trend with n has
    to exceed. `training_arguments` go to train_posterior."""
    log_probabilities = np.zeros((len(training_sizes), len(network_seeds)))
    for size_index, size in enumerate(training_sizes):
        for seed_index, seed in enumerate(network_seeds):
            posterior, _ = train_posterior(parameters[:size], summaries[:size], prior,
                                           seed = seed, **training_arguments)
            log_probabilities[size_index, seed_index] = heldout_log_probability(
                posterior, test_parameters, test_summaries)
            print(f"{size} simulations, network seed {seed}: held-out log-probability "
                  f"{log_probabilities[size_index, seed_index]:.3f}", flush = True)
    return log_probabilities

##############################################################
#CALIBRATION
##############################################################

def calibration_diagnostics(posterior, test_parameters, test_summaries,
                            num_posterior_samples = DEFAULT_NUM_POSTERIOR_SAMPLES):
    """Simulation-based calibration (Talts et al. 2018, https://arxiv.org/abs/1804.06788) and
    TARP (Lemos et al. 2023, https://arxiv.org/abs/2302.03026) on a test set drawn from the
    prior.

    Returns:
        ranks: (num_test, num_params), the rank of each true parameter among its posterior
            samples; uniform on [0, num_posterior_samples] for calibrated 1D posteriors.
        expected_coverage, credibility_levels: the fraction of test sets whose truth falls
            inside the joint posterior's credible region of each level; equal for a
            calibrated posterior.
    """
    parameters = torch.as_tensor(test_parameters, dtype = torch.float32)
    summaries = torch.as_tensor(test_summaries, dtype = torch.float32)
    ranks, _ = run_sbc(parameters, summaries, posterior,
                       num_posterior_samples = num_posterior_samples)
    expected_coverage, credibility_levels = run_tarp(parameters, summaries, posterior,
                                                     num_posterior_samples = num_posterior_samples)
    return ranks, expected_coverage, credibility_levels

##############################################################
#PLOTS
##############################################################

def plot_losses(losses):
    """Training and validation loss (negative log-probability) per epoch."""
    figure, axis = plt.subplots(figsize = LOSS_FIGURE_SIZE)
    for name, values in losses.items():
        axis.plot(values, label = name)
    axis.set_xlabel("epoch")
    axis.set_ylabel("loss (negative log-probability)")
    axis.legend()
    return figure

def plot_training_size_scan(training_sizes, log_probabilities):
    """training_size_scan's output: one point per network seed and their mean per size."""
    figure, axis = plt.subplots(figsize = SCAN_FIGURE_SIZE)
    axis.plot(training_sizes, log_probabilities, ".", color = "gray")
    axis.plot(training_sizes, log_probabilities.mean(axis = 1), "-o", label = "mean over network seeds")
    axis.set_xscale("log")
    axis.set_xlabel("number of training simulations")
    axis.set_ylabel("held-out log-probability")
    axis.legend()
    return figure

def plot_calibration(ranks, expected_coverage, credibility_levels, parameter_labels = PARAM_ORDER,
                     num_posterior_samples = DEFAULT_NUM_POSTERIOR_SAMPLES):
    """The SBC rank histograms (flat when calibrated) and the TARP coverage curve (on the
    diagonal when calibrated). Returns the two figures."""
    rank_figure, _ = sbc_rank_plot(ranks, num_posterior_samples, plot_type = "hist",
                                   parameter_labels = list(parameter_labels))
    coverage_figure, _ = plot_tarp(expected_coverage, credibility_levels)
    return rank_figure, coverage_figure

def plot_per_map_comparison(values_x, values_y, label_x, label_y, quantity,
                            sampled_params = PARAM_ORDER):
    """One panel per parameter: a per-map quantity (e.g. the posterior mean) from two
    methods against each other, with the line of equality. values_x and values_y are
    (num_maps, num_params)."""
    num_params = len(sampled_params)
    figure, axes = plt.subplots(1, num_params, squeeze = False,
                                figsize = (COMPARISON_PANEL_SIZE * num_params, COMPARISON_PANEL_SIZE))
    for index, (name, axis) in enumerate(zip(sampled_params, axes[0])):
        axis.plot(values_x[:, index], values_y[:, index], ".")
        limits = [min(values_x[:, index].min(), values_y[:, index].min()),
                  max(values_x[:, index].max(), values_y[:, index].max())]
        axis.plot(limits, limits, color = "black", linewidth = 1)
        axis.set_title(f"{name}: {quantity}")
        axis.set_xlabel(label_x)
        axis.set_ylabel(label_y)
    figure.tight_layout()
    return figure
