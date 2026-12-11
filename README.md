# CMBScattering.py
Inference of the tensor-to-scalar ratio in the flat sky using scattering transform summary statistics.

## Installation

Requires Python 3.10 or newer.

```bash
pip install git+https://github.com/zaneblood1/CMBScattering.py.git
```

This also installs [CMBLensing.py](https://github.com/zaneblood1/CMBLensing.py) from GitHub, along with its dependencies (JAX, CAMB, ...), and [Kymatio](https://www.kymat.io/) for the scattering transform.

```python
import cmb_scattering
import cmb_lensing
```

## Getting started

The package implements a simulator of three-frequency E + B maps with Gaussian or PySM dust, and two posteriors with a sampler each: a Gaussian dust model (a Gibbs sampler for r and the dust parameters), and a first, exploratory scattering transform model, in which the dust prior is a loss on the wavelet scattering coefficients of the dust map.

- [`docs/01_simulating_data.ipynb`](docs/01_simulating_data.ipynb) simulates a data set and plots its spectra and maps, then shows how the non-Gaussian PySM dust is made (full-sky map, Galactic plane mask, patch).
- [`docs/02_sampling_gaussian_dust.ipynb`](docs/02_sampling_gaussian_dust.ipynb) runs the sampler on one simulated map and analyses the chain.
- [`docs/03_sampling_pysm_dust.ipynb`](docs/03_sampling_pysm_dust.ipynb) runs the same Gaussian sampler on data with non-Gaussian PySM dust and on matched Gaussian dust, and compares the recovered r.
- [`docs/04_scattering_sampler_pysm_dust.ipynb`](docs/04_scattering_sampler_pysm_dust.ipynb) runs the scattering transform sampler and the Gaussian sampler on the same PySM-dust data and compares them.
- [`docs/05_scattering_with_gaussian_prior.ipynb`](docs/05_scattering_with_gaussian_prior.ipynb) tests the scattering sampler with the Gaussian dust prior kept next to the scattering loss (`gaussian_dust_prior = True`), with the dust frequency exponent sampled.
- [`docs/06_mask_and_beam.ipynb`](docs/06_mask_and_beam.ipynb) adds an apodized border mask and a BICEP3 beam (`cmb_scattering.instruments`), shows the data built up one component at a time, and samples it.
- [`docs/07_gaussian_neural_posterior.ipynb`](docs/07_gaussian_neural_posterior.ipynb) trains a neural posterior estimator on band powers of simulated Gaussian-dust data (`cmb_scattering.neural_posterior`, built on [sbi](https://sbi.readthedocs.io)), tests its convergence and calibration, and compares it with MCMC chains on the same maps (as stored: the posterior of r and the dust frequency exponent, from 25,000 simulations). It needs a folder of HPC chains: download the folder `gaussian_dust_gaussian_sampler_2026_12_02/` of the [Hugging Face dataset](https://huggingface.co/datasets/zaneblood1/cmb_scattering_data) into `cmb_scattering_data/` (the dataset's README has the command).

The sampler also runs from the terminal, simulating its own data. Trace plots and the sample histories go to `gaussian_sampler_output/`:

```bash
python -m cmb_scattering.samplers --num_iterations 2000 --log_every 100
```

To test the Gaussian sampler on non-Gaussian dust, the simulated data can use a PySM dust map of the real sky instead (`simulate_data(..., dust_model = "pysm")`, or `--dust_model pysm` on the sampler). This downloads PySM's dust template on first use.

`python -m cmb_scattering.samplers --help` lists every option. The command line runs the Gaussian posterior only, with the Gibbs sampler by default or, with `--sampler hmc`, a joint Hamiltonian Monte Carlo over both fields and all parameters (`sample_hmc_posterior`, which takes any log-posterior when called from Python); the scattering sampler is called from Python (`cmb_scattering.samplers.sample_scattering_posterior`). All three samplers have only been run on single-map chains and are not yet validated.

On a Slurm cluster, `hpc/submit_chains.sh` submits one job per simulated map and chain, with either sampler, either dust model and an optional mask and beam. Each chain starts from a random draw from the prior and writes one text file per sampled parameter, one line per iteration, and the run gets an audit file of its settings. Copy `hpc_local.example.sh` to `hpc_local.sh` first and fill in your environment, then run, for example:

```bash
bash hpc/submit_chains.sh --dust_model=pysm --num_maps=100 --num_chains=3 --out_dir_name=pysm_100
```

The settings and their defaults are at the top of `hpc/submit_chains.sh`. These scripts have been run on a cluster once (Gaussian dust and the Gaussian sampler, 100 maps with 5 chains each); the scattering sampler, PySM dust, the mask and the beam have not.

## Development

```bash
git clone https://github.com/zaneblood1/CMBScattering.py.git
cd CMBScattering.py
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest
```

To develop against a local checkout of CMBLensing.py instead of the GitHub version, install it in editable mode afterwards:

```bash
pip install -e ../CMBLensing.py
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to contribute, [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) for the data model and code layout, and [`CHANGELOG.md`](CHANGELOG.md) for the history.
