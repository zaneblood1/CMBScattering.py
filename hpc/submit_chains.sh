#!/bin/bash

#Submit one run_1_chain.sh job per (map, chain): num_maps simulated data sets, num_chains
#chains on each. Run with "bash submit_chains.sh" (not sbatch): it only submits the jobs. It
#moves into its own folder and sources the untracked repo-root hpc_local.sh (Python
#environment, SBATCH_MAIL_USER; copy hpc_local.example.sh to create it), which the jobs
#inherit. Submission is throttled (submit_throttled below), so the driver runs until the last
#job is submitted: start it with run_driver (hpc_local.example.sh), with
#"nohup bash submit_chains.sh > submit.log 2>&1 &", or inside tmux.
#
#Every setting below is a default; override any of them as --<name>=<value>, e.g.
#    bash submit_chains.sh --dust_model=pysm --use_mask=true --use_beam=true --num_maps=100 --out_dir_name=pysm_masked
#
#Output: every chain writes to hpc/sampler_output/<out_dir_name>/
#    <name>_map_<map_seed>_chain_<chain>_history.txt   one sample per line, written every
#                                                     iteration, for every sampled
#                                                     parameter and for the log-posterior
#    map_<map_seed>_chain_<chain>_summary.txt          starting point, acceptance rates and
#                                                     run time
#    submission_settings.txt                           the audit trail (settings, git commit,
#                                                     one line per submitted chain)
#    slurm_logs/                                       each job's printout
#
#PySM dust (--dust_model=pysm) needs the pysm extra, and its first use downloads the dust
#templates into the astropy cache. Compute nodes may have no internet, and many jobs
#downloading at once can collide, so fill the cache once on the login node first:
#    python -c "import pysm3, pysm3.units as u; pysm3.Sky(nside = 64, preset_strings = ['d9']).get_emission(353 * u.GHz)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here" || exit 1

#every --name=value argument becomes the variable name=value
for arg in "$@"; do declare "${arg#--}"; done

source ../hpc_local.sh || exit 1

##############################################################
#SETTINGS
##############################################################

#the data: patch, noise, dust model ("gaussian" or "pysm") and instrument response
nside=${nside:-128}
theta_pix=${theta_pix:-20.0} #arcmin
noise_level=${noise_level:-3.0} #polarization white noise, uK-arcmin
dust_model=${dust_model:-gaussian}
pysm_preset=${pysm_preset:-d9}
use_mask=${use_mask:-false} #instruments.apodized_border_mask (a pixel mask: conjugate gradient, slower)
mask_taper_fraction=${mask_taper_fraction:-0.2}
use_beam=${use_beam:-false} #instruments.gaussian_beam
#BICEP3's beam, FWHM 0.379 deg (BICEP/Keck XV, https://arxiv.org/abs/2110.00482)
beam_fwhm_arcmin=${beam_fwhm_arcmin:-22.74}

#the sampler: "gaussian" (sample_gaussian_posterior) or "scattering"
#(sample_scattering_posterior, whose loss target is the true dust's coefficients)
sampler=${sampler:-gaussian}
gaussian_dust_prior=${gaussian_dust_prior:-true} #scattering sampler only
scattering_width=${scattering_width:-0.1} #scattering sampler only
hmc_num_steps=${hmc_num_steps:-10} #scattering sampler only
hmc_step_size=${hmc_step_size:-0.15} #scattering sampler only
num_iterations=${num_iterations:-5000}
#iterations between acceptance-rate printouts in the job's log (the history files get every
#sample regardless)
log_every=${log_every:-100}

#how many maps and chains. Map m (0 to num_maps - 1) is simulated with seed
#map_seed_offset + m; with PySM dust the seed changes only the CMB and the noise
num_maps=${num_maps:-10}
num_chains=${num_chains:-3} #chains per map
map_seed_offset=${map_seed_offset:-0}

#PySM dust has no true dust parameters. Its dust "ground" values are the power laws fitted
#to the d9 patch at nside 128 and 20' pixels (docs/03_sampling_pysm_dust.ipynb): they are not
#used by the simulation, only as the value of a dust parameter that is held fixed
#(sample_<name>=false). The proposal widths and the wider knee box are that notebook's
if [ "$dust_model" = pysm ]; then
    dust_amplitude_ee_ground=${dust_amplitude_ee_ground:-28.87}
    dust_amplitude_bb_ground=${dust_amplitude_bb_ground:-15.76}
    dust_knee_ee_ground=${dust_knee_ee_ground:--0.70}
    dust_knee_bb_ground=${dust_knee_bb_ground:--0.63}
    dust_amplitude_ee_proposal_width=${dust_amplitude_ee_proposal_width:-0.8}
    dust_amplitude_bb_proposal_width=${dust_amplitude_bb_proposal_width:-0.4}
    frequency_exponent_proposal_width=${frequency_exponent_proposal_width:-0.002}
    dust_knee_min=${dust_knee_min:--2.0}
fi

#the true parameters of the simulated data, the defaults of samplers.DEFAULT_TRUE_PARAMS:
#BK18's A_d = 4.4 uK^2 (https://arxiv.org/abs/2110.00483), the EE amplitude from Planck 2018
#XI's BB / EE ratio of 0.53 and its slopes (https://arxiv.org/abs/1801.04945), the centre of
#BK18's beta_d prior. With PySM dust only r and frequency_exponent are used
dust_amplitude_ee_ground=${dust_amplitude_ee_ground:-8.3019}
dust_amplitude_bb_ground=${dust_amplitude_bb_ground:-4.4}
dust_knee_ee_ground=${dust_knee_ee_ground:--0.42}
dust_knee_bb_ground=${dust_knee_bb_ground:--0.54}
r_ground=${r_ground:-0.03}
frequency_exponent_ground=${frequency_exponent_ground:-1.49}

#starting point of every chain: "random" draws each sampled parameter from its prior with
#the chain's seed (uniform in its prior box: samplers.PARAM_BOUNDS, with the knee box below;
#frequency_exponent from its Gaussian prior truncated to its box), and holds a parameter
#that is not sampled at its ground value. A number starts (or holds) it there instead
dust_amplitude_ee_init=${dust_amplitude_ee_init:-random}
dust_amplitude_bb_init=${dust_amplitude_bb_init:-random}
dust_knee_ee_init=${dust_knee_ee_init:-random}
dust_knee_bb_init=${dust_knee_bb_init:-random}
r_init=${r_init:-random}
frequency_exponent_init=${frequency_exponent_init:-random}

#widths of the Gaussian random-walk Metropolis proposals (samplers.DEFAULT_PROPOSAL_WIDTHS,
#near 44 % acceptance on Gaussian dust at the default settings)
dust_amplitude_ee_proposal_width=${dust_amplitude_ee_proposal_width:-0.2}
dust_amplitude_bb_proposal_width=${dust_amplitude_bb_proposal_width:-0.1}
dust_knee_ee_proposal_width=${dust_knee_ee_proposal_width:-0.02}
dust_knee_bb_proposal_width=${dust_knee_bb_proposal_width:-0.02}
r_proposal_width=${r_proposal_width:-0.008}
frequency_exponent_proposal_width=${frequency_exponent_proposal_width:-0.004}

#which parameters are sampled (true / false); the others stay at their starting value. The
#scattering sampler without the Gaussian dust prior has only r and frequency_exponent, and
#sampling frequency_exponent there makes the chain run away (PROJECT_SUMMARY.md)
sample_dust_amplitude_ee=${sample_dust_amplitude_ee:-true}
sample_dust_amplitude_bb=${sample_dust_amplitude_bb:-true}
sample_dust_knee_ee=${sample_dust_knee_ee:-true}
sample_dust_knee_bb=${sample_dust_knee_bb:-true}
sample_r=${sample_r:-true}
sample_frequency_exponent=${sample_frequency_exponent:-true}

#flat prior box of both dust knees (BK18's -1 < alpha_d < 0)
dust_knee_min=${dust_knee_min:--1.0}
dust_knee_max=${dust_knee_max:-0.0}

#Slurm time limit of each job
time_limit=${time_limit:-24:00:00}

#name of the folder every chain of this run writes to, inside hpc/sampler_output/ (default:
#the dust model, the sampler and the submission date)
out_dir_name=${out_dir_name:-${dust_model}_dust_${sampler}_sampler_$(date +%Y_%m_%d)}
out_dir="$here/sampler_output/$out_dir_name"
mkdir -p "$out_dir/slurm_logs"

#the settings handed to every job as --<name> <value>, and recorded in the audit trail
settings=(nside theta_pix noise_level dust_model pysm_preset use_mask mask_taper_fraction
          use_beam beam_fwhm_arcmin sampler gaussian_dust_prior scattering_width
          hmc_num_steps hmc_step_size num_iterations log_every dust_knee_min dust_knee_max)
for name in dust_amplitude_ee dust_amplitude_bb dust_knee_ee dust_knee_bb r frequency_exponent; do
    settings+=("${name}_ground" "${name}_init" "${name}_proposal_width" "sample_${name}")
done
job_args=(--out_dir "$out_dir")
for setting in "${settings[@]}"; do
    job_args+=(--"$setting" "${!setting}")
done

#each chain's sampler seed: map_seed * CHAIN_SEED_STRIDE + chain, unique while
#num_chains < CHAIN_SEED_STRIDE
CHAIN_SEED_STRIDE=1000

##############################################################
#AUDIT TRAIL
##############################################################

#the submission date, the code version and every setting, rewritten on every run of the
#driver; a line per chain is added below as it is submitted. The chain lines of an earlier
#run into the same folder are carried over
audit="$out_dir/submission_settings.txt"
earlier_chains=$(sed '1,/^submitted chains/d' "$audit" 2> /dev/null)
{
    echo "submitted $(date "+%Y-%m-%d %H:%M:%S %Z") by $USER on $(hostname)"
    echo "command: bash submit_chains.sh $*"
    echo "git commit: $(git -C "$here/.." rev-parse HEAD 2> /dev/null)"
    echo "uncommitted changes to tracked files: $(git -C "$here/.." status --porcelain --untracked-files=no 2> /dev/null | wc -l)"
    echo "num_maps=$num_maps"
    echo "num_chains=$num_chains"
    echo "map_seed_offset=$map_seed_offset"
    echo "chain seed = map_seed * $CHAIN_SEED_STRIDE + chain"
    echo "time_limit=$time_limit"
    echo "out_dir_name=$out_dir_name"
    for setting in "${settings[@]}"; do
        echo "$setting=${!setting}"
    done
    echo
    echo "submitted chains (map_seed chain chain_seed):"
} > "$audit"
if [ -n "$earlier_chains" ]; then
    echo "$earlier_chains" >> "$audit"
fi

##############################################################
#THROTTLED SUBMISSION (as in CMBLensing.py's hpc_submit.sh)
##############################################################

#queued + running jobs allowed at once, kept below the cluster's hard cap; hpc_local.sh can
#set both
MAX_QUEUED_JOBS=${MAX_QUEUED_JOBS:-85}
#seconds between queue checks (and between retries of a rejected sbatch)
SUBMIT_POLL_SECONDS=${SUBMIT_POLL_SECONDS:-60}
#what sbatch prints when it has accepted a job
SBATCH_ACCEPTED_TEXT="Submitted batch job"
#nodes no job may run on, comma separated; empty for none (sbatch has no environment
#variable for it, so it is passed as --exclude)
EXCLUDE_NODES=${EXCLUDE_NODES:-}

#sbatch with the same arguments, once fewer than MAX_QUEUED_JOBS jobs are queued
submit_throttled() {
    local exclude_option=()
    if [ -n "$EXCLUDE_NODES" ]; then
        exclude_option=(--exclude="$EXCLUDE_NODES")
    fi
    #-r lists every job array task separately
    while [ "$(squeue -u "$USER" -h -r | wc -l)" -ge "$MAX_QUEUED_JOBS" ]; do
        sleep "$SUBMIT_POLL_SECONDS"
    done
    #a rejected submission is retried, so no job is silently dropped. Acceptance is read from
    #sbatch's reply, not its exit status, which some clusters' sbatch wrappers get wrong
    local reply
    #the job's arguments as Slurm's accounting records them (its SubmitLine without the sbatch path)
    local submit_line
    submit_line=$(echo ${exclude_option[@]} $*)
    local first_attempt
    first_attempt=$(date "+%Y-%m-%dT%H:%M:%S")
    until reply=$(sbatch "${exclude_option[@]}" "$@" 2>&1); echo "$reply"; [[ "$reply" == *"$SBATCH_ACCEPTED_TEXT"* ]]; do
        echo "sbatch failed; checking again in $SUBMIT_POLL_SECONDS s" >&2
        sleep "$SUBMIT_POLL_SECONDS"
        #an sbatch that timed out may still have been accepted: the job is then in the
        #accounting, and a second submission would run it twice
        if sacct -u "$USER" -n -P -X -S "$first_attempt" -o SubmitLine | cut -d " " -f 2- | grep -qxF -- "$submit_line"; then
            echo "the job was accepted after all" >&2
            break
        fi
    done
}

#submit_throttled, unless an earlier run of the driver already submitted the job: the first
#argument is a marker file, created once sbatch has accepted the job. Rerunning the driver
#with the same arguments after an interruption then submits only the missing jobs. Delete a
#job's marker to have it submitted again
submit_once() {
    local marker="$1"
    shift
    if [ -e "$marker" ]; then
        return
    fi
    submit_throttled "$@"
    mkdir -p "$(dirname "$marker")"
    touch "$marker"
}

##############################################################
#SUBMISSION
##############################################################

for ((map = 0; map < num_maps; map++)); do
    map_seed=$((map_seed_offset + map))
    for ((chain = 1; chain <= num_chains; chain++)); do
        marker="$out_dir/submitted/map_${map_seed}_chain_${chain}"
        if [ -e "$marker" ]; then
            continue
        fi
        chain_seed=$((map_seed * CHAIN_SEED_STRIDE + chain))
        submit_once "$marker" \
            --job-name="${out_dir_name}_map_${map_seed}_chain_${chain}" \
            --output="$out_dir/slurm_logs/map_${map_seed}_chain_${chain}_%j.out" \
            --time="$time_limit" \
            run_1_chain.sh --map_seed "$map_seed" --chain "$chain" --chain_seed "$chain_seed" \
            "${job_args[@]}"
        echo "$map_seed $chain $chain_seed" >> "$audit"
    done
done
echo "all $((num_maps * num_chains)) chains submitted; output in $out_dir"
