#Machine-specific setup for the HPC scripts in hpc/. Copy this file to hpc_local.sh at the
#repo root (hpc_local.sh is gitignored) and fill in your own values:
#    cp hpc_local.example.sh hpc_local.sh
#
#The driver (bash hpc/submit_chains.sh) and every job it submits source hpc_local.sh, so
#nothing personal lives in the tracked scripts.

#the Python environment the jobs run in, with this package (pip install -e ".[pysm]") and
#cmb_lensing installed. Either a venv:
source /path/to/venvs/myenv/bin/activate
#or a conda environment:
# source /path/to/miniconda3/etc/profile.d/conda.sh
# conda activate myenv

#optional: nodes no job may run on, comma separated. The driver passes it to sbatch as
#--exclude; sbatch reads no environment variable for this
export EXCLUDE_NODES=

#where Slurm mails job failures. sbatch reads SBATCH_MAIL_USER from the environment, so every
#job the driver submits picks it up
export SBATCH_MAIL_USER=you@example.edu

#optional: the submission throttle of hpc/submit_chains.sh (defaults 85 jobs, 60 s). Set
#MAX_QUEUED_JOBS a few jobs below the cluster's cap on queued + running jobs
export MAX_QUEUED_JOBS=85
export SUBMIT_POLL_SECONDS=60

#Shortcuts for the login shell. To have them at every login, add to ~/.bashrc:
#    source /path/to/CMBScattering.py/hpc_local.sh
#
#run_driver <driver.sh> [--<name>=<value> ...]: start a driver under nohup, so it keeps
#submitting after you log out. Its output goes to submit_<out_dir_name>.log in the driver's
#folder (submit_<driver name>.log without an --out_dir_name). After a login node reboot, give
#the same command again: the jobs already submitted are skipped (submit_once)
#    run_driver hpc/submit_chains.sh --dust_model=pysm --num_maps=100 --out_dir_name=pysm_100
run_driver() {
    local driver="$1"
    shift
    local run_name
    run_name=$(basename "$driver" .sh)
    local argument
    for argument in "$@"; do
        if [[ "$argument" == --out_dir_name=* ]]; then
            run_name="${argument#--out_dir_name=}"
        fi
    done
    local log
    log="$(dirname "$driver")/submit_$run_name.log"
    nohup bash "$driver" "$@" > "$log" 2>&1 < /dev/null &
    echo "driver started (process $!); follow it with: tail -f $log"
}

#kill_driver <text>: stop every running driver of yours whose command line holds the text (a
#driver's file name stops all its runs, an out_dir_name stops that run). Without an argument
#it only lists the running drivers. The jobs already submitted are NOT cancelled (scancel)
#    kill_driver pysm_100
kill_driver() {
    if [ -z "$1" ]; then
        pgrep -u "$USER" -af "^bash .*\.sh"
        return
    fi
    #list what is about to be stopped, then stop it
    pgrep -u "$USER" -af "^bash .*$1" && pkill -u "$USER" -f "^bash .*$1"
}
