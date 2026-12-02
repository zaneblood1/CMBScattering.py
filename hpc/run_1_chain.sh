#!/bin/bash

#One chain on one map. submit_chains.sh submits this script once per (map, chain) and passes
#every setting as --<name> <value>; they are handed to run_1_chain.py unchanged. The driver
#also sets the job's name, its log file (--output) and, through --time, its time limit.
#SBATCH --time=24:00:00 #run job for max X amount of time...
#SBATCH --nodes=1 #i.e. the number of machines to run on... Since no MPI just set to 1
#SBATCH --ntasks=1 #number of processor cores / tasks... Since no MPI just set to 1
#SBATCH --mem-per-cpu=16G   #memory per CPU core
#SBATCH --mail-type=FAIL #mail updates on failure only (to SBATCH_MAIL_USER, see hpc_local.sh)
#SBATCH --cpus-per-task=4 #This is the flag that actually increases CPUs for JAX

#the Python environment and the other machine-specific setup; SLURM_SUBMIT_DIR is this
#folder, since the driver submits from it
source "$SLURM_SUBMIT_DIR/../hpc_local.sh" || exit 1
python3 "$SLURM_SUBMIT_DIR/run_1_chain.py" "$@"
