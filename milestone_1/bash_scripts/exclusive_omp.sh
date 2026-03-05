#!/bin/bash
#
#SBATCH --mail-user=sonthalt@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=hpc_neural_net_openmp_milestone_1
#SBATCH --output=/home/sonthalt/hpc/project-3-winter-2026-sonthalt/milestone_1/bash_scripts/slurm/out/openmp.stdout
#SBATCH --error=/home/sonthalt/hpc/project-3-winter-2026-sonthalt/milestone_1/bash_scripts/slurm/out/openmp.stderr
#SBATCH --chdir=/home/sonthalt/hpc/project-3-winter-2026-sonthalt/milestone_1
#SBATCH --account=mpcs51087
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --time=00:00:25

echo "Loading modules..."
module load gcc/13.2.0

# Display loaded modules
echo "Successfully loaded modules."

export OMP_PROC_BIND=close
export OMP_PLACES=cores

# --- Build ---
echo "Building neural network binary..."
make

# Check if build was successful
if [ $? -ne 0 ]; then
    echo "Build FAILED! Exiting."
    exit 1
fi
echo "Build successful."

# --- Run Benchmarks with Different Thread Counts ---
echo "Available CPUs: $SLURM_CPUS_PER_TASK"

echo "--- Running with $SLURM_CPUS_PER_TASK threads ---"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
./neural_network $SLURM_CPUS_PER_TASK
echo "--- Completed run with $SLURM_CPUS_PER_TASK threads ---"
echo ""

make clean

# --- Run Animations ---
# echo "Running Animation script"
# python3 benchmark/animation.py
# echo "Animation script finished."