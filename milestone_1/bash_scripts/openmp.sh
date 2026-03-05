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
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --threads-per-core=1
#SBATCH --time=00:15:00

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
echo "Running neural network with varying thread counts..."
echo "=================================================="

# Define all possible thread counts
ALL_THREAD_COUNTS=(48 40 32 24 16 12 8 4 2 1)

# Filter to only include thread counts <= available CPUs
THREAD_COUNTS=()
for num_threads in "${ALL_THREAD_COUNTS[@]}"; do
    if [ $num_threads -le $SLURM_CPUS_PER_TASK ]; then
        THREAD_COUNTS+=($num_threads)
    fi
done

echo "Testing with thread counts: ${THREAD_COUNTS[@]}"
echo ""

# Loop through each thread count
for num_threads in "${THREAD_COUNTS[@]}"; do
    echo "--- Running with $num_threads threads ---"
    export OMP_NUM_THREADS=$num_threads
    ./neural_network $num_threads
    echo "--- Completed run with $num_threads threads ---"
    echo ""
done

make clean

# --- Run Animations ---
# echo "Running Animation script"
# python3 benchmark/animation.py
# echo "Animation script finished."