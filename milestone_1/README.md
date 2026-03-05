# Project 3, Milestone 1 - Neural Network CPU Implementation

## Overview
This project implements a basic Feed-Forward Neural Network in C, designed for training and inference on the MNIST dataset. This milestone focuses on a functional CPU implementation with basic performance metrics.

## Features
- **Language**: C (Standard C99/C11)
- **Parallelism**: OpenMP for multi-threaded execution.
- **Dataset**: MNIST digit classification.
- **Initialization**: Configurable weight/bias initialization.
- **Normalization**: Input pixels normalized to [0, 1].

## Directory Structure
- `src/`: C source files (e.g., `neural_network.c`).
- `include/`: Header files.
- `reports/`: Milestone reports and performance documentation.
- `bash_scripts/`: Scripts for running benchmarks on Midway3.
- `Makefile`: Build system configuration.

## Prerequisites
- GCC compiler (tested with version 13.2.0).
- OpenMP support.
- MNIST dataset files (must be placed in the `data/` directory).

## Build and Run

### Building the Project
To compile the neural network, run:
```bash
make
```

### Running the Neural Network
The number of threads can be passed as a command-line argument or handled via the provided SLURM script.

To run manually:
```bash
./neural_network [num_threads]
```

To run using the OpenMP script (recommended for Midway3):
```bash
bash_scripts/openmp.sh
```

## Performance Summary
| Metric | Value |
| --- | --- |
| Success Rate (Accuracy) | 97.78% |
| Training Time | 15.11s |
| Training Grind Rate | 79,366.63 samples/sec |
| Inference Time | 0.05s |
| Inference Grind Rate | 219,206.91 samples/sec |
| Learning Rate | 0.05 |
| Batch Size | 100 |
