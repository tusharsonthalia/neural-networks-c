---
header-includes:
  - \usepackage{float}
  - \usepackage{caption}
  - \usepackage{graphicx}
  - \captionsetup[table]{position=bottom, skip=6pt}
  - \makeatletter
  - \def\fps@table{H}
  - \def\fps@figure{H}
  - \makeatother
---

# Project 3, Milestone 1
### Name: Tushar Sonthalia
### CNet ID: sonthalt

## 1. Overview

This report documents the results of Milestone 1 for the HPC Project 3 neural network implementation.

### 1.1 Performance Metrics

- **Success rate:** 97.78%
- **Training Runtime:** 15.11 seconds
- **Training Grind Rate:** 79,366.63 samples/sec
- **Inference Runtime:** 0.05 secs
- **Inference Grind Rate:** 219,206.91 samples/sec
- **Learning Rate:** 0.05
- **Batch Size:** 100

## 1.2 Implementation Details

The code uses OpenMP for parallelism, with the number of threads configurable via command‑line argument. The `openmp.sh` script runs the neural network with the allocated CPU resources.

## 2. Environment

### 2.1 Hardware and Operating System

All experiments were executed on a single compute node on the Midway3 cluster with the following specifications:

- **Processor:** Dual-socket Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz
    - **Architecture:** x86_64 (Cascade Lake)
    - **Cores:** 48 physical cores total (2 sockets, 24 cores per socket)
    - **Hardware Threads:** 48 (Hyper-threading is disabled)
    - **Vector Extensions:** AVX, AVX2, and AVX-512
- **Cache Hierarchy:**
    - **L1 Cache:** 32K (Data) per core
    - **L2 Cache:** 1MB per core
    - **L3 Cache:** 35.75 MB shared per socket

### 2.2 Compiler and optimization flags used

The code was compiled using the following complier:

- gcc (GCC) 13.2.0

The following compilation flags were used:

- `-O3`: Enabling high-level optimizations.
- `-march=native`: Enables CPU Specific SIMD instructions.
- `-ffast-math`: Enables aggressive floating-point optimizations.
- `-ftlo`: Helps in better simd vectorization.
- `-fopenmp`: Enables parallelization using OpenMP.
- `-Wall -Wextra`: Enabling stricter warnings to ensure correctness.

<script type="text/javascript" src="http://cdn.mathjax.org/mathjax/latest/MathJax.js?config=TeX-AMS-MML_HTMLorMML"></script>
<script type="text/x-mathjax-config">
    MathJax.Hub.Config({ tex2jax: {inlineMath: [['$', '$']]}, messageStyle: "none" });
</script>