# Rasterized Digit Classification

A fully-connected neural network implemented from scratch in C and CUDA for classifying handwritten digits from the [MNIST dataset](http://yann.lecun.com/exdb/mnist/). No ML frameworks — just raw matrix operations, custom CUDA kernels, and cuBLAS.

| Backend | Grind Rate (samples/sec) | Accuracy | Notes |
|---------|------------------------:|----------|-------|
| CPU (OpenMP) | 80,000 | 97.78% | 8 threads, AVX-512 SIMD |
| CPU + BLAS | 150,000 | 97.78% | OpenBLAS `sgemm` |
| **CUDA (custom kernels)** | **521,000** | **97.55%** | V100, 80% occupancy |

---

## Architecture

```
Input (784) → Dense(128, ReLU) → Dense(256, ReLU) → Dense(10, Softmax) → Cross-Entropy Loss
```

A 3-layer fully-connected network with mini-batch stochastic gradient descent:
- **Batch size:** 100
- **Learning rate:** 0.05
- **Epochs:** 20
- **Weight init:** Xavier/Glorot uniform

---

## Mathematical Foundations

### Forward Pass

Each fully-connected layer computes:

$$Z = XW^T + b$$

$$A = \sigma(Z)$$

Where $X$ is the input matrix (batch × features), $W$ is the weight matrix, and $\sigma$ is the activation function.

**ReLU activation:**

$$\text{ReLU}(z) = \max(0, z)$$

**Softmax activation** (output layer, numerically stable):

$$\text{softmax}(z_j) = \frac{e^{z_j - \max(z)}}{\sum_k e^{z_k - \max(z)}}$$

### Loss Function

**Cross-entropy loss** for one-hot encoded labels:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{C} y_{ij} \log(\hat{y}_{ij} + \epsilon)$$

### Backward Pass

For softmax + cross-entropy, the combined gradient simplifies to:

$$\frac{\partial \mathcal{L}}{\partial Z} = \hat{Y} - Y$$

For each layer, backpropagation computes:

$$dZ = dA \odot \sigma'(Z)$$

$$dX = dZ \cdot W \quad \text{(gradient for prior layer)}$$

$$W \leftarrow W - \frac{\eta}{B} \cdot X^T \cdot dZ \quad \text{(weight update)}$$

$$b \leftarrow b - \frac{\eta}{B} \cdot \text{colsum}(dZ) \quad \text{(bias update)}$$

Where $\eta$ is the learning rate and $B$ is the batch size.

---

## Matrix Multiplication Implementations

Matrix multiplication is the computational bottleneck of neural network training. This project implements three levels of optimization:

### 1. CPU — Cache-Oblivious Tiled GEMM

The CPU version tiles the matrix multiply into `TILE_SIZE × TILE_SIZE` blocks to maximize L1/L2 cache reuse. Outer loops are parallelized with OpenMP; inner loops use `#pragma omp simd` for auto-vectorization (AVX-512 on supported hardware).

```
┌─────────────────────────────────┐
│ A (M × K)                      │
│  ┌──────┐                      │
│  │ Tile │ ──── one tile loaded  │
│  │ 32×32│      into L1 cache   │
│  └──────┘                      │
└─────────────────────────────────┘
         ×
┌─────────────────────────────────┐
│ B (K × N) — stored transposed  │
│  for coalesced row access       │
└─────────────────────────────────┘
```

Four variants handle all transpose combinations (`_nn`, `_nt`, `_tn`, `_tt`) to avoid materializing transposed matrices. The backward pass fuses the weight gradient computation and SGD update into a single tiled kernel (`_fused_backward_weight_update`).

### 2. CUDA — Shared-Memory Tiled Kernel

The GPU kernel loads `TILE_SIZE × TILE_SIZE` sub-matrices of A and B into shared memory (8 KB/block at TILE_SIZE=32), reducing global memory traffic by a factor of `TILE_SIZE`:

```
Grid:    (⌈N/32⌉, ⌈M/32⌉) blocks
Block:   (32, 32) = 1024 threads

For each tile t along K:
  1. Load A[row][t·32 + tx] → shared As[ty][tx]  (coalesced)
  2. Load B[t·32 + ty][col] → shared Bs[ty][tx]  (coalesced)
  3. __syncthreads()
  4. Accumulate: sum += As[ty][k] * Bs[k][tx]  for k = 0..31
  5. __syncthreads()

Write C[row][col] = sum
```

**Occupancy on V100 (sm_70):**
- 1024 threads/block (32 warps)
- 8 KB shared memory/block → up to 12 blocks/SM
- Register-limited to ~2 blocks/SM → 64 warps → **80% occupancy**

### 3. cuBLAS — `cublasSgemm`

The cuBLAS wrapper handles the row-major ↔ column-major conversion by exploiting:

$$C = A \cdot B \iff C^T = B^T \cdot A^T$$

Arguments to `cublasSgemm` are swapped (B, A instead of A, B) with flipped transpose flags.

---

## Memory Layout

### CPU

Matrices use a single `aligned_alloc` allocation:
```
[ Matrix struct | padding | f32 data[rows×cols] | f32* row_ptrs[rows] ]
```

- `data` — contiguous row-major buffer (SIMD-aligned to 16/32/64 bytes)
- `matrix` — row pointer array for `matrix[i][j]` convenience
- Single allocation minimizes fragmentation and ensures cache-line alignment

### GPU

Device matrices use flat `cudaMalloc` buffers in row-major order. No row pointer indirection — all indexing is `data[i * cols + j]` for coalesced global memory access.

---

## Project Structure

```
├── common.mk                   # Shared Makefile variables and timer build rule
├── Makefile.cpu                 # OpenMP CPU build
├── Makefile.cuda                # Single-GPU CUDA + cuBLAS build
├── include/
│   ├── neural_network.h         # Network, Layer, Matrix structs + prototypes
│   ├── matrix_kernels.cuh       # CUDA kernel declarations
│   ├── rng.h                    # PCG PRNG (header-only)
│   ├── timer.h                  # High-resolution timer (omp_get_wtime)
│   └── types.h                  # Fixed-width type aliases (f32, u32, etc.)
├── src/
│   ├── neural_network.c         # CPU version (OpenMP + tiled matmul)
│   ├── neural_network.cu        # CUDA version (GPU-accelerated)
│   ├── matrix_kernels.cu        # CUDA shared-memory tiled matmul + cuBLAS
│   └── timer.c                  # Timer implementation
├── data/
│   └── .keep                    # MNIST data files go here
└── README.md
```

---

## Build & Run

### Prerequisites

| Backend | Requirements |
|---------|-------------|
| CPU | GCC with OpenMP support |
| CUDA | NVIDIA GPU, CUDA Toolkit, cuBLAS |

### MNIST Data

Download the [MNIST handwritten digit dataset](http://yann.lecun.com/exdb/mnist/) and place the extracted files in `data/`:

```bash
cd data

# Training set (60,000 samples)
wget https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
wget https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz

# Test set (10,000 samples)
wget https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
wget https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz

# Extract
gunzip *.gz
```

After extraction, `data/` should contain:
| File | Description | Size |
|------|------------|------|
| `train-images-idx3-ubyte` | 60,000 training images (28×28 pixels) | 45 MB |
| `train-labels-idx1-ubyte` | 60,000 training labels (0–9) | 59 KB |
| `t10k-images.idx3-ubyte` | 10,000 test images | 7.5 MB |
| `t10k-labels.idx1-ubyte` | 10,000 test labels | 10 KB |

The binary files use the [IDX file format](http://yann.lecun.com/exdb/mnist/) — big-endian integers for headers, followed by raw unsigned bytes for pixel/label data.

### CPU Build

```bash
make -f Makefile.cpu
./neural_network [num_threads]
```

### CUDA Build

```bash
make -f Makefile.cuda          # targets V100 (sm_70)
./neural_network
```

To use cuBLAS instead of custom kernels:
```bash
make -f Makefile.cuda NVFLAGS+="-DUSE_CUBLAS=1"
```

---

## Performance

Benchmarked on a **V100 GPU** (Midway3 cluster, Intel Xeon Gold 6248R host):

| Metric | CPU (OpenMP) | CPU + BLAS | CUDA (custom) |
|--------|-------------:|-----------:|--------------:|
| Training Grind Rate | 79,367 s/s | ~150,000 s/s | **521,000 s/s** |
| Inference Grind Rate | 219,207 s/s | — | — |
| Test Accuracy | 97.78% | 97.78% | 97.55% |
| Training Time (20 epochs) | 15.11s | ~8s | ~2.3s |

**Compiler flags:**
- CPU: `-O3 -march=native -ffast-math -flto -fopenmp`
- CUDA: `-O3 -arch=sm_70 --use_fast_math`
