// ============================================================================
// matrix_kernels.cu — CUDA kernels for GPU-accelerated matrix operations
// ============================================================================
// Key optimizations:
//   1. Shared-memory tiling: TILE_SIZE × TILE_SIZE blocks loaded into SMEM
//      to reduce global memory bandwidth by a factor of TILE_SIZE.
//   2. Memory coalescing: threads in a warp access consecutive memory
//   addresses.
//   3. Thread coarsening: each thread computes one output element, fully
//      utilizing the warp scheduler.
// ============================================================================

#include "matrix_kernels.cuh"
#include <cuda_runtime.h>
#include <stdio.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t stat = call;                                                \
    if (stat != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__,       \
              stat);                                                           \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ============================================================================
// Device Memory Management
// ============================================================================

GPUMatrix *gpu_matrix_create(u32 rows, u32 cols) {
  GPUMatrix *m = (GPUMatrix *)malloc(sizeof(GPUMatrix));
  m->rows = rows;
  m->cols = cols;
  m->size = (u64)rows * cols;

  CUDA_CHECK(cudaMalloc(&m->d_data, m->size * sizeof(f32)));
  CUDA_CHECK(cudaMemset(m->d_data, 0, m->size * sizeof(f32)));

  return m;
}

void gpu_matrix_upload(GPUMatrix *dst, const f32 *h_data) {
  CUDA_CHECK(cudaMemcpy(dst->d_data, h_data, dst->size * sizeof(f32),
                        cudaMemcpyHostToDevice));
}

void gpu_matrix_download(f32 *h_data, const GPUMatrix *src) {
  CUDA_CHECK(cudaMemcpy(h_data, src->d_data, src->size * sizeof(f32),
                        cudaMemcpyDeviceToHost));
}

void gpu_matrix_zero(GPUMatrix *m) {
  CUDA_CHECK(cudaMemset(m->d_data, 0, m->size * sizeof(f32)));
}

void gpu_matrix_free(GPUMatrix *m) {
  if (m) {
    if (m->d_data)
      cudaFree(m->d_data);
    free(m);
  }
}

// ============================================================================
// Tiled Shared-Memory Matrix Multiplication
// ============================================================================
// Computes C[M×N] = A[M×K] · B[K×N]
//
// Algorithm:
//   1. Each thread block computes a TILE_SIZE × TILE_SIZE sub-matrix of C.
//   2. The dot product is accumulated in tiles: for each tile t along the
//      K dimension, load A[row][t*TILE + tx] and B[t*TILE + ty][col] into
//      shared memory (one load per thread — coalesced).
//   3. __syncthreads() ensures the tile is fully loaded before computation.
//   4. Each thread computes TILE_SIZE multiply-adds from the shared tile.
//   5. After all tiles, write the accumulated result to global memory.
//
// Occupancy considerations (V100, sm_70):
//   - TILE_SIZE=32 → 32×32=1024 threads/block (max for sm_70)
//   - Shared memory per block: 2 × 32 × 32 × 4 bytes = 8 KB
//   - V100 has 96 KB shared memory/SM → ~12 blocks/SM (register-limited)
//   - Target: 80% occupancy (≈52 warps / 64 max warps per SM)
// ============================================================================
__global__ void tiled_matmul_kernel(const f32 *A, const f32 *B, f32 *C, u32 M,
                                    u32 N, u32 K) {
  // Shared memory tiles for A and B sub-matrices
  __shared__ f32 As[TILE_SIZE][TILE_SIZE];
  __shared__ f32 Bs[TILE_SIZE][TILE_SIZE];

  // Global row/col this thread is responsible for in C
  const u32 row = blockIdx.y * TILE_SIZE + threadIdx.y;
  const u32 col = blockIdx.x * TILE_SIZE + threadIdx.x;

  f32 sum = 0.0f;

  // Number of tiles needed to cover the K dimension
  const u32 num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

  for (u32 t = 0; t < num_tiles; t++) {
    // Collaborative loading: each thread loads one element into shared memory
    // Coalesced access: threads in a warp load consecutive columns
    const u32 a_col = t * TILE_SIZE + threadIdx.x;
    const u32 b_row = t * TILE_SIZE + threadIdx.y;

    // Boundary check — pad with zeros if outside matrix dimensions
    As[threadIdx.y][threadIdx.x] =
        (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

    Bs[threadIdx.y][threadIdx.x] =
        (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

    // Ensure entire tile is loaded before computation
    __syncthreads();

// Accumulate partial dot product from this tile
#pragma unroll
    for (u32 k = 0; k < TILE_SIZE; k++) {
      sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    // Ensure computation is complete before loading next tile
    __syncthreads();
  }

  // Write result to global memory
  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}

// ============================================================================
// Activation Kernels
// ============================================================================

// ReLU forward: out[i] = max(0, in[i])
__global__ void relu_forward_kernel(const f32 *in, f32 *out, u64 size) {
  u64 idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    out[idx] = fmaxf(0.0f, in[idx]);
  }
}

// ReLU backward: dZ[i] = dA[i] if Z[i] > 0, else 0
__global__ void relu_backward_kernel(const f32 *dA, const f32 *Z, f32 *dZ,
                                     u64 size) {
  u64 idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    dZ[idx] = (Z[idx] > 0.0f) ? dA[idx] : 0.0f;
  }
}

// ============================================================================
// Bias Addition (broadcast row vector across all rows)
// ============================================================================
// out[i][j] = in[i][j] + bias[j]
__global__ void bias_add_kernel(const f32 *in, const f32 *bias, f32 *out,
                                u32 rows, u32 cols) {
  u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * cols) {
    u32 j = idx % cols;
    out[idx] = in[idx] + bias[j];
  }
}

// ============================================================================
// Softmax (numerically stable, per-row)
// ============================================================================
// Each block handles one row. Uses shared memory for reductions.
//
// softmax(x_j) = exp(x_j - max(x)) / Σ_k exp(x_k - max(x))
__global__ void softmax_forward_kernel(const f32 *in, f32 *out, u32 rows,
                                       u32 cols) {
  extern __shared__ f32 sdata[];

  const u32 row = blockIdx.x;
  const u32 tid = threadIdx.x;

  if (row >= rows)
    return;

  const f32 *row_in = in + row * cols;
  f32 *row_out = out + row * cols;

  // --- Pass 1: find row maximum ---
  f32 max_val = -INFINITY;
  for (u32 j = tid; j < cols; j += blockDim.x) {
    max_val = fmaxf(max_val, row_in[j]);
  }
  sdata[tid] = max_val;
  __syncthreads();

  // Parallel reduction for max
  for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
    }
    __syncthreads();
  }
  max_val = sdata[0];
  __syncthreads();

  // --- Pass 2: exponentiate and sum ---
  f32 exp_sum = 0.0f;
  for (u32 j = tid; j < cols; j += blockDim.x) {
    f32 val = expf(row_in[j] - max_val);
    row_out[j] = val;
    exp_sum += val;
  }
  sdata[tid] = exp_sum;
  __syncthreads();

  // Parallel reduction for sum
  for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  exp_sum = sdata[0];
  __syncthreads();

  // --- Pass 3: normalize ---
  f32 inv_sum = 1.0f / exp_sum;
  for (u32 j = tid; j < cols; j += blockDim.x) {
    row_out[j] *= inv_sum;
  }
}

// ============================================================================
// Column-wise Sum (for bias gradient)
// ============================================================================
// dB[j] = Σᵢ dZ[i][j]
// Each block handles one column.
__global__ void col_sum_kernel(const f32 *dZ, f32 *dB, u32 rows, u32 cols) {
  u32 col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < cols) {
    f32 sum = 0.0f;
    for (u32 i = 0; i < rows; i++) {
      sum += dZ[i * cols + col];
    }
    dB[col] = sum;
  }
}

// ============================================================================
// SGD Weight Update
// ============================================================================
// W[i] -= lr * dW[i]
__global__ void sgd_update_kernel(f32 *W, const f32 *dW, f32 lr, u64 size) {
  u64 idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    W[idx] -= lr * dW[idx];
  }
}

// ============================================================================
// cuBLAS Matrix Multiply Wrapper
// ============================================================================
// Performs: C = alpha * op(A) * op(B) + beta * C  using cublasSgemm.
//
// Note: cuBLAS uses column-major storage. Since our matrices are row-major,
// we exploit the identity:  C = A · B  ↔  Cᵀ = Bᵀ · Aᵀ
// by swapping A and B and transposing the operation flags.
void cublas_matmul(cublasHandle_t handle, const GPUMatrix *A,
                   const GPUMatrix *B, GPUMatrix *C, int transA, int transB,
                   f32 alpha, f32 beta) {
  // Effective dimensions after transpose
  u32 M = transA ? A->cols : A->rows;
  u32 K = transA ? A->rows : A->cols;
  u32 N = transB ? B->rows : B->cols;

  // cuBLAS column-major: swap A/B and flip transpose flags
  cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;

  // Leading dimensions (in row-major, lda = number of columns of the stored
  // matrix)
  u32 lda = A->cols;
  u32 ldb = B->cols;
  u32 ldc = C->cols;

  // cublasSgemm(handle, opB, opA, N, M, K, &alpha, B, ldb, A, lda, &beta, C,
  // ldc) Swapped order because cuBLAS is column-major and our data is
  // row-major.
  CUBLAS_CHECK(cublasSgemm(handle, opB, opA, N, M, K, &alpha, B->d_data, ldb,
                           A->d_data, lda, &beta, C->d_data, ldc));
}
