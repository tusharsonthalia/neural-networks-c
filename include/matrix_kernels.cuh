#ifndef MATRIX_KERNELS_CUH
#define MATRIX_KERNELS_CUH

#include "types.h"
#include <cublas_v2.h>

#define TILE_SIZE 32

// ============================================================================
// GPU Matrix — device-side flat row-major buffer
// ============================================================================
typedef struct {
  f32 *d_data; // device pointer to contiguous row-major data
  u32 rows;
  u32 cols;
  u64 size; // rows * cols
} GPUMatrix;

// --- Device Memory Management -----------------------------------------------
GPUMatrix *gpu_matrix_create(u32 rows, u32 cols);
void gpu_matrix_upload(GPUMatrix *dst, const f32 *h_data);
void gpu_matrix_download(f32 *h_data, const GPUMatrix *src);
void gpu_matrix_zero(GPUMatrix *m);
void gpu_matrix_free(GPUMatrix *m);

// --- Custom CUDA Kernels ----------------------------------------------------

// Tiled shared-memory matrix multiplication: C = A · B
// Each thread block loads TILE_SIZE × TILE_SIZE sub-matrices of A and B into
// shared memory, computes partial dot products, and accumulates into C.
// Memory coalescing: threads in a warp read consecutive columns.
__global__ void tiled_matmul_kernel(const f32 *A, const f32 *B, f32 *C, u32 M,
                                    u32 N, u32 K);

// Element-wise ReLU activation: out[i] = max(0, in[i])
__global__ void relu_forward_kernel(const f32 *in, f32 *out, u64 size);

// ReLU backward: dZ[i] = dA[i] * (Z[i] > 0)
__global__ void relu_backward_kernel(const f32 *dA, const f32 *Z, f32 *dZ,
                                     u64 size);

// Bias addition (broadcast): out[i][j] = in[i][j] + bias[j]
__global__ void bias_add_kernel(const f32 *in, const f32 *bias, f32 *out,
                                u32 rows, u32 cols);

// Row-wise softmax (numerically stable): out[i] = softmax(in[i])
__global__ void softmax_forward_kernel(const f32 *in, f32 *out, u32 rows,
                                       u32 cols);

// Column-wise sum reduction for bias gradient: dB[j] = Σᵢ dZ[i][j]
__global__ void col_sum_kernel(const f32 *dZ, f32 *dB, u32 rows, u32 cols);

// Fused SGD weight update: W[i][j] -= lr * dW[i][j]
__global__ void sgd_update_kernel(f32 *W, const f32 *dW, f32 lr, u64 size);

// --- cuBLAS Wrapper ---------------------------------------------------------

// Matrix multiply using cuBLAS sgemm: C = alpha * op(A) * op(B) + beta * C
void cublas_matmul(cublasHandle_t handle, const GPUMatrix *A,
                   const GPUMatrix *B, GPUMatrix *C, int transA, int transB,
                   f32 alpha, f32 beta);

#endif
