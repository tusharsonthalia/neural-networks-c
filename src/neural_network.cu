// ============================================================================
// neural_network.cu — GPU-accelerated MNIST neural network
// ============================================================================
// Same architecture as the CPU version (784 → 128 → 256 → 10), but all
// matrix operations are offloaded to CUDA kernels.
//
// Strategy:
//   - Training loop runs on the host (epoch iteration, batching, shuffling)
//   - Forward and backward pass computations run on the GPU
//   - Data is uploaded once; batch slicing uses device pointer arithmetic
//   - Weight updates happen entirely on the GPU (no host round-trip)
//
// The custom tiled matmul kernel can be swapped with cuBLAS by setting
// USE_CUBLAS=1 at compile time.
// ============================================================================

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <omp.h>

extern "C" {
#include "rng.h"
#include "timer.h"
#include "types.h"
}

#include "matrix_kernels.cuh"

#define BATCH_SIZE 100
#define EPOCHS 20
#define BLOCK_SIZE 256

// ============================================================================
// CPU-side Matrix (reused from CPU version for data loading)
// ============================================================================

typedef struct Matrix_ {
  f32 **matrix;
  f32 *data;
  u32 rows;
  u32 cols;
  u64 size;
} Matrix;

Matrix *matrix_create(u32 rows, u32 cols) {
  Matrix *m = (Matrix *)calloc(1, sizeof(Matrix));
  m->rows = rows;
  m->cols = cols;
  m->size = (u64)rows * cols;
  m->data = (f32 *)calloc(m->size, sizeof(f32));
  m->matrix = (f32 **)malloc(rows * sizeof(f32 *));
  for (u32 i = 0; i < rows; i++) {
    m->matrix[i] = &m->data[i * cols];
  }
  return m;
}

void matrix_free(Matrix *m) {
  if (m) {
    free(m->data);
    free(m->matrix);
    free(m);
  }
}

// ============================================================================
// GPU Layer — mirrors the CPU Layer struct but uses device memory
// ============================================================================

typedef struct {
  u32 input_dim;
  u32 nodes;
  int is_relu; // 1 = ReLU, 0 = softmax

  GPUMatrix *W;  // weights  (input_dim × nodes)
  GPUMatrix *b;  // bias     (1 × nodes)
  GPUMatrix *Z;  // pre-activation   (batch × nodes)
  GPUMatrix *A;  // post-activation  (batch × nodes)
  GPUMatrix *dZ; // pre-activation gradient
  GPUMatrix *dX; // input gradient (for backprop to prior layer)
  GPUMatrix *dW; // weight gradient accumulator
  GPUMatrix *dB; // bias gradient

  GPUMatrix *X_ref; // pointer to input (not owned, set during forward)
} GPULayer;

// ============================================================================
// Helper: MNIST Data Loading (identical to CPU version)
// ============================================================================

static u32 read_be_u32(FILE *fp) {
  u8 b[4];
  fread(b, 1, 4, fp);
  return ((u32)b[0] << 24) | ((u32)b[1] << 16) | ((u32)b[2] << 8) | (u32)b[3];
}

static void load_data(const char *image_file, const char *label_file,
                      Matrix **X, Matrix **Y, int n) {
  FILE *fp = fopen(image_file, "rb");
  assert(fp);
  read_be_u32(fp);
  u32 samples = read_be_u32(fp);
  u32 rows = read_be_u32(fp);
  u32 cols = read_be_u32(fp);
  u32 img_size = rows * cols;

  *X = matrix_create(samples, img_size);
  u8 *buf = (u8 *)malloc(samples * img_size);
  fread(buf, 1, samples * img_size, fp);
  for (u64 i = 0; i < (u64)samples * img_size; i++) {
    (*X)->data[i] = buf[i] / 255.0f;
  }
  free(buf);
  fclose(fp);

  fp = fopen(label_file, "rb");
  assert(fp);
  read_be_u32(fp);
  samples = read_be_u32(fp);
  *Y = matrix_create(samples, n);
  u8 label;
  for (u32 i = 0; i < samples; i++) {
    fread(&label, 1, 1, fp);
    (*Y)->matrix[i][label] = 1.0f;
  }
  fclose(fp);
}

static void shuffle_data(Matrix *a, Matrix *b, RNG *rng) {
  size_t a_row_bytes = a->cols * sizeof(f32);
  size_t b_row_bytes = b->cols * sizeof(f32);
  f32 *a_buf = (f32 *)malloc(a_row_bytes);
  f32 *b_buf = (f32 *)malloc(b_row_bytes);
  for (size_t i = a->rows - 1; i > 0; i--) {
    u32 j = prng_rand_r(rng) % (i + 1);
    memcpy(a_buf, a->matrix[i], a_row_bytes);
    memcpy(a->matrix[i], a->matrix[j], a_row_bytes);
    memcpy(a->matrix[j], a_buf, a_row_bytes);
    memcpy(b_buf, b->matrix[i], b_row_bytes);
    memcpy(b->matrix[i], b->matrix[j], b_row_bytes);
    memcpy(b->matrix[j], b_buf, b_row_bytes);
  }
  free(a_buf);
  free(b_buf);
}

// ============================================================================
// GPU Layer Operations
// ============================================================================

#ifndef USE_CUBLAS
#define USE_CUBLAS 0
#endif

static cublasHandle_t cublas_handle;

// Launch tiled matmul or cuBLAS depending on compile flag
static void gpu_matmul(const GPUMatrix *A, const GPUMatrix *B, GPUMatrix *C,
                       int transA, int transB) {
  u32 M = transA ? A->cols : A->rows;
  u32 K = transA ? A->rows : A->cols;
  u32 N = transB ? B->rows : B->cols;

#if USE_CUBLAS
  cublas_matmul(cublas_handle, A, B, C, transA, transB, 1.0f, 0.0f);
#else
  gpu_matrix_zero(C);

  if (!transA && !transB) {
    // C = A · B  (standard)
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    tiled_matmul_kernel<<<grid, block>>>(A->d_data, B->d_data, C->d_data, M, N,
                                         K);
  } else if (transA && !transB) {
    // C = Aᵀ · B → treat as A'[K×M]ᵀ → need to form Aᵀ or use cublas
    // For simplicity, use cuBLAS for transposed variants
    cublas_matmul(cublas_handle, A, B, C, transA, transB, 1.0f, 0.0f);
  } else if (!transA && transB) {
    // C = A · Bᵀ
    cublas_matmul(cublas_handle, A, B, C, transA, transB, 1.0f, 0.0f);
  } else {
    cublas_matmul(cublas_handle, A, B, C, transA, transB, 1.0f, 0.0f);
  }
#endif
}

static GPULayer *gpu_layer_create(u32 input_dim, u32 nodes, int is_relu,
                                  const char *initializer, RNG *rng) {
  GPULayer *layer = (GPULayer *)calloc(1, sizeof(GPULayer));
  layer->input_dim = input_dim;
  layer->nodes = nodes;
  layer->is_relu = is_relu;

  // Allocate device matrices
  layer->W = gpu_matrix_create(input_dim, nodes);
  layer->b = gpu_matrix_create(1, nodes);
  layer->Z = gpu_matrix_create(BATCH_SIZE, nodes);
  layer->A = gpu_matrix_create(BATCH_SIZE, nodes);
  layer->dZ = gpu_matrix_create(BATCH_SIZE, nodes);
  layer->dX = gpu_matrix_create(BATCH_SIZE, input_dim);
  layer->dW = gpu_matrix_create(input_dim, nodes);
  layer->dB = gpu_matrix_create(1, nodes);

  // Initialize weights on host, then upload
  u64 w_size = (u64)input_dim * nodes;
  f32 *h_weights = (f32 *)calloc(w_size, sizeof(f32));

  if (strcmp(initializer, "xavier_uniform") == 0) {
    f32 limit = sqrtf(6.0f / (input_dim + nodes));
    for (u64 i = 0; i < w_size; i++) {
      h_weights[i] = uniform_r(rng, -limit, limit);
    }
  } else if (strcmp(initializer, "xavier_normal") == 0) {
    f32 std_dev = sqrtf(2.0f / (input_dim + nodes));
    for (u64 i = 0; i < w_size; i++) {
      h_weights[i] = normal_r(rng, 0, std_dev);
    }
  }

  gpu_matrix_upload(layer->W, h_weights);
  free(h_weights);

  return layer;
}

// Forward pass: Z = X · W + b,  A = activation(Z)
static void gpu_layer_forward(GPULayer *layer, GPUMatrix *X) {
  layer->X_ref = X;

  // Z = X · W
  gpu_matmul(X, layer->W, layer->Z, 0, 0);

  // Z += bias (broadcast)
  u64 total = (u64)layer->Z->rows * layer->Z->cols;
  u32 blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
  bias_add_kernel<<<blocks, BLOCK_SIZE>>>(layer->Z->d_data, layer->b->d_data,
                                          layer->Z->d_data, layer->Z->rows,
                                          layer->Z->cols);

  // Activation
  if (layer->is_relu) {
    blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    relu_forward_kernel<<<blocks, BLOCK_SIZE>>>(layer->Z->d_data,
                                                layer->A->d_data, total);
  } else {
    // Softmax: one block per row, shared memory for reductions
    u32 threads = 256;
    softmax_forward_kernel<<<layer->Z->rows, threads, threads * sizeof(f32)>>>(
        layer->Z->d_data, layer->A->d_data, layer->Z->rows, layer->Z->cols);
  }
}

// Backward pass: compute gradients and update weights via SGD
static void gpu_layer_backward(GPULayer *layer, GPUMatrix *dA,
                               f32 learning_rate) {
  u64 total = (u64)dA->rows * dA->cols;
  u32 blocks;

  // dZ = dA ⊙ activation'(Z)
  if (layer->is_relu) {
    blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    relu_backward_kernel<<<blocks, BLOCK_SIZE>>>(dA->d_data, layer->Z->d_data,
                                                 layer->dZ->d_data, total);
  } else {
    // Softmax + cross-entropy: dZ already set to (output - Y) by caller
  }

  GPUMatrix *dZ = (layer->is_relu) ? layer->dZ : dA;
  f32 scaled_lr = learning_rate / layer->Z->rows;

  // dX = dZ · Wᵀ  (gradient for prior layer)
  gpu_matmul(dZ, layer->W, layer->dX, 0, 1);

  // dW = Xᵀ · dZ
  gpu_matmul(layer->X_ref, dZ, layer->dW, 1, 0);

  // W -= (lr / batch) * dW
  blocks = (layer->W->size + BLOCK_SIZE - 1) / BLOCK_SIZE;
  sgd_update_kernel<<<blocks, BLOCK_SIZE>>>(layer->W->d_data, layer->dW->d_data,
                                            scaled_lr, layer->W->size);

  // dB = colsum(dZ)
  blocks = (layer->b->cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
  col_sum_kernel<<<blocks, BLOCK_SIZE>>>(dZ->d_data, layer->dB->d_data,
                                         dZ->rows, dZ->cols);

  // b -= (lr / batch) * dB
  blocks = (layer->b->size + BLOCK_SIZE - 1) / BLOCK_SIZE;
  sgd_update_kernel<<<blocks, BLOCK_SIZE>>>(layer->b->d_data, layer->dB->d_data,
                                            scaled_lr, layer->b->size);
}

static void gpu_layer_free(GPULayer *layer) {
  if (!layer)
    return;
  gpu_matrix_free(layer->W);
  gpu_matrix_free(layer->b);
  gpu_matrix_free(layer->Z);
  gpu_matrix_free(layer->A);
  gpu_matrix_free(layer->dZ);
  gpu_matrix_free(layer->dX);
  gpu_matrix_free(layer->dW);
  gpu_matrix_free(layer->dB);
  free(layer);
}

// ============================================================================
// GPU Network
// ============================================================================

typedef struct {
  GPULayer **layers;
  u32 num_layers;
} GPUNetwork;

static GPUNetwork *gpu_network_create() {
  GPUNetwork *net = (GPUNetwork *)calloc(1, sizeof(GPUNetwork));
  net->layers = NULL;
  net->num_layers = 0;
  return net;
}

static void gpu_network_add(GPUNetwork *net, GPULayer *layer) {
  net->num_layers++;
  net->layers =
      (GPULayer **)realloc(net->layers, sizeof(GPULayer *) * net->num_layers);
  net->layers[net->num_layers - 1] = layer;
}

// Forward pass through all layers
static GPUMatrix *gpu_network_forward(GPUNetwork *net, GPUMatrix *X) {
  GPUMatrix *input = X;
  for (u32 i = 0; i < net->num_layers; i++) {
    gpu_layer_forward(net->layers[i], input);
    input = net->layers[i]->A;
  }
  return input;
}

// Backward pass through all layers in reverse
static void gpu_network_backward(GPUNetwork *net, GPUMatrix *dA, f32 lr) {
  GPUMatrix *grad = dA;
  for (int i = net->num_layers - 1; i >= 0; i--) {
    gpu_layer_backward(net->layers[i], grad, lr);
    grad = net->layers[i]->dX;
  }
}

static void gpu_network_free(GPUNetwork *net) {
  for (u32 i = 0; i < net->num_layers; i++) {
    gpu_layer_free(net->layers[i]);
  }
  free(net->layers);
  free(net);
}

// ============================================================================
// Cross-entropy cost (computed on host for monitoring)
// ============================================================================
static f32 compute_cost_host(const f32 *output, const f32 *Y, u32 rows,
                             u32 cols) {
  f32 epsilon = 1e-12f;
  f32 total = 0.0f;
  for (u32 i = 0; i < rows; i++) {
    for (u32 j = 0; j < cols; j++) {
      u64 idx = (u64)i * cols + j;
      total += Y[idx] * logf(output[idx] + epsilon);
    }
  }
  return -total / rows;
}

// Argmax accuracy (computed on host)
static void compare_predictions_host(const f32 *y, const f32 *y_pred, u32 rows,
                                     u32 cols) {
  u32 correct = 0;
  for (u32 i = 0; i < rows; i++) {
    u32 y_max_idx = 0, yp_max_idx = 0;
    f32 y_max = -INFINITY, yp_max = -INFINITY;
    for (u32 j = 0; j < cols; j++) {
      u64 idx = (u64)i * cols + j;
      if (y[idx] > y_max) {
        y_max = y[idx];
        y_max_idx = j;
      }
      if (y_pred[idx] > yp_max) {
        yp_max = y_pred[idx];
        yp_max_idx = j;
      }
    }
    if (y_max_idx == yp_max_idx)
      correct++;
  }
  printf("Predictions: %u/%u accurate\n", correct, rows);
}

// ============================================================================
// Subtract kernel for loss gradient: dZ = output - Y
// ============================================================================
__global__ void subtract_kernel(const f32 *a, const f32 *b, f32 *out,
                                u64 size) {
  u64 idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    out[idx] = a[idx] - b[idx];
  }
}

// ============================================================================
// Main — CUDA MNIST Training
// ============================================================================
// Architecture: 784 → 128 (ReLU) → 256 (ReLU) → 10 (Softmax)
// Loss:         Cross-Entropy
// Optimizer:    Mini-Batch SGD (batch_size=100, lr=0.05, 20 epochs)
// ============================================================================
int main(int argc, char **argv) {
  (void)argc;
  (void)argv;

  // --- cuBLAS init ---
  cublasCreate(&cublas_handle);

  // --- Load MNIST data ---
  Matrix *train_images, *train_labels, *test_images, *test_labels;
  load_data("data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte",
            &train_images, &train_labels, 10);
  load_data("data/t10k-images.idx3-ubyte", "data/t10k-labels.idx1-ubyte",
            &test_images, &test_labels, 10);

  assert(train_images->rows == 60000 && train_images->cols == 784);
  assert(test_images->rows == 10000 && test_images->cols == 784);

  RNG *rng = rng_create(42);

  // --- Build GPU network ---
  GPUNetwork *model = gpu_network_create();
  gpu_network_add(model, gpu_layer_create(784, 128, 1, "xavier_uniform", rng));
  gpu_network_add(model, gpu_layer_create(128, 256, 1, "xavier_uniform", rng));
  gpu_network_add(model, gpu_layer_create(256, 10, 0, "xavier_uniform", rng));

  // --- Allocate GPU batch buffers ---
  GPUMatrix *d_x_batch = gpu_matrix_create(BATCH_SIZE, 784);
  GPUMatrix *d_y_batch = gpu_matrix_create(BATCH_SIZE, 10);
  GPUMatrix *d_loss_grad = gpu_matrix_create(BATCH_SIZE, 10);

  u32 num_batches = (train_images->rows + BATCH_SIZE - 1) / BATCH_SIZE;

  // Host buffers for batch slicing
  f32 *h_output = (f32 *)malloc(BATCH_SIZE * 10 * sizeof(f32));

  // --- Training ---
  Timer *timer = timer_init();
  timer_start(timer);

  for (u32 epoch = 0; epoch < EPOCHS; epoch++) {
    shuffle_data(train_images, train_labels, rng);

    for (u32 batch = 0; batch < num_batches; batch++) {
      u32 start = batch * BATCH_SIZE;
      u32 end = start + BATCH_SIZE;
      if (end > train_images->rows)
        end = train_images->rows;
      u32 rows = end - start;

      // Upload batch to GPU
      CUDA_CHECK(cudaMemcpy(d_x_batch->d_data, &train_images->data[start * 784],
                            rows * 784 * sizeof(f32), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_y_batch->d_data, &train_labels->data[start * 10],
                            rows * 10 * sizeof(f32), cudaMemcpyHostToDevice));

      // Forward pass
      GPUMatrix *output = gpu_network_forward(model, d_x_batch);

      // Loss gradient: dZ_output = softmax_output - Y
      u64 grad_size = (u64)rows * 10;
      u32 grad_blocks = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
      subtract_kernel<<<grad_blocks, BLOCK_SIZE>>>(
          output->d_data, d_y_batch->d_data, d_loss_grad->d_data, grad_size);

      // Backward pass (output layer's dZ is the loss gradient)
      gpu_network_backward(model, d_loss_grad, 0.05f);
    }
  }

  cudaDeviceSynchronize();
  f32 train_time = timer_end(timer) / 1000000.0f;
  printf("\nTraining Runtime: %.6f\n", train_time);
  printf("Training Grind Rate: %.3f samples/sec\n",
         (train_images->rows * EPOCHS) / train_time);

  // --- Inference on test set ---
  u32 test_batches = (test_images->rows + BATCH_SIZE - 1) / BATCH_SIZE;
  f32 *all_preds = (f32 *)calloc((u64)test_images->rows * 10, sizeof(f32));

  timer_start(timer);

  for (u32 batch = 0; batch < test_batches; batch++) {
    u32 start = batch * BATCH_SIZE;
    u32 end = start + BATCH_SIZE;
    if (end > test_images->rows)
      end = test_images->rows;
    u32 rows = end - start;

    CUDA_CHECK(cudaMemcpy(d_x_batch->d_data, &test_images->data[start * 784],
                          rows * 784 * sizeof(f32), cudaMemcpyHostToDevice));

    GPUMatrix *output = gpu_network_forward(model, d_x_batch);

    CUDA_CHECK(cudaMemcpy(&all_preds[start * 10], output->d_data,
                          rows * 10 * sizeof(f32), cudaMemcpyDeviceToHost));
  }

  cudaDeviceSynchronize();
  f32 test_time = timer_end(timer) / 1000000.0f;

  compare_predictions_host(test_labels->data, all_preds, test_images->rows, 10);

  printf("\nInference Runtime: %.6f\n", test_time);
  printf("Inference Grind Rate: %.3f samples/sec\n",
         test_images->rows / test_time);

  // --- Cleanup ---
  free(all_preds);
  free(h_output);
  gpu_matrix_free(d_x_batch);
  gpu_matrix_free(d_y_batch);
  gpu_matrix_free(d_loss_grad);
  gpu_network_free(model);
  matrix_free(train_images);
  matrix_free(train_labels);
  matrix_free(test_images);
  matrix_free(test_labels);
  rng_free(rng);
  cublasDestroy(cublas_handle);

  return 0;
}
