#include "neural_network.h"
#include <assert.h>
#include <math.h>
#include <omp.h>
#include <string.h>

#define BATCH_SIZE 100
#define EPOCHS 20
#define TILE_SIZE 32

// Alignment for SIMD vector loads — auto-detect AVX-512/AVX/SSE
#if defined(__AVX512F__)
#define ALIGNMENT 64
#elif defined(__AVX__) || defined(__AVX2__)
#define ALIGNMENT 32
#else
#define ALIGNMENT 16
#endif

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define string_equality(a, b) ((strcmp((a), (b)) == 0) ? 1 : 0)
#define matrix_shape(x, name)                                                  \
  (printf("%s:\tRows: %u\tCols: %u\tSize: %llu\n",                             \
          ((string_equality((name), "")) ? "Matrix" : (name)), (x->rows),      \
          (x->cols), (x->size)))

// ============================================================================
// Helper Functions
// ============================================================================

// Read a big-endian 32-bit unsigned integer (MNIST IDX file format)
u32 read_be_u32(FILE *fp) {
  u8 b[4];
  fread(b, 1, 4, fp);
  return ((u32)b[0] << 24) | ((u32)b[1] << 16) | ((u32)b[2] << 8) | (u32)b[3];
}

// Load MNIST images and labels from IDX binary files.
// Images are normalized to [0,1]; labels are one-hot encoded into n classes.
void load_data(const string image_filename, const string label_filename,
               Matrix **X, Matrix **Y, const int n) {
  FILE *fp_img = fopen(image_filename, "rb");
  if (!fp_img) {
    printf("Error: Unable to read image data.\n");
    exit(-1);
  }

  // IDX header: magic, num_samples, rows, cols
  read_be_u32(fp_img); // magic number (unused)
  u32 samples = read_be_u32(fp_img);
  const u32 rows = read_be_u32(fp_img);
  const u32 cols = read_be_u32(fp_img);
  const u32 image_size = rows * cols;

  *X = matrix_create(samples, image_size);

  u8 *buffer = malloc(samples * image_size);
  if (!buffer) {
    printf("Error: Unable to read image data.\n");
    exit(-1);
  }
  fread(buffer, 1, samples * image_size, fp_img);

// Normalize pixel values from [0, 255] → [0.0, 1.0]
#pragma omp parallel for simd default(none)                                    \
    shared(X, buffer, samples, image_size)
  for (size_t i = 0; i < samples * image_size; i++) {
    (*X)->data[i] = buffer[i] / 255.0f;
  }

  free(buffer);
  fclose(fp_img);

  FILE *fp_label = fopen(label_filename, "rb");
  if (!fp_label) {
    printf("Error: Unable to read image label.\n");
    exit(-1);
  }

  read_be_u32(fp_label); // magic number (unused)
  samples = read_be_u32(fp_label);

  // One-hot encode labels: Y[i][label] = 1.0
  *Y = matrix_create(samples, n);

  u8 label;
  for (size_t i = 0; i < samples; i++) {
    fread(&label, 1, 1, fp_label);
    (*Y)->matrix[i][label] = 1.0f;
  }

  fclose(fp_label);
}

// Compare one-hot ground truth against network predictions (argmax accuracy)
void compare_predictions(const Matrix *y, const Matrix *y_pred) {
  u32 correct_predictions = 0;

  for (size_t i = 0; i < y->rows; i++) {
    f32 y_max = -INFINITY;
    f32 y_pred_max = -INFINITY;
    size_t y_argmax = 0;
    size_t y_pred_argmax = 0;

    f32 *y_row = y->matrix[i];
    f32 *yp_row = y_pred->matrix[i];

    for (size_t j = 0; j < y->cols; j++) {
      if (y_row[j] > y_max) {
        y_max = y_row[j];
        y_argmax = j;
      }
      if (yp_row[j] > y_pred_max) {
        y_pred_max = yp_row[j];
        y_pred_argmax = j;
      }
    }

    if (y_argmax == y_pred_argmax) {
      correct_predictions++;
    }
  }

  printf("Predictions: %u/%u accurate\n", correct_predictions, y->rows);
}

// Fisher-Yates shuffle — randomly permute rows of X and Y in unison
void shuffle_data(Matrix *a, Matrix *b, RNG *rng) {
  const size_t a_row_size = a->cols * sizeof(f32);
  const size_t b_row_size = b->cols * sizeof(f32);
  f32 *a_buffer = malloc(a_row_size);
  f32 *b_buffer = malloc(b_row_size);

  for (size_t i = a->rows - 1; i > 0; i--) {
    u32 j = prng_rand_r(rng) % (i + 1);
    // Swap rows for a
    memcpy(a_buffer, a->matrix[i], a_row_size);
    memcpy(a->matrix[i], a->matrix[j], a_row_size);
    memcpy(a->matrix[j], a_buffer, a_row_size);

    // Swap rows for b
    memcpy(b_buffer, b->matrix[i], b_row_size);
    memcpy(b->matrix[i], b->matrix[j], b_row_size);
    memcpy(b->matrix[j], b_buffer, b_row_size);
  }

  free(a_buffer);
  free(b_buffer);
}

// Extract a contiguous batch of rows from the full dataset into pre-allocated
// batch matrices
void get_batches(const Matrix *X, const Matrix *Y, Matrix *x_batch,
                 Matrix *y_batch, const u16 batch_size, const u16 batch_num) {
  const u32 start_idx = batch_num * batch_size;
  u32 end_idx = start_idx + batch_size;

  if (end_idx > X->rows) {
    end_idx = X->rows;
  }

  const u32 num_rows = end_idx - start_idx;

  memcpy(x_batch->data, &X->data[start_idx * X->cols],
         num_rows * X->cols * sizeof(f32));
  memcpy(y_batch->data, &Y->data[start_idx * Y->cols],
         num_rows * Y->cols * sizeof(f32));
}

// ============================================================================
// Matrix Functions
// ============================================================================

// Compute total allocation size for a matrix (struct + data + row pointers)
size_t matrix_compute_size(const u32 rows, const u32 cols) {
  size_t data_size = rows * cols;
  size_t matrix_size = rows;
  size_t total_size =
      sizeof(Matrix) + data_size * sizeof(f32) + matrix_size * sizeof(f32 *);

  return total_size;
}

// Allocate a matrix with a single aligned allocation.
// Memory layout: [Matrix struct | alignment padding | f32 data | f32* row_ptrs]
// This ensures the data buffer is SIMD-aligned for vectorized operations.
Matrix *matrix_create(const u32 rows, const u32 cols) {
  size_t struct_size = sizeof(Matrix);
  size_t data_size = rows * cols * sizeof(f32);
  size_t ptrs_size = rows * sizeof(f32 *);

  // Align data offset to SIMD boundary
  size_t data_offset = (struct_size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
  size_t total_size = data_offset + data_size + ptrs_size;

  total_size = (total_size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);

  Matrix *matrix;

  matrix = (Matrix *)aligned_alloc(ALIGNMENT, total_size);

  if (!matrix) {
    printf("Error: Unable to allocate memory for matrix");
    exit(-1);
  }

  memset(matrix, 0, total_size);
  matrix->rows = rows;
  matrix->cols = cols;
  matrix->size = rows * cols;

  matrix->data = (f32 *)((char *)matrix + data_offset);
  matrix->matrix = (f32 **)(matrix->data + matrix->size);

// Set row pointers for 2D indexing (matrix->matrix[i][j])
#pragma omp simd
  for (size_t i = 0; i < rows; i++) {
    matrix->matrix[i] = &matrix->data[i * cols];
  }

  return matrix;
}

void matrix_copy(const Matrix *a, Matrix *out) {
  assert(a->rows == out->rows);
  assert(a->cols == out->cols);

#pragma omp simd
  for (size_t i = 0; i < a->size; i++) {
    out->data[i] = a->data[i];
  }
}

// Element-wise addition with broadcasting support:
//   - If b is (1 × cols): broadcast b across all rows of a (bias addition)
//   - If b is (rows × cols): standard element-wise addition
void matrix_add(const Matrix *a, const Matrix *b, Matrix *out) {
  if (b->cols == a->cols && b->rows == 1) {
    const f32 *b_row = b->matrix[0];

    for (size_t i = 0; i < a->rows; i++) {
      f32 *out_row = out->matrix[i];
      const f32 *a_row = a->matrix[i];

#pragma omp simd
      for (size_t j = 0; j < a->cols; j++) {
        out_row[j] = a_row[j] + b_row[j];
      }
    }
  } else if (b->cols == a->cols && b->rows == a->rows) {
#pragma omp simd
    for (size_t i = 0; i < a->size; i++) {
      out->data[i] = a->data[i] + b->data[i];
    }
  } else {
    printf("Error: unable to process operation matrix_add\n");
    exit(-1);
  }
}

// Element-wise subtraction with broadcasting (same semantics as matrix_add)
void matrix_subtract(const Matrix *a, const Matrix *b, Matrix *out) {
  if (b->cols == a->cols && b->rows == 1) {
    const f32 *b_row = b->matrix[0];

    for (size_t i = 0; i < a->rows; i++) {
      f32 *out_row = out->matrix[i];
      const f32 *a_row = a->matrix[i];

#pragma omp simd
      for (size_t j = 0; j < a->cols; j++) {
        out_row[j] = a_row[j] - b_row[j];
      }
    }
  } else if (b->cols == a->cols && b->rows == a->rows) {
#pragma omp simd
    for (size_t i = 0; i < a->size; i++) {
      out->data[i] = a->data[i] - b->data[i];
    }
  } else {
    printf("Error: unable to process operation matrix_subtract\n");
    exit(-1);
  }
}

// ============================================================================
// Tiled Matrix Multiplication (CPU)
// ============================================================================
// All variants use cache-oblivious tiling with TILE_SIZE × TILE_SIZE blocks
// to maximize L1/L2 cache reuse. The outer loops are parallelized with OpenMP
// and inner loops use SIMD vectorization pragmas.
//
// Naming convention: _matrix_multiply_XY where X,Y ∈ {n,t}
//   n = normal (no transpose), t = transposed
//   e.g. _nt means A * Bᵀ
// ============================================================================

// Cache-oblivious tiled transpose: out = Aᵀ
static inline void _matrix_transpose_update(const Matrix *restrict a,
                                            Matrix *restrict out) {
  const size_t I = a->rows;
  const size_t J = a->cols;

  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
      const size_t i0_end = MIN(i0 + TILE_SIZE, I);
      const size_t j0_end = MIN(j0 + TILE_SIZE, J);

      for (size_t i = i0; i < i0_end; i++) {
        const f32 *restrict a_row = a->matrix[i];

#pragma omp simd
        for (size_t j = j0; j < j0_end; j++) {
          out->matrix[j][i] = a_row[j];
        }
      }
    }
  }
}

// Fused backward pass: W -= lr * (Xᵀ · dZ).
// Combines the transpose, matmul, and weight update into a single tiled pass
// to avoid materializing the full gradient matrix in memory.
static inline void _fused_backward_weight_update(const Matrix *restrict X,
                                                 const Matrix *restrict dZ,
                                                 const f32 learning_rate,
                                                 Matrix *restrict weights) {
  const size_t I = X->cols;
  const size_t J = X->rows;
  const size_t K = dZ->cols;

#pragma omp parallel for collapse(2) default(none)                             \
    shared(X, dZ, weights, I, J, K, learning_rate)
  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t k0 = 0; k0 < K; k0 += TILE_SIZE) {
      const size_t i0_end = MIN(i0 + TILE_SIZE, I);
      const size_t k0_end = MIN(k0 + TILE_SIZE, K);

      for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
        const size_t j0_end = MIN(j0 + TILE_SIZE, J);

        for (size_t j = j0; j < j0_end; j++) {
          const f32 *restrict x_row = X->matrix[j];
          const f32 *restrict dz_row = dZ->matrix[j];

          for (size_t i = i0; i < i0_end; i++) {
            const f32 x_val = x_row[i];
            f32 *restrict w_row = weights->matrix[i];

#pragma omp simd
            for (size_t k = k0; k < k0_end; k++) {
              w_row[k] -= learning_rate * (x_val * dz_row[k]);
            }
          }
        }
      }
    }
  }
}

// C = A · B  (no transpose on either operand)
// Note: B is stored in transposed layout for coalesced access —
// we iterate over B's rows which correspond to the columns of the logical B.
static inline void _matrix_multiply_nn(const Matrix *restrict a,
                                       const Matrix *restrict b,
                                       Matrix *restrict out) {
  const size_t I = a->rows;
  const size_t J = a->cols;
  const size_t K = b->rows;

#pragma omp parallel for collapse(2) default(none) shared(a, b, out, I, J, K)
  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t k0 = 0; k0 < K; k0 += TILE_SIZE) {
      const size_t i0_end = MIN(i0 + TILE_SIZE, I);
      const size_t k0_end = MIN(k0 + TILE_SIZE, K);

      for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
        const size_t j0_end = MIN(j0 + TILE_SIZE, J);

        for (size_t i = i0; i < i0_end; i++) {
          f32 *restrict out_row = out->matrix[i];
          const f32 *restrict a_row = a->matrix[i];

          for (size_t k = k0; k < k0_end; k++) {
            const f32 *restrict b_row = b->matrix[k];
            f32 sum = 0;

#pragma omp simd reduction(+ : sum)
            for (size_t j = j0; j < j0_end; j++) {
              sum += a_row[j] * b_row[j];
            }

            out_row[k] += sum;
          }
        }
      }
    }
  }
}

// C = A · Bᵀ
static inline void _matrix_multiply_nt(const Matrix *restrict a,
                                       const Matrix *restrict b,
                                       Matrix *restrict out) {
  const size_t I = a->rows;
  const size_t J = a->cols;
  const size_t K = b->rows;

#pragma omp parallel for collapse(2) default(none) shared(a, b, out, I, J, K)
  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t k0 = 0; k0 < K; k0 += TILE_SIZE) {
      const size_t i0_end = MIN(i0 + TILE_SIZE, I);
      const size_t k0_end = MIN(k0 + TILE_SIZE, K);

      for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
        const size_t j0_end = MIN(j0 + TILE_SIZE, J);

        for (size_t i = i0; i < i0_end; i++) {
          f32 *restrict out_row = out->matrix[i];
          const f32 *restrict a_row = a->matrix[i];

          for (size_t k = k0; k < k0_end; k++) {
            const f32 *restrict b_col = b->matrix[k];
            f32 sum = 0;

#pragma omp simd reduction(+ : sum)
            for (size_t j = j0; j < j0_end; j++) {
              sum += a_row[j] * b_col[j];
            }

            out_row[k] += sum;
          }
        }
      }
    }
  }
}

// C = Aᵀ · B
static inline void _matrix_multiply_tn(const Matrix *restrict a,
                                       const Matrix *restrict b,
                                       Matrix *restrict out) {
  const size_t I = a->cols;
  const size_t J = a->rows;
  const size_t K = b->cols;

#pragma omp parallel for collapse(2) default(none) shared(a, b, out, I, J, K)
  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t k0 = 0; k0 < K; k0 += TILE_SIZE) {
      const size_t i0_end = MIN(i0 + TILE_SIZE, I);
      const size_t k0_end = MIN(k0 + TILE_SIZE, K);

      for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
        const size_t j0_end = MIN(j0 + TILE_SIZE, J);

        for (size_t j = j0; j < j0_end; j++) {
          const f32 *restrict a_row = a->matrix[j];
          const f32 *restrict b_row = b->matrix[j];

          for (size_t i = i0; i < i0_end; i++) {
            const f32 a_val = a_row[i];
            f32 *restrict out_row = out->matrix[i];

#pragma omp simd
            for (size_t k = k0; k < k0_end; k++) {
              out_row[k] += a_val * b_row[k];
            }
          }
        }
      }
    }
  }
}

// C = Aᵀ · Bᵀ
static inline void _matrix_multiply_tt(const Matrix *restrict a,
                                       const Matrix *restrict b,
                                       Matrix *restrict out) {
  const size_t I = a->cols;
  const size_t K = b->rows;
  const size_t J = a->rows;

#pragma omp parallel for collapse(2) default(none) shared(a, b, out, I, J, K)
  for (size_t i0 = 0; i0 < I; i0 += TILE_SIZE) {
    for (size_t k0 = 0; k0 < K; k0 += TILE_SIZE) {
      size_t i0_end = MIN(i0 + TILE_SIZE, I);
      size_t k0_end = MIN(k0 + TILE_SIZE, K);

      for (size_t j0 = 0; j0 < J; j0 += TILE_SIZE) {
        size_t j0_end = MIN(j0 + TILE_SIZE, J);

        for (size_t i = i0; i < i0_end; i++) {
          f32 *out_row = out->matrix[i];

          for (size_t k = k0; k < k0_end; k++) {
            f32 *b_col = b->matrix[k];

#pragma omp simd
            for (size_t j = j0; j < j0_end; j++) {
              out_row[k] += a->matrix[j][i] * b_col[j];
            }
          }
        }
      }
    }
  }
}

// General matrix multiply dispatcher.
// Dispatches to the appropriate tiled kernel based on transpose flags.
// Output matrix is zeroed before accumulation.
void matrix_multiply(const Matrix *restrict a, const Matrix *restrict b,
                     Matrix *restrict out, const b8 a_transpose,
                     const b8 b_transpose) {
  u32 a_rows = a_transpose ? a->cols : a->rows;
  u32 a_cols = a_transpose ? a->rows : a->cols;
  u32 b_rows = b_transpose ? b->cols : b->rows;
  u32 b_cols = b_transpose ? b->rows : b->cols;

  if (!a_transpose && !b_transpose) {
    if (a->cols != b->cols) {
      printf("Error: unable to process operation matrix_multiply - dimension "
             "mismatch\n\n");
      printf("Matrix A (%s): %u x %u, Matrix B (%s): %u x %u\n",
             a_transpose ? "transposed" : "normal", a_rows, a_cols,
             b_transpose ? "transposed" : "normal", b_rows, b_cols);
      exit(-1);
    }
  } else if (a_cols != b_rows) {
    printf("Error: unable to process operation matrix_multiply - dimension "
           "mismatch\n\n");
    printf("Matrix A (%s): %u x %u, Matrix B (%s): %u x %u\n",
           a_transpose ? "transposed" : "normal", a_rows, a_cols,
           b_transpose ? "transposed" : "normal", b_rows, b_cols);
    exit(-1);
  }

  memset(out->data, 0, out->size * sizeof(f32));

  if (!a_transpose && !b_transpose) {
    _matrix_multiply_nn(a, b, out);
  } else if (!a_transpose && b_transpose) {
    _matrix_multiply_nt(a, b, out);
  } else if (a_transpose && !b_transpose) {
    _matrix_multiply_tn(a, b, out);
  } else if (a_transpose && b_transpose) {
    _matrix_multiply_tt(a, b, out);
  }
}

// Scalar multiplication: out = a * b
void matrix_scale(const Matrix *a, const f32 b, Matrix *out) {
#pragma omp simd
  for (size_t i = 0; i < a->size; i++) {
    out->data[i] = a->data[i] * b;
  }
}

void matrix_free(Matrix *matrix) { free(matrix); }

// ============================================================================
// Layer Functions
// ============================================================================

Layer *layer_create(const u16 input_nodes, const u16 nodes,
                    const string kernel_initializer, const string activation,
                    RNG *rng) {
  size_t layer_size = sizeof(Layer);

  Layer *layer = calloc(1, layer_size);
  if (!layer) {
    printf("Error: Unable to allocate memory for layer");
    exit(-1);
  }

  layer->input_dim = input_nodes;
  layer->nodes = nodes;
  layer->kernel_initializer = kernel_initializer;
  layer->activation = activation;

  // Allocate weight, bias, and intermediate matrices
  layer->weights = matrix_create(input_nodes, nodes);
  layer->weights_trans = matrix_create(nodes, input_nodes);
  layer->bias = matrix_create(1, nodes);
  layer->Z = matrix_create(BATCH_SIZE, nodes);
  layer->A = matrix_create(BATCH_SIZE, nodes);
  layer->dB = matrix_create(1, nodes);
  layer->dX = matrix_create(BATCH_SIZE, input_nodes);
  layer->dZ = matrix_create(BATCH_SIZE, nodes);

  layer_initialize_parameters(layer, rng);

  return layer;
}

// Initialize weights using Xavier/Glorot initialization.
// Xavier uniform:  W ~ U[-limit, limit],   limit = √(6 / (fan_in + fan_out))
// Xavier normal:   W ~ N(0, std),           std   = √(2 / (fan_in + fan_out))
void layer_initialize_parameters(Layer *restrict layer, RNG *restrict rng) {
  u16 input = layer->input_dim;
  u16 output = layer->nodes;

  if (string_equality(layer->kernel_initializer, "xavier_uniform")) {
    f32 limit = sqrt(6.0f / (input + output));
#pragma omp simd
    for (size_t i = 0; i < layer->weights->size; i++) {
      layer->weights->data[i] = uniform_r(rng, -limit, limit);
    }
  } else if (string_equality(layer->kernel_initializer, "xavier_normal")) {
    f32 std_dev = sqrt(2.0f / (input + output));
#pragma omp simd
    for (size_t i = 0; i < layer->weights->size; i++) {
      layer->weights->data[i] = normal_r(rng, 0, std_dev);
    }
  }

  // Pre-transpose weights for forward pass (X · Wᵀ uses transposed layout)
  _matrix_transpose_update(layer->weights, layer->weights_trans);
}

// Forward pass: Z = X · Wᵀ + b,  A = activation(Z)
Matrix *layer_forward(Layer *layer, Matrix *X) {
  layer->X = X;
  matrix_multiply(layer->X, layer->weights_trans, layer->Z, 0, 0);
  layer_activation(layer, layer->Z, layer->bias, layer->Z, layer->A);

  return layer->A;
}

// Backward pass through a single layer.
// Computes gradients and updates weights/biases in-place using SGD.
//
//   dZ = dA ⊙ activation'(Z)          (element-wise derivative)
//   dX = dZ · W                        (gradient for previous layer)
//   W -= (lr / batch) * (Xᵀ · dZ)     (weight update, fused kernel)
//   b -= (lr / batch) * colsum(dZ)     (bias update)
Matrix *layer_backward(Layer *layer, Matrix *dA, f32 learning_rate) {
  // Compute dZ from dA using activation derivative
  if (string_equality(layer->activation, "relu")) {
// ReLU derivative: f'(z) = 1 if z > 0, else 0
#pragma omp simd
    for (size_t i = 0; i < dA->size; i++) {
      layer->dZ->data[i] = dA->data[i] * (f32)(layer->Z->data[i] > 0);
    }
  } else if (string_equality(layer->activation, "softmax")) {
    // For softmax + cross-entropy: dZ = output - y (already computed by loss
    // gradient)
  }

  const f32 scaled_learning_rate = learning_rate / layer->X->rows;

  // Compute input gradient: dX = dZ · W (for propagation to prior layer)
  matrix_multiply(layer->dZ, layer->weights, layer->dX, 0, 1);

  // Fused weight update: W -= (lr / batch) * Xᵀ · dZ
  _fused_backward_weight_update(layer->X, layer->dZ, scaled_learning_rate,
                                layer->weights);
  _matrix_transpose_update(layer->weights, layer->weights_trans);

  // Bias update: b -= (lr / batch) * colsum(dZ)
  memset(layer->dB->data, 0, layer->dB->size * sizeof(f32));
  for (size_t i = 0; i < layer->dZ->rows; i++) {
    const f32 *restrict dZ_row = layer->dZ->matrix[i];
#pragma omp simd
    for (size_t j = 0; j < layer->dZ->cols; j++) {
      layer->dB->data[j] += dZ_row[j];
    }
  }

#pragma omp simd
  for (size_t i = 0; i < layer->bias->size; i++) {
    layer->bias->data[i] -= scaled_learning_rate * layer->dB->data[i];
  }

  return layer->dX;
}

// Fused bias addition + activation function.
// Computes: add_out = X + bias (broadcast), activation_out = f(add_out).
//
// ReLU:    f(x) = max(0, x)
// Softmax: f(x_j) = exp(x_j - max(x)) / Σ_k exp(x_k - max(x))
//          (numerically stable via max subtraction)
void layer_activation(Layer *layer, Matrix *X, Matrix *bias, Matrix *add_out,
                      Matrix *activation_out) {
  if (string_equality(layer->activation, "relu")) {
    for (size_t i = 0; i < X->rows; i++) {
#pragma omp simd
      for (size_t j = 0; j < X->cols; j++) {
        const f32 val = X->matrix[i][j] + bias->data[j];
        add_out->matrix[i][j] = val;
        activation_out->matrix[i][j] = fmaxf(0, val);
      }
    }
  } else if (string_equality(layer->activation, "softmax")) {
    for (size_t i = 0; i < X->rows; i++) {
      f32 *row = X->matrix[i];
      f32 *add_row = add_out->matrix[i];
      f32 *out_row = activation_out->matrix[i];
      const size_t cols = X->cols;

      // Pass 1: bias addition + find row maximum for numerical stability
      f32 max_val = -INFINITY;
#pragma omp simd reduction(max : max_val)
      for (size_t j = 0; j < cols; j++) {
        const f32 val = row[j] + bias->data[j];
        add_row[j] = val;
        max_val = fmaxf(val, max_val);
      }

      // Pass 2: exponentiate shifted values and accumulate sum
      f32 exp_sum = 0;
#pragma omp simd reduction(+ : exp_sum)
      for (size_t j = 0; j < cols; j++) {
        out_row[j] = expf(add_row[j] - max_val);
        exp_sum += out_row[j];
      }

      // Pass 3: normalize to obtain probability distribution
      f32 inv_exp_sum = 1 / exp_sum;
#pragma omp simd
      for (size_t j = 0; j < cols; j++) {
        out_row[j] *= inv_exp_sum;
      }
    }
  } else {
    printf("Error: Unable to apply activation due to undefined activation.\n");
    exit(-1);
  }
}

void layer_free(Layer *layer) {
  matrix_free(layer->weights);
  matrix_free(layer->weights_trans);
  matrix_free(layer->bias);
  matrix_free(layer->Z);
  matrix_free(layer->A);
  matrix_free(layer->dB);
  matrix_free(layer->dX);
  matrix_free(layer->dZ);
  free(layer);
}

// ============================================================================
// Network Functions
// ============================================================================

Network *network_create(const u16 input_dim) {
  Network *network = malloc(sizeof(Network));
  if (!network) {
    printf("Error: Unable to allocate memory for neural network");
    exit(-1);
  }
  network->input_dim = input_dim;
  network->num_layers = 0;
  network->layers = malloc(sizeof(Layer *));
  if (!network->layers) {
    printf("Error: Unable to allocate memory for neural network layers");
    exit(-1);
  }

  return network;
}

// Append a layer to the network (dynamically grows the layers array)
void network_add(Network *network, Layer *layer) {
  network->num_layers++;
  network->layers =
      realloc(network->layers, sizeof(Layer *) * network->num_layers);
  network->layers[network->num_layers - 1] = layer;
}

// Sequential forward pass through all layers
Matrix *network_forward(Network *network, Matrix *X) {
  Matrix *result = X;
  for (size_t i = 0; i < network->num_layers; i++) {
    result = layer_forward(network->layers[i], result);
  }

  return result;
}

// Cross-entropy cost: L = -(1/N) Σᵢ Σⱼ Y[i][j] · log(Ŷ[i][j] + ε)
f32 network_compute_cost(Matrix *X, Matrix *Y, string cost_function) {
  if (string_equality(cost_function, "cross-entropy")) {
    f32 epsilon = 1e-12;
    f32 result = 0;
    for (size_t i = 0; i < X->rows; i++) {
      f32 prod = 0;
      for (size_t j = 0; j < X->cols; j++) {
        prod += log(X->matrix[i][j] + epsilon) * Y->matrix[i][j];
      }
      result += prod;
    }

    return -result / X->rows;
  } else {
    printf(
        "Error: Unable to compute cost due to unidentified cost function.\n");
    exit(-1);
  }
}

// Loss gradient for softmax + cross-entropy: dZ = Ŷ - Y
void network_compute_loss_gradient(Matrix *gradient, Matrix *output, Matrix *Y,
                                   string cost_function) {
  if (string_equality(cost_function, "cross-entropy")) {
    matrix_subtract(output, Y, gradient);
  }
}

// Backward pass through all layers in reverse order
void network_backward(Network *network, Matrix *dA, f32 learning_rate) {
  Matrix *gradient = dA;
  for (size_t i = network->num_layers; i > 0; i--) {
    gradient = layer_backward(network->layers[i - 1], gradient, learning_rate);
  }
}

// Mini-batch stochastic gradient descent training loop.
// Each epoch: shuffle data → iterate over batches → forward → loss → backward
void network_train(Network *network, Matrix *X, Matrix *Y, const u16 batch_size,
                   const u16 epochs, const string cost_function,
                   const f32 learning_rate, RNG *rng) {
  Matrix *x_batch = matrix_create(batch_size, X->cols);
  Matrix *y_batch = matrix_create(batch_size, Y->cols);
  u32 num_batches = (X->rows + batch_size - 1) / batch_size;

  for (size_t epoch = 0; epoch < epochs; epoch++) {
    shuffle_data(X, Y, rng);

    for (size_t batch = 0; batch < num_batches; batch++) {
      get_batches(X, Y, x_batch, y_batch, batch_size, batch);

      Matrix *output = network_forward(network, x_batch);

      f32 cost = network_compute_cost(output, y_batch, cost_function);
      (void)cost; // cost computed for monitoring; not used in gradient

      // Compute dZ for output layer: dZ = softmax_output - Y
      Layer *output_layer = network->layers[network->num_layers - 1];
      network_compute_loss_gradient(output_layer->dZ, output, y_batch,
                                    cost_function);

      network_backward(network, output_layer->dZ, learning_rate);
    }
  }
}

// Run inference on the full dataset in batches, collecting predictions
Matrix *network_predict(Network *network, Matrix *X) {
  u32 batch_size = BATCH_SIZE;
  u32 num_batches = (X->rows + batch_size - 1) / batch_size;

  Matrix *x_batch = matrix_create(batch_size, X->cols);
  Matrix *predictions =
      matrix_create(X->rows, network->layers[network->num_layers - 1]->nodes);

  for (size_t batch = 0; batch < num_batches; batch++) {
    get_batches(X, X, x_batch, x_batch, batch_size, batch);

    Matrix *output = network_forward(network, x_batch);

    u32 start = batch * batch_size;
    u32 end = MIN(start + batch_size, X->rows);
    u32 rows = end - start;

    memcpy(&predictions->data[start * predictions->cols], output->data,
           rows * predictions->cols * sizeof(f32));
  }

  matrix_free(x_batch);
  return predictions;
}

void network_free(Network *network) {
  for (size_t i = 0; i < network->num_layers; i++) {
    layer_free(network->layers[i]);
  }
  free(network);
}

// ============================================================================
// Main — MNIST Digit Classification
// ============================================================================
// Architecture: 784 → 128 (ReLU) → 256 (ReLU) → 10 (Softmax)
// Loss:         Cross-Entropy
// Optimizer:    Mini-Batch SGD (batch_size=100, lr=0.05, 20 epochs)
// ============================================================================
int main(int argc, string *argv) {
  string train_image_filename = "data/train-images-idx3-ubyte";
  string train_label_filename = "data/train-labels-idx1-ubyte";
  string test_image_filename = "data/t10k-images.idx3-ubyte";
  string test_label_filename = "data/t10k-labels.idx1-ubyte";

  Matrix *train_images;
  Matrix *train_labels;
  Matrix *test_images;
  Matrix *test_labels;

  u8 threads = 8;
  if (argc >= 2) {
    threads = atoi(argv[1]);
  }

  omp_set_num_threads(threads);

  load_data(train_image_filename, train_label_filename, &train_images,
            &train_labels, 10);
  load_data(test_image_filename, test_label_filename, &test_images,
            &test_labels, 10);

  assert(train_images->rows == 60000);
  assert(train_images->cols == 784);
  assert(train_labels->rows == 60000);
  assert(train_labels->cols == 10);
  assert(test_images->rows == 10000);
  assert(test_images->cols == 784);
  assert(test_labels->rows == 10000);
  assert(test_labels->cols == 10);

  RNG *rng = rng_create(42);

  // Build network: 784 → 128 → 256 → 10
  Network *model = network_create(784);

  Layer *hidden_layer1 = layer_create(784, 128, "xavier_uniform", "relu", rng);
  Layer *hidden_layer2 = layer_create(128, 256, "xavier_uniform", "relu", rng);
  Layer *output_layer = layer_create(256, 10, "xavier_uniform", "softmax", rng);

  network_add(model, hidden_layer1);
  network_add(model, hidden_layer2);
  network_add(model, output_layer);

  // ---- Training ----
  Timer *total_timer = timer_init();
  timer_start(total_timer);

  network_train(model, train_images, train_labels, BATCH_SIZE, EPOCHS,
                "cross-entropy", 0.05, rng);

  f32 train_time = timer_end(total_timer) / 1000000.0;
  printf("\nTraining Runtime: %.6f\n", train_time);
  printf("Training Grind Rate: %.3f samples/sec\n",
         (train_images->rows * EPOCHS) / train_time);

  // ---- Inference ----
  Matrix *train_pred = network_predict(model, train_images);

  timer_start(total_timer);
  Matrix *test_pred = network_predict(model, test_images);
  f32 test_time = timer_end(total_timer) / 1000000.0;

  compare_predictions(train_labels, train_pred);
  compare_predictions(test_labels, test_pred);

  printf("\nInference Runtime: %.6f\n", test_time);
  printf("Inference Grind Rate: %.3f samples/sec\n",
         test_images->rows / test_time);

  // Cleanup
  matrix_free(train_images);
  matrix_free(train_labels);
  matrix_free(test_images);
  matrix_free(test_labels);
  matrix_free(train_pred);
  matrix_free(test_pred);
  rng_free(rng);
  network_free(model);
}
