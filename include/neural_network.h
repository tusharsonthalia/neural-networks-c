#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <stdlib.h>
#include <stdio.h>
#include "types.h"
#include "rng.h"
#include "timer.h"

// ============================================================================
// Matrix — row-major contiguous storage with aligned allocation
// ============================================================================
// Layout in memory (single allocation):
//   [ Matrix struct | padding | f32 data[rows*cols] | f32* row_ptrs[rows] ]
//
// `data`   → flat contiguous buffer for SIMD / cache-line-friendly access
// `matrix` → array of row pointers for convenient 2D indexing (matrix[i][j])
// ============================================================================
typedef struct Matrix_ {
    f32** matrix;       // row pointers (matrix[i] = &data[i * cols])
    f32* data;          // contiguous row-major data
    u32 rows;
    u32 cols;
    u64 size;           // rows * cols (element count)
} Matrix;

// ============================================================================
// Layer — single fully-connected layer
// ============================================================================
// Forward:   Z = X · Wᵀ + b,   A = activation(Z)
// Backward:  dZ = dA ⊙ activation'(Z)
//            dX = dZ · W        (gradient to prior layer)
//            W -= lr · (Xᵀ · dZ) / batch_size
//            b -= lr · colsum(dZ) / batch_size
// ============================================================================
typedef struct Layer_  {
    u16 input_dim;              // number of input features
    u16 nodes;                  // number of neurons in this layer
    string kernel_initializer;  // "xavier_uniform" or "xavier_normal"
    string activation;          // "relu" or "softmax"
    Matrix* weights;            // (input_dim × nodes) weight matrix
    Matrix *weights_trans;      // (nodes × input_dim) pre-transposed weights
    Matrix* bias;               // (1 × nodes) bias vector (broadcast over batch)
    Matrix* X;                  // cached input for backward pass
    Matrix* Z;                  // pre-activation: Z = X · Wᵀ + b
    Matrix* A;                  // post-activation: A = activation(Z)
    Matrix* dB;                 // bias gradient accumulator
    Matrix* dX;                 // input gradient (passed to prior layer)
    Matrix* dZ;                 // pre-activation gradient
} Layer;

// ============================================================================
// Network — sequential stack of fully-connected layers
// ============================================================================
typedef struct Network_ {
    Layer** layers;
    u8 num_layers;
    u16 input_dim;
} Network;

// --- Helper Functions -------------------------------------------------------
u32 read_be_u32(FILE *fp);
void load_data(const string image_filename, const string label_filename, Matrix **X, Matrix **Y, const int n);
void compare_predictions(const Matrix* y, const Matrix* y_pred);
void shuffle_data(Matrix *a, Matrix *b, RNG* rng);
void get_batches(const Matrix *X, const Matrix *Y, Matrix *x_batch, Matrix *y_batch, const u16 batch_size, const u16 batch_num);

// --- Matrix Operations ------------------------------------------------------
Matrix* matrix_create(const u32 rows, const u32 cols);
size_t matrix_compute_size(const u32 rows, const u32 cols);
void matrix_copy(const Matrix *a, Matrix *out);
void matrix_add(const Matrix *a, const Matrix *b, Matrix *out);
void matrix_subtract(const Matrix *a, const Matrix *b, Matrix *out);
void matrix_multiply(const Matrix *restrict a, const Matrix *restrict b, Matrix *restrict out, const b8 a_transpose, const b8 b_transpose);
void matrix_scale(const Matrix *a, const f32 b, Matrix *out);
void matrix_free(Matrix *matrix);

// --- Layer Operations -------------------------------------------------------
Layer* layer_create(const u16 input_nodes, const u16 nodes, const string kernel_initializer, const string activation, RNG *rng);
void layer_initialize_parameters(Layer *restrict layer, RNG *restrict rng);
Matrix* layer_forward(Layer *layer, Matrix *X);
Matrix* layer_backward(Layer *layer, Matrix *dA, f32 learning_rate);
void layer_activation(Layer *layer, Matrix *X, Matrix *bias, Matrix *add_out, Matrix *activation_out);
void layer_free(Layer *layer);

// --- Network Operations -----------------------------------------------------
Network* network_create(const u16 input_dim);
void network_add(Network *network, Layer *layer);
Matrix* network_forward(Network *network, Matrix *X);
f32 network_compute_cost(Matrix *X, Matrix *Y, string cost_function);
void network_compute_loss_gradient(Matrix *gradient, Matrix *output, Matrix *Y, string cost_function);
void network_backward(Network *network, Matrix *dA, f32 learning_rate);
void network_train(Network *network, Matrix *X, Matrix *Y, const u16 batch_size, const u16 epochs, const string cost_function, const f32 learning_rate, RNG *rng);
Matrix* network_predict(Network *network, Matrix *X);
void network_free(Network *network);

#endif
