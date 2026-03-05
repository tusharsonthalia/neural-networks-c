#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <stdlib.h>
#include <stdio.h>
#include "types.h"
#include "rng.h"
#include "timer.h"

typedef struct Matrix_ {
    f32** matrix;
    f32* data;
    u32 rows;
    u32 cols;
    u64 size;
} Matrix;

typedef struct Layer_  {
    u16 input_dim;
    u16 nodes;
    string kernel_initializer;
    string activation;
    Matrix* weights;
    Matrix *weights_trans;
    Matrix* bias;
    Matrix* X;
    Matrix* Z;
    Matrix* A;
    Matrix* dB;
    Matrix* dX;
    Matrix* dZ;
} Layer;

typedef struct Network_ {
    Layer** layers;
    u8 num_layers;
    u16 input_dim;
} Network;

// helper functions
u32 read_be_u32(FILE *fp);
void load_data(const string image_filename, const string label_filename, Matrix **X, Matrix **Y, const int n);
void compare_predictions(const Matrix* y, const Matrix* y_pred);
void shuffle_data(Matrix *a, Matrix *b, RNG* rng);
void get_batches(const Matrix *X, const Matrix *Y, Matrix *x_batch, Matrix *y_batch, const u16 batch_size, const u16 batch_num);

// Matrix operation functions
Matrix* matrix_create(const u32 rows, const u32 cols);
size_t matrix_compute_size(const u32 rows, const u32 cols);
void matrix_copy(const Matrix *a, Matrix *out);
void matrix_add(const Matrix *a, const Matrix *b, Matrix *out);
void matrix_subtract(const Matrix *a, const Matrix *b, Matrix *out);
void matrix_multiply(const Matrix *restrict a, const Matrix *restrict b, Matrix *restrict out, const b8 a_transpose, const b8 b_transpose);
void matrix_scale(const Matrix *a, const f32 b, Matrix *out);
void matrix_free(Matrix *matrix);

// Layer operation functions
Layer* layer_create(const u16 input_nodes, const u16 nodes, const string kernel_initializer, const string activation, RNG *rng);
void layer_initialize_parameters(Layer *restrict layer, RNG *restrict rng);
Matrix* layer_forward(Layer *layer, Matrix *X);
Matrix* layer_backward(Layer *layer, Matrix *dA, f32 learning_rate);
void layer_activation(Layer *layer, Matrix *X, Matrix *bias, Matrix *add_out, Matrix *activation_out);
void layer_free(Layer *layer);

// Neural Network operation functions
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