#include <assert.h>
#include <stddef.h>
#include <stdlib.h>

#include "activation_funcs.h"
#include "matrix.h"

typedef struct {
    double bias;
    size_t weight_count;
    double* is; // inputs
    double* ws; // weights
} Neuron;

Neuron neuron(size_t weight_count);
void neuron_randomize(Neuron*);
void neuron_xavier(Neuron*, size_t output_count);
double neuron_forward(Neuron);
double neuron_forward_with_inputs(Neuron*, size_t input_count, double* inputs);

enum LayerType {
    LT_CUSTOM,
    LT_LINEAR,
    LT_SIGMOID,
    LT_TANH,
    LT_RELU,
};

typedef struct {
    enum LayerType type;
    double (*af)(double); // activation function
    double (*afd)(double); // activation function derivative
    size_t neuron_count;
    Neuron* ns;
    double* os; // outputs
} Layer;

Layer layer(enum LayerType type, size_t neuron_count, size_t input_count);
Layer layer_custom(size_t neuron_count, size_t input_count);
Layer layer_sigmoid(size_t neuron_count, size_t input_count);
Layer layer_tanh(size_t neuron_count, size_t input_count);
Layer layer_relu(size_t neuron_count, size_t input_count);
void layer_forward(Layer l, size_t input_count, double* inputs);

typedef struct {
    size_t layer_count;
    Layer* ls;
} NeuralNetwork;

typedef struct {
    enum LayerType type;
    size_t neuron_count;
} LayerConfig;

typedef struct {
    size_t input_count;
    double* inputs;
    size_t output_count;
    double* outputs;
} Data;

typedef struct {
    size_t data_count;
    Data* data;
} DataSet;

DataSet dataset(size_t data_count, size_t input_count, size_t output_count);
int dataset_split_with_shuffling(DataSet, size_t batch_count, DataSet* batches);

#define nn_out(nn) (nn).ls[(nn).layer_count - 1].os
#define nn_out_count(nn) (nn).ls[(nn).layer_count - 1].neuron_count
#define nn_out_layer(nn) (nn).ls[(nn).layer_count - 1]

NeuralNetwork nn_init(size_t input_count, size_t layer_count, LayerConfig* layers);
double nn_cost(NeuralNetwork, DataSet);
double nn_accuracy(NeuralNetwork, DataSet);
void nn_print_results(NeuralNetwork, DataSet);
void nn_forward(NeuralNetwork, size_t input_count, double* inputs);
void nn_backprop(NeuralNetwork, NeuralNetwork scratch, NeuralNetwork delta, DataSet);
int nn_delta_add(NeuralNetwork, NeuralNetwork delta);
int nn_delta_div(NeuralNetwork, int);
int nn_delta_reset(NeuralNetwork);
void nn_gradient_descent(NeuralNetwork, NeuralNetwork delta, double rate);
void nn_train(NeuralNetwork net, NeuralNetwork scratch, NeuralNetwork scratch2, NeuralNetwork delta, DataSet test, DataSet train, size_t train_batch_count, DataSet* train_batches, int epoch);
void nn_train_with_nesterov_momentum(NeuralNetwork net, NeuralNetwork scratch, NeuralNetwork scratch2, NeuralNetwork delta, DataSet test, DataSet train, size_t train_batch_count, DataSet* train_batches, int epoch);
void nn_copy_weights_and_biases(NeuralNetwork dst, NeuralNetwork src);
NeuralNetwork nn_copy_for_backprop(NeuralNetwork);
void nn_free(NeuralNetwork);
int nn_save(NeuralNetwork, const char* file_name);
int nn_load(NeuralNetwork*, const char* file_name);

enum OP {
    ADD,
    SUB,
};
void nn_op_with_rate(NeuralNetwork dst, NeuralNetwork src, double rate, enum OP op);

#define nn_print(n) nn_print_name(n, #n)
void nn_print_name(NeuralNetwork, char* name);
