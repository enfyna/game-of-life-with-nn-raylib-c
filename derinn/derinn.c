#include <alloca.h>
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "derinn.h"

Neuron neuron(size_t weight_count)
{
    Neuron n = { .weight_count = weight_count };
    n.ws = calloc(weight_count, sizeof(double));
    n.is = calloc(weight_count, sizeof(double));
    return n;
}

void neuron_randomize(Neuron* n)
{
    n->bias = get_random_range(-1, 1);
    for (size_t i = 0; i < n->weight_count; i++) {
        n->ws[i] = get_random_range(-1, 1);
    }
}

void neuron_xavier(Neuron* n, size_t output_count)
{
    double x = sqrt(6.0 / (n->weight_count + output_count));
    n->bias = get_random_range(-x, x);
    for (size_t i = 0; i < n->weight_count; i++) {
        n->ws[i] = get_random_range(-x, x);
    }
}

double gaussian_noise(double mu, double sigma)
{
    const double two_pi = 2.0 * M_PI;

    // make sure u1 is greater than zero
    double u1 = get_random_range(0.01, 1);
    double u2 = get_random_range(0, 1);

    double mag = sigma * sqrt(-2.0 * log(u1));
    double z0 = mag * cos(two_pi * u2) + mu;
    // double z1 = mag * sin(two_pi * u2) + mu;

    return z0;
}

void neuron_he(Neuron* n, size_t input_count)
{
    n->bias = 0;
    for (size_t i = 0; i < n->weight_count; i++) {
        n->ws[i] = gaussian_noise(0, 2.0 / input_count);
    }
}

double neuron_forward(Neuron n)
{
    double active = n.bias;
    for (size_t w = 0; w < n.weight_count; w++) {
        active += n.ws[w] * n.is[w];
    }
    return active;
}

double neuron_forward_with_inputs(Neuron* n, size_t input_count, double* is)
{
    assert(input_count == n->weight_count);
    for (size_t i = 0; i < input_count; i++) {
        n->is[i] = is[i];
    }
    return neuron_forward(*n);
}

Layer layer_custom(size_t neuron_count, size_t input_count)
{
    Layer l = { .neuron_count = neuron_count };
    l.type = LT_CUSTOM;
    l.af = l.afd = NULL;
    l.ns = calloc(neuron_count, sizeof(Neuron));
    l.os = calloc(neuron_count, sizeof(double));
    for (size_t n = 0; n < neuron_count; n++) {
        l.ns[n] = neuron(input_count);
    }
    return l;
}

Layer layer_linear(size_t neuron_count, size_t input_count)
{
    Layer l = layer_custom(neuron_count, input_count);
    l.type = LT_LINEAR;
    l.af = linear;
    l.afd = linear_derivative;
    return l;
}

Layer layer_sigmoid(size_t neuron_count, size_t input_count)
{
    Layer l = layer_custom(neuron_count, input_count);
    l.type = LT_SIGMOID;
    l.af = sigmoid;
    l.afd = sigmoid_activation_derivative;
    for (size_t n = 0; n < l.neuron_count; n++) {
        neuron_xavier(&l.ns[n], l.neuron_count);
    }
    return l;
}

Layer layer_tanh(size_t neuron_count, size_t input_count)
{
    Layer l = layer_custom(neuron_count, input_count);
    l.type = LT_TANH;
    l.af = tanh;
    l.afd = tanh_activation_derivative;
    for (size_t n = 0; n < l.neuron_count; n++) {
        neuron_xavier(&l.ns[n], l.neuron_count);
    }
    return l;
}

Layer layer_relu(size_t neuron_count, size_t input_count)
{
    Layer l = layer_custom(neuron_count, input_count);
    l.type = LT_RELU;
    l.af = relu;
    l.afd = relu_activation_derivative;
    for (size_t n = 0; n < l.neuron_count; n++) {
        neuron_he(&l.ns[n], input_count);
    }
    return l;
}

Layer layer(enum LayerType type, size_t neuron_count, size_t input_count)
{
    switch (type) {
    case LT_CUSTOM:
        return layer_custom(neuron_count, input_count);
    case LT_LINEAR:
        return layer_linear(neuron_count, input_count);
    case LT_SIGMOID:
        return layer_sigmoid(neuron_count, input_count);
    case LT_TANH:
        return layer_tanh(neuron_count, input_count);
    case LT_RELU:
        return layer_relu(neuron_count, input_count);
    }
}

void layer_forward(Layer l, size_t input_count, double* inputs)
{
    for (size_t n = 0; n < l.neuron_count; n++) {
        double res = neuron_forward_with_inputs(&l.ns[n], input_count, inputs);
        double active = l.af(res);
        l.os[n] = active;
    }
}

NeuralNetwork nn_init(size_t input_count, size_t layer_count, LayerConfig* layers)
{
    NeuralNetwork nn = { .layer_count = layer_count };
    nn.ls = calloc(layer_count, sizeof(Layer));

    for (size_t l = 0; l < layer_count; l++) {
        enum LayerType t = layers[l].type;
        nn.ls[l] = (l == 0)
            ? layer(t, layers[l].neuron_count, input_count)
            : layer(t, layers[l].neuron_count, layers[l - 1].neuron_count);
    }

    return nn;
}

void nn_forward(NeuralNetwork n, size_t input_count, double* inputs)
{
    if (n.layer_count < 1)
        return;
    layer_forward(n.ls[0], input_count, inputs);
    for (size_t l = 1; l < n.layer_count; l++) {
        layer_forward(n.ls[l], n.ls[l - 1].neuron_count, n.ls[l - 1].os);
    }
    return;
}

double nn_cost(NeuralNetwork n, DataSet dataSet)
{
    if (n.layer_count < 1)
        return -1;

    double mse = 0;

    for (int d = 0; d < dataSet.data_count; d++) {
        Data data = dataSet.data[d];

        nn_forward(n, data.input_count, data.inputs);

        size_t output_count = nn_out_count(n);
        double* out = nn_out(n);

        size_t expected_count = data.output_count;
        double* targets = data.outputs;

        assert(output_count == expected_count);

        // for (size_t z = 0; z < output_count; z++) {
        // printf("target: %.3lf | out %.3lf\n", targets[z], out[z]);
        // }

        for (size_t e = 0; e < output_count; e++) {
            // mse += pow(out[e] - targets[e], 2);
            mse += (out[e] - targets[e]) * (out[e] - targets[e]);
        }
    }

    return mse;
}

double nn_accuracy(NeuralNetwork n, DataSet dataSet)
{
    size_t correct = 0;

    for (size_t d = 0; d < dataSet.data_count; d++) {
        Data data = dataSet.data[d];

        nn_forward(n, data.input_count, data.inputs);

        size_t output_count = nn_out_count(n);
        double* out = nn_out(n);
        double* targets = data.outputs;

        int predicted, expected;

        if (output_count == 1) {
            predicted = out[0] >= 0.5;
            expected = targets[0] >= 0.5;
        } else {
            predicted = 0;
            expected = 0;
            for (size_t i = 1; i < output_count; i++) {
                if (out[i] > out[predicted])
                    predicted = (int)i;
                if (targets[i] > targets[expected])
                    expected = (int)i;
            }
        }

        if (predicted == expected)
            correct++;
    }

    return 100.0 * (double)correct / (double)dataSet.data_count;
}

void nn_print_results(NeuralNetwork n, DataSet dataSet)
{
    if (n.layer_count < 1)
        return;

    for (int d = 0; d < dataSet.data_count; d++) {
        Data data = dataSet.data[d];

        nn_forward(n, data.input_count, data.inputs);

        size_t output_count = nn_out_count(n);
        double* out = nn_out(n);

        size_t expected_count = data.output_count;
        double* targets = data.outputs;

        assert(output_count == expected_count);

        printf("inputs: ");
        for (int i = 0; i < data.input_count; i++) {
            printf("%.1lf ", data.inputs[i]);
        }
        printf("-> target: ");
        for (size_t z = 0; z < expected_count; z++) {
            printf("%.3lf, ", targets[z]);
        }
        printf("| got: ");
        for (size_t z = 0; z < output_count; z++) {
            printf("%.3lf, ", out[z]);
        }
        printf("\n");
    }

    return;
}

void nn_op_with_rate(NeuralNetwork dst, NeuralNetwork src, double rate, enum OP op)
{
    assert(op == ADD || op == SUB);
    assert(dst.layer_count == src.layer_count);
    for (size_t l = 0; l < src.layer_count; l++) {
        Layer dst_layer = dst.ls[l];
        Layer src_layer = src.ls[l];
        assert(dst_layer.neuron_count == src_layer.neuron_count);
        for (size_t n = 0; n < dst_layer.neuron_count; n++) {
            if (op == ADD)
                dst_layer.ns[n].bias += src_layer.ns[n].bias * rate;
            else if (op == SUB)
                dst_layer.ns[n].bias -= src_layer.ns[n].bias * rate;
            Neuron dst_neuron = dst_layer.ns[n];
            Neuron src_neuron = src_layer.ns[n];
            assert(src_neuron.weight_count == src_neuron.weight_count);
            for (size_t w = 0; w < dst_layer.ns[n].weight_count; w++) {
                if (op == ADD)
                    dst_neuron.ws[w] += src_neuron.ws[w] * rate;
                else if (op == SUB)
                    dst_neuron.ws[w] -= src_neuron.ws[w] * rate;
            }
        }
    }
}
void nn_copy_weights_and_biases(NeuralNetwork dst, NeuralNetwork src)
{
    assert(dst.layer_count == src.layer_count);
    for (size_t l = 0; l < src.layer_count; l++) {
        Layer dst_layer = dst.ls[l];
        Layer src_layer = src.ls[l];
        assert(dst_layer.neuron_count == src_layer.neuron_count);
        for (size_t n = 0; n < dst_layer.neuron_count; n++) {
            dst_layer.ns[n].bias = src_layer.ns[n].bias;
            Neuron dst_neuron = dst_layer.ns[n];
            Neuron src_neuron = src_layer.ns[n];
            assert(src_neuron.weight_count == src_neuron.weight_count);
            for (size_t w = 0; w < dst_layer.ns[n].weight_count; w++) {
                dst_neuron.ws[w] = src_neuron.ws[w];
            }
        }
    }
}

NeuralNetwork nn_copy_for_backprop(NeuralNetwork n)
{
    NeuralNetwork copy = { .layer_count = n.layer_count };
    copy.ls = malloc(sizeof(Layer) * n.layer_count);
    for (size_t l = 0; l < n.layer_count; l++) {
        copy.ls[l] = (l == 0)
            ? layer(n.ls[l].type, n.ls[l].neuron_count, n.ls[l].neuron_count)
            : layer(n.ls[l].type, n.ls[l].neuron_count, n.ls[l - 1].neuron_count);
    }
    return copy;
}

void nn_backprop(NeuralNetwork nn, NeuralNetwork delta, NeuralNetwork sum, DataSet set)
{
    if (nn.layer_count < 1)
        return;

    double* errors = alloca(sizeof(double) * set.data[0].output_count);

    for (int d = 0; d < set.data_count; d++) {
        Data data = set.data[d];

        nn_forward(nn, data.input_count, data.inputs);

        size_t output_count = nn_out_count(nn);
        double* out = nn_out(nn);

        size_t expected_count = data.output_count;
        double* targets = data.outputs;

        assert(output_count == expected_count);

        for (size_t e = 0; e < output_count; e++) {
            errors[e] = out[e] - targets[e];
        }

        { // output layer delta calculation
            Layer delta_out = nn_out_layer(delta);
            Layer layer_out = nn_out_layer(nn);
            for (size_t n = 0; n < output_count; n++) {
                double signal = layer_out.afd(out[n]) * errors[n];
                delta_out.ns[n].bias = signal;
                for (size_t w = 0; w < delta_out.ns[n].weight_count; w++) {
                    delta_out.ns[n].ws[w] = layer_out.ns[n].is[w] * signal;
                }
            }
        }

        { // hidden layer delta calculation
            if (nn.layer_count > 1)
                for (int l = nn.layer_count - 2; l >= 0; l--) {
                    Layer next_delta = delta.ls[l + 1];
                    Layer prev_delta = delta.ls[l];
                    Layer next = nn.ls[l + 1];
                    Layer prev = nn.ls[l];

                    for (size_t nid = 0; nid < prev.neuron_count; nid++) {
                        double weighted_delta = 0;
                        for (size_t nxtid = 0; nxtid < next_delta.neuron_count; nxtid++) {
                            weighted_delta += next_delta.ns[nxtid].bias * next.ns[nxtid].ws[nid];
                        }
                        double signal = prev.afd(prev.os[nid]);
                        prev_delta.ns[nid].bias = signal * weighted_delta;
                        for (size_t wid = 0; wid < prev_delta.ns[nid].weight_count; wid++) {
                            prev_delta.ns[nid].ws[wid] = signal * prev.ns[nid].is[wid] * weighted_delta;
                        }
                    }
                }
        }

        nn_delta_add(sum, delta);
    }

    nn_delta_div(sum, set.data_count);

    return;
}

int nn_delta_add(NeuralNetwork n, NeuralNetwork delta)
{
    if (n.layer_count != delta.layer_count)
        return 1;

    for (int i = 0; i < n.layer_count; i++) {
        if (n.ls[i].neuron_count != delta.ls[i].neuron_count)
            return 2;

        for (int j = 0; j < n.ls[i].neuron_count; j++) {
            n.ls[i].ns[j].bias += delta.ls[i].ns[j].bias;
            for (int k = 0; k < n.ls[i].ns[j].weight_count; k++) {
                n.ls[i].ns[j].ws[k] += delta.ls[i].ns[j].ws[k];
            }
        }
    }

    return 0;
}

int nn_delta_div(NeuralNetwork n, int a)
{
    for (int i = 0; i < n.layer_count; i++) {
        for (int j = 0; j < n.ls[i].neuron_count; j++) {
            n.ls[i].ns[j].bias /= a;
            for (int k = 0; k < n.ls[i].ns[j].weight_count; k++) {
                n.ls[i].ns[j].ws[k] /= a;
            }
        }
    }
    return 0;
}

int nn_delta_reset(NeuralNetwork n)
{
    for (int i = 0; i < n.layer_count; i++) {
        for (int j = 0; j < n.ls[i].neuron_count; j++) {
            n.ls[i].ns[j].bias = 0;
            memset(n.ls[i].ns[j].ws, 0, n.ls[i].ns[j].weight_count * sizeof(*n.ls[i].ns[j].ws));
        }
    }
    return 0;
}

void nn_gradient_descent(NeuralNetwork n, NeuralNetwork delta, double rate)
{
    for (size_t l = 0; l < n.layer_count; l++) {
        Layer delta_layer = delta.ls[l];
        Layer layer = n.ls[l];
        for (size_t nid = 0; nid < layer.neuron_count; nid++) {
            Neuron neuron = layer.ns[nid];
            layer.ns[nid].bias -= rate * delta_layer.ns[nid].bias;
            for (size_t w = 0; w < neuron.weight_count; w++) {
                neuron.ws[w] -= rate * delta_layer.ns[nid].ws[w];
            }
        }
    }
}

void nn_train(NeuralNetwork net, NeuralNetwork scratch, NeuralNetwork prev_delta, NeuralNetwork delta, DataSet test, DataSet train, size_t train_batch_count, DataSet* train_batches, int epoch)
{
    double cost, acc, rate = 1;

    cost = nn_cost(net, test);
    printf("Start Cost: %.4lf\n", cost);
    acc = nn_accuracy(net, test);
    printf("Start Accuracy: %.2lf%%\n", acc);

    for (int i = 0; i < epoch; i++) {
        dataset_split_with_shuffling(train, train_batch_count, train_batches);
        rate = 1.1 - (i / (double)epoch);
        for (int j = 0; j < train_batch_count; j++) {
            nn_delta_reset(delta);
            nn_backprop(net, scratch, delta, train_batches[j]);
            nn_gradient_descent(net, delta, rate);
            if (j % (train_batch_count / 10) == 0)
                cost = nn_cost(net, test);
            printf("Cost %.4lf ", cost);
            printf("Epoch %4d ", i + 1);
            printf("Step %4d    \r", j + 1);
            fflush(stdout);
            // usleep(300);
        }
        acc = nn_accuracy(net, test);
        printf("\nAccuracy: %.2lf%%\n", acc);
    }
    printf("\n");

    cost = nn_cost(net, test);
    printf("Final Cost: %.4lf\n", cost);
    acc = nn_accuracy(net, test);
    printf("Final Accuracy: %.2lf%%\n", acc);
}

void nn_train_with_nesterov_momentum(NeuralNetwork net, NeuralNetwork scratch, NeuralNetwork prev_delta, NeuralNetwork delta, DataSet test, DataSet train, size_t train_batch_count, DataSet* train_batches, int epoch)
{
    double cost, acc, rate = 1;

    cost = nn_cost(net, test);
    printf("Start Cost: %.4lf\n", cost);
    acc = nn_accuracy(net, test);
    printf("Start Accuracy: %.2lf%%\n", acc);

    for (int i = 0; i < epoch; i++) {
        dataset_split_with_shuffling(train, train_batch_count, train_batches);
        rate = 1.1 - (i / (double)epoch);
        for (int j = 0; j < train_batch_count; j++) {
            nn_delta_reset(delta);
            nn_backprop(net, scratch, delta, train_batches[j]);
            // nesterov momentum
            if (j > 0) {
                nn_op_with_rate(delta, prev_delta, rate / 2.0, ADD);
            }
            nn_copy_weights_and_biases(prev_delta, delta);
            nn_gradient_descent(net, delta, rate);
            nn_op_with_rate(net, delta, rate / 2.0, ADD);
            if (j % (train_batch_count / 10) == 0)
                cost = nn_cost(net, test);
            printf("Cost %.4lf ", cost);
            printf("Epoch %4d ", i + 1);
            printf("Step %4d    \r", j + 1);
            fflush(stdout);
            // usleep(300);
        }
        acc = nn_accuracy(net, test);
        printf("\nAccuracy: %.2lf%%\n", acc);
    }
    printf("\n");

    cost = nn_cost(net, test);
    printf("Final Cost: %.4lf\n", cost);
    acc = nn_accuracy(net, test);
    printf("Final Accuracy: %.2lf%%\n", acc);
}

int nn_save(NeuralNetwork n, const char* file_name)
{
    FILE* f = fopen(file_name, "w");
    if (f == NULL)
        return 1;

    fprintf(f, "1 %zu\n", n.layer_count);

    for (int i = 0; i < n.layer_count; i++) {
        Layer l = n.ls[i];
        fprintf(f, "%d %zu %zu\n", l.type, l.neuron_count, l.ns[0].weight_count);
        for (int j = 0; j < l.neuron_count; j++) {
            Neuron neu = l.ns[j];

            fprintf(f, "%.9lf ", neu.bias);
            for (int k = 0; k < neu.weight_count; k++) {
                // fprintf(f, "%08d ", k);
                fprintf(f, "%.9lf ", neu.ws[k]);
            }
            fprintf(f, "\n");
        }
    }

    printf("saved net to '%s'.\n", file_name);

    fclose(f);
    return 0;
}

int nn_load(NeuralNetwork* net, const char* file_name)
{
    FILE* f = fopen(file_name, "r");
    if (f == NULL)
        return 1;

    static char buf[2026] = { 0 };
    fgets(buf, 2026, f);

    char* tok;

    tok = strtok(buf, " ");
    int version = atoi(tok);

    tok = strtok(NULL, " ");
    int layer_count = atoi(tok);

    net->layer_count = layer_count;
    net->ls = calloc(layer_count, sizeof(Layer));

    printf("loading from '%s': version %d, layer_count %d\n", file_name, version, layer_count);

    for (int i = 0; i < layer_count; i++) {
        fgets(buf, 2026, f);

        tok = strtok(buf, " ");
        int type = atoi(tok);

        tok = strtok(NULL, " ");
        int neuron_count = atoi(tok);

        tok = strtok(NULL, " ");
        int weight_count = atoi(tok);

        net->ls[i] = layer(type, neuron_count, weight_count);

        printf("layer: type %d, neuron_count %d, weight_count %d\n", type, neuron_count, weight_count);

        for (int n = 0; n < neuron_count; n++) {
            char* line = NULL;
            size_t line_len;
            int r = getline(&line, &line_len, f);
            if (r < 0)
                return 1;

            int j = -1;
            double w;
            for (char* tok = strtok(line, " "); tok != NULL; tok = strtok(NULL, " ")) {
                if (tok[0] == '\n')
                    break;
                w = atof(tok);
                if (j == -1)
                    net->ls[i].ns[n].bias = w;
                else
                    net->ls[i].ns[n].ws[j] = w;
                j++;
            }

            free(line);
        }
    }

    fclose(f);
    return 0;
}

void nn_print_name(NeuralNetwork n, char* name)
{
    printf("%s:", name);
    for (size_t i = 0; i < n.layer_count; i++) {
        printf("\n   ls[%zu]:", i);
        Layer l = n.ls[i];
        for (size_t j = 0; j < l.neuron_count; j++) {
            Neuron p = l.ns[j];
            printf("\n      ns[%zu]: %.1lf|", j, p.bias);
            for (size_t k = 0; k < p.weight_count; k++) {
                printf("%.1lf, ", p.ws[k]);
            }
        }
    }
    printf("\n");
}

void nn_free(NeuralNetwork n)
{
    for (int i = 0; i < n.layer_count; i++) {
        Layer l = n.ls[i];
        for (int j = 0; j < l.neuron_count; j++) {
            Neuron n = l.ns[j];
            free(n.is);
            free(n.ws);
        }
        free(l.ns);
        free(l.os);
    }
    free(n.ls);
}

DataSet dataset(size_t data_count, size_t input_count, size_t output_count)
{
    DataSet set = { .data_count = data_count, .data = 0 };
    set.data = calloc(set.data_count, sizeof(Data));
    for (int i = 0; i < set.data_count; i++) {
        set.data[i].input_count = input_count;
        set.data[i].inputs = calloc(input_count, sizeof(double));
        set.data[i].output_count = output_count;
        set.data[i].outputs = calloc(output_count, sizeof(double));
    }
    return set;
}

void data_shuffle(Data* array, size_t n)
{
    if (n > 1) {
        size_t i;
        for (i = 0; i < n - 1; i++) {
            size_t j = i + rand() / (RAND_MAX / (n - i) + 1);
            Data t = array[j];
            array[j] = array[i];
            array[i] = t;
        }
    }
}

int dataset_split_with_shuffling(DataSet set, size_t batch_count, DataSet* batches)
{
    size_t requested_batch_count = batch_count;
    if (set.data_count < 1 || requested_batch_count < 1) {
        return 1;
    }

    if (set.data_count < requested_batch_count) {
        return 2;
    }

    data_shuffle(set.data, set.data_count);

    int output_count = set.data[0].output_count;
    int input_count = set.data[0].input_count;

    int data_count = set.data_count / requested_batch_count;

    for (int i = 0; i < requested_batch_count; i++) {
        batches[i].data_count = data_count;
        batches[i].data = &set.data[i * data_count];
    }

    return 0;
}
