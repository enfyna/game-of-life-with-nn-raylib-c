#include <stdcountof.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BOARD_SIZE 100
#include "derinn.h"

#define FILE(var, name, mode, code)                                                     \
    do {                                                                                \
        FILE* var = fopen(name, mode);                                                  \
        if (var == NULL) {                                                              \
            printf("\n!!!\nNo training data found! Create data by using: make data\n"); \
            exit(1);                                                                    \
        }                                                                               \
        code;                                                                           \
        fclose(var);                                                                    \
    } while (0)

DataSet load_training_data(const char* file_name)
{
    DataSet res = { 0 };

    FILE(f, file_name, "r", {
        printf("Loading data from: %s\n", file_name);

        static char buf[2026] = { 0 };
        fgets(buf, 2026, f);

        char* tok;

        tok = strtok(buf, " ");
        int version = atoi(tok);

        tok = strtok(NULL, " ");
        int input_count = atoi(tok);

        tok = strtok(NULL, " ");
        int output_count = atoi(tok);

        tok = strtok(NULL, " ");
        int data_count = atoi(tok);

        printf("^- Found %d entries with %d inputs and %d outputs.\n", data_count, input_count, output_count);

        res = dataset(data_count, input_count, output_count);

        for (int d = 0; d < data_count; d++) {
            fgets(buf, 2026, f);
            // printf("%d: %s", frame_idx, buf);
            // printf("\ti   : ");
            for (int i = 0; i < input_count; i++) {
                res.data[d].inputs[i] = buf[i] - '0';
                // printf("%.0f ", res.data[data_idx].inputs[i]);
            }
            // printf("\n\to   : ");
            for (int i = input_count; i < input_count + output_count; i++) {
                res.data[d].outputs[i - input_count] = buf[i] - '0';
                // printf("%.0f ", res.data[data_idx].outputs[i]);
            }
            // printf("\n");
        }
    });

    return res;
}

int main(void)
{
    DataSet test = load_training_data("./build/data.bitmap.test");

    DataSet train = load_training_data("./build/data.bitmap.training");
    size_t train_batch_count = 32;
    DataSet* train_batches = calloc(train_batch_count, sizeof(DataSet));

    LayerConfig config[] = {
        { .type = LT_SIGMOID, .neuron_count = 9 },
        { .type = LT_TANH, .neuron_count = 27 },
        { .type = LT_TANH, .neuron_count = 27 },
        { .type = LT_SIGMOID, .neuron_count = 1 },
    };
    NeuralNetwork net = nn_init(9, countof(config), config);

    NeuralNetwork scratch = nn_copy_for_backprop(net);
    NeuralNetwork scratch2 = nn_copy_for_backprop(net);
    NeuralNetwork delta = nn_copy_for_backprop(net);

    const int epoch = 100;
    // nn_train(net, scratch, scratch2, delta, test, train, train_batch_count, train_batches, epoch);
    nn_train_with_nesterov_momentum(net, scratch, scratch2, delta, test, train, train_batch_count, train_batches, epoch);

    // nn_print_results(net, test);

    nn_save(net, "./build/net.nn");

    return 0;
}
