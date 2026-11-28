#include <float.h>
#include <math.h>

#include "activation_funcs.h"

double linear(double x)
{
    return x;
}

double linear_derivative(double z)
{
    return 1;
}

double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_activation_derivative(double a)
{
    return a * (1.0 - a);
}

double sigmoid_derivative(double z)
{
    double a = sigmoid(z);
    return a * (1.0 - a);
}

double relu(double x)
{
    return x > 0 ? x : 0.01 * x;
}

double relu_activation_derivative(double a)
{
    return a > 0 ? 1.0 : 0.01;
}

double relu_derivative(double z)
{
    return z > 0 ? 1.0 : 0.01;
}

double tanh_activation_derivative(double a)
{
    return 1.0 - (a * a);
}

double tanh_derivative(double z)
{
    double a = tanh(z);
    return 1.0 - (a * a);
}

void softmax(double* input, double* output, size_t count)
{
    double max_val = -DBL_MAX;
    for (size_t i = 0; i < count; i++) {
        if (input[i] > max_val)
            max_val = input[i];
    }

    double sum = 0.0;
    for (size_t i = 0; i < count; i++) {
        // Subtracting max_val prevents 'exp' from exploding (Numerical Stability)
        output[i] = exp(input[i] - max_val);
        sum += output[i];
    }

    for (size_t i = 0; i < count; i++) {
        output[i] /= sum;
    }
}
