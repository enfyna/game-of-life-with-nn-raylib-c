#ifndef MATRIX_HEADER
#define MATRIX_HEADER

double get_random_range(double min, double max);

#define MatrixPrint(matrix) matrix_print_name(matrix, #matrix)
#define MatrixAt(matrix, row, col) \
    (matrix).values[(col) + ((matrix).columns * (row))]

typedef struct {
    int columns, rows, count, capacity;
    double* values;
} Mat;

Mat matrix(int rows, int columns, int capacity, double* values);
Mat matrix_alloc(int rows, int columns);
Mat matrix_alloc_random(int rows, int columns);
Mat matrix_alloc_copy(Mat matrix);
Mat matrix_alloc_identity(int size);
void matrix_add(Mat dst, Mat left, Mat right);
void matrix_sub(Mat dst, Mat left, Mat right);
void matrix_transpose(Mat dst, Mat matrix);
void matrix_mul_scalar(Mat matrix, double scalar);
void matrix_mul(Mat dst, Mat left, Mat right);
void matrix_copy(Mat dst, Mat matrix);
Mat matrix_mul_alloc(Mat left, Mat right);
Mat matrix_add_alloc(Mat left, Mat right);
Mat matrix_sub_alloc(Mat left, Mat right);
Mat matrix_transpose_alloc(Mat matrix);

#endif // MATRIX_HEADER

#ifdef MATRIX_IMPLEMENTATION
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double get_random_range(double min, double max)
{
    double r = rand() / (double)RAND_MAX;
    return (r * (max - min)) + min;
}

void matrix_print_name(Mat matrix, char* name)
{
    printf("%s[%dx%d]", name, matrix.rows, matrix.columns);
    if (matrix.rows > 1)
        printf("\n");
    for (int m = 0; m < matrix.rows; m++) {
        printf("[");
        for (int n = 0; n < matrix.columns; n++) {
            printf("%.3lf", MatrixAt(matrix, m, n));
            if (n < matrix.columns - 1)
                printf(", ");
        }
        printf("]\n");
    }
}

Mat matrix(int rows, int columns, int capacity, double* values)
{
    int count = rows * columns;
    return (Matrix) {
        .columns = columns,
        .rows = rows,
        .count = count,
        .capacity = capacity,
        .values = values,
    };
}

Mat matrix_alloc(int rows, int columns)
{
    int cap = rows * columns;
    return matrix(rows, columns, cap, malloc(sizeof(double) * cap));
}

Mat matrix_alloc_copy(Mat matrix)
{
    Mat res = matrix_alloc(matrix.rows, matrix.columns);
    matrix_copy(res, matrix);
    return res;
}

void matrix_copy(Mat dst, Mat matrix)
{
    assert(dst.rows == matrix.rows && dst.columns == matrix.columns);
    memcpy(dst.values, matrix.values, sizeof(double) * matrix.count);
}

void matrix_add(Mat dst, Mat left, Mat right)
{
    assert(left.rows == right.rows && left.columns == right.columns);
    for (int m = 0; m < left.rows; m++) {
        for (int n = 0; n < left.columns; n++) {
            MatrixAt(dst, m, n) = MatrixAt(left, m, n) + MatrixAt(right, m, n);
        }
    }
}

Mat matrix_add_alloc(Mat left, Mat right)
{
    assert(left.rows == right.rows && left.columns == right.columns);
    Mat dst = matrix_alloc(left.rows, right.columns);
    matrix_add(dst, left, right);
    return dst;
}

void matrix_sub(Mat dst, Mat left, Mat right)
{
    assert(left.rows == right.rows && left.columns == right.columns);
    assert(dst.rows == right.rows && left.columns == dst.columns);
    for (int m = 0; m < left.rows; m++) {
        for (int n = 0; n < left.columns; n++) {
            MatrixAt(dst, m, n) = MatrixAt(left, m, n) - MatrixAt(right, m, n);
        }
    }
}

Mat matrix_sub_alloc(Mat left, Mat right)
{
    assert(left.rows == right.rows && left.columns == right.columns);
    Mat dst = matrix_alloc(left.rows, right.columns);
    matrix_sub(dst, left, right);
    return dst;
}

void matrix_mul_scalar(Mat matrix, double scalar)
{
    for (int m = 0; m < matrix.rows; m++) {
        for (int n = 0; n < matrix.columns; n++) {
            MatrixAt(matrix, m, n) = MatrixAt(matrix, m, n) * scalar;
        }
    }
}

void matrix_transpose(Mat dst, Mat matrix)
{
    assert(dst.rows == matrix.columns && dst.columns == matrix.rows);
    for (int m = 0; m < matrix.rows; m++) {
        for (int n = 0; n < matrix.columns; n++) {
            MatrixAt(dst, n, m) = MatrixAt(matrix, m, n);
        }
    }
}

Mat matrix_transpose_alloc(Mat matrix)
{
    Mat dst = matrix_alloc(matrix.columns, matrix.rows);
    matrix_transpose(dst, matrix);
    return dst;
}

void matrix_mul(Mat dst, Mat left, Mat right)
{
    assert(left.columns == right.rows);
    assert(dst.rows == left.rows && dst.columns == right.columns);
    int r = left.columns;
    for (int m = 0; m < dst.rows; m++) {
        for (int n = 0; n < dst.columns; n++) {
            MatrixAt(dst, m, n) = 0;
            for (int i = 0; i < r; i++) {
                MatrixAt(dst, m, n) += MatrixAt(left, m, i) * MatrixAt(right, i, n);
            }
        }
    }
}

Mat matrix_mul_alloc(Mat left, Mat right)
{
    assert(left.columns == right.rows);
    Mat dst = matrix_alloc(left.rows, right.columns);
    matrix_mul(dst, left, right);
    return dst;
}

Mat matrix_alloc_identity(int size)
{
    if (size < 0)
        size = 0;
    Mat matrix = matrix_alloc(size, size);
    for (int m = 0; m < matrix.rows; m++) {
        for (int n = 0; n < matrix.columns; n++) {
            MatrixAt(matrix, m, n) = (m == n) ? 1 : 0;
        }
    }
    return matrix;
}

Mat matrix_alloc_random(int rows, int columns)
{
    Mat matrix = matrix_alloc(rows, columns);
    for (int m = 0; m < matrix.rows; m++) {
        for (int n = 0; n < matrix.columns; n++) {
            MatrixAt(matrix, m, n) = get_random_range(-1, 1);
        }
    }
    return matrix;
}

#endif // MATRIX_IMPLEMENTATION
