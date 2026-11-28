#include <assert.h>
#include <stdbool.h>
#include <string.h>

#include "board.h"

board_t board_get(int size)
{
    assert(size <= 20 && size > 0);
    return (board_t) { .size = size };
}

void board_next(board_t* board)
{
    for (int i = 0; i < board->size * board->size; i++) {
        if (board->flips[i] >= 0.5)
            board->board[i] = !board->board[i];
    }
    memset(board->flips, 0, sizeof(bool) * board->size * board->size);
}

int board_calculate_flip(board_t* board, int pos)
{
    int tile = board->board[pos];
    int neighbor_count = check_neighbors(board, pos);
    if (tile) {
        board->flips[pos] = neighbor_count < 2 || neighbor_count > 3;
    } else {
        board->flips[pos] = neighbor_count == 3;
    }
    return board->flips[pos];
}

int board_calculate_flips(board_t* board)
{
    int total_flips = 0;
    for (int pos = 0; pos < board->size * board->size; pos++) {
        int tile = board->board[pos];
        int neighbor_count = check_neighbors(board, pos);
        if (tile) {
            board->flips[pos] = neighbor_count < 2 || neighbor_count > 3;
        } else {
            board->flips[pos] = neighbor_count == 3;
        }
        if (board->flips[pos])
            total_flips += 1;
    }
    return total_flips;
}

double* get_neighbors_for_nn(board_t* board, int pos)
{
    static double buf[10] = { 0 };
    int i = 0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int n = pos + x + (board->size * y);
            if (n < 0 || n >= board->size * board->size)
                buf[i++] = 0;
            else
                buf[i++] = board->board[n];
        }
    }
    return buf;
}

int check_neighbors(board_t* board, int pos)
{
    int amount = 0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0)
                continue;
            int n = pos + x + (board->size * y);
            if (n < 0 || n >= board->size * board->size)
                continue;
            if (board->board[n]) {
                amount += 1;
            }
        }
    }
    return amount;
}

void board_randomize(board_t* board)
{
    for (int i = 0; i < board->size * board->size; i++) {
        board->board[i] = GetRandomValue(0, 10) > 5;
    }
    memset(board->flips, 0, sizeof(bool) * board->size * board->size);
}

void board_copy(board_t* dst, board_t src)
{
    assert(dst->size == src.size);
    for (int i = 0; i < src.size * src.size; i++) {
        dst->board[i] = src.board[i];
    }
    memset(dst->flips, 0, sizeof(bool) * src.size * src.size);
}
