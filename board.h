#include "raylib.h"

#define BOARD_MAX_SIZE (400)

typedef struct {
    int size;
    bool board[BOARD_MAX_SIZE];
    bool flips[BOARD_MAX_SIZE];
} board_t;

board_t board_get(int size);

void board_randomize(board_t*);
void board_copy(board_t* dst, board_t src);
int board_calculate_flip(board_t*, int pos);
int board_calculate_flips(board_t*);
void board_next(board_t*);

int check_neighbors(board_t*, int pos);
double* get_neighbors_for_nn(board_t*, int pos);
