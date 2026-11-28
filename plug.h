#include "derinn.h"
#include "raylib.h"

#include "board.h"

typedef struct {
    NeuralNetwork net;
    board_t board_normal, board_nn;
    void* reserved[2026];
} plug_state_t;

typedef int (*plug_init_t)(plug_state_t*);
typedef int (*plug_loop_t)(plug_state_t*);
