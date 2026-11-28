#include <assert.h>

#include "plug.h"
#include "raylib.h"

void board_draw(Vector2 board_pos, board_t board)
{
    const int tile_size = 50;
    for (int y = 0; y < board.size; y++) {
        for (int x = 0; x < board.size; x++) {
            int pos = x + y * board.size;
            bool tile = board.board[pos];
            Rectangle r = (Rectangle) { .x = board_pos.x + x * tile_size, .y = board_pos.y + y * tile_size, .width = tile_size, .height = tile_size };
            DrawRectangleRec(r, tile ? WHITE : BLACK);
        }
    }
}
int init(plug_state_t* s)
{
    board_randomize(&s->board_normal);
    board_copy(&s->board_nn, s->board_normal);
    return 0;
}

void calculate_flips_with_nn(NeuralNetwork net, board_t* board)
{
    const int board_size = board->size * board->size;
    for (int pos = 0; pos < board_size; pos++) {
        double* ns = get_neighbors_for_nn(board, pos);
        nn_forward(net, 9, ns);
        board->flips[pos] = nn_out(net)[0] > 0.5;
    }
}

int loop(plug_state_t* s)
{
    if (IsKeyPressed(KEY_W)) {
        board_randomize(&s->board_normal);
        board_copy(&s->board_nn, s->board_normal);
    }

    BeginDrawing();
    ClearBackground(DARKGRAY);

    const Vector2 pos_board_normal = { 0 };
    board_draw(pos_board_normal, s->board_normal);

    const Vector2 pos_board_nn = { .x = 500 };
    board_draw(pos_board_nn, s->board_nn);

    const Vector2 pos_board_diff = { .x = 1000 };
    const int tile_size = 50;
    for (int y = 0; y < s->board_nn.size; y++) {
        for (int x = 0; x < s->board_nn.size; x++) {
            int pos = x + y * s->board_nn.size;
            bool tile_nn = s->board_nn.board[pos];
            bool tile_normal = s->board_normal.board[pos];
            Rectangle r = (Rectangle) { .x = pos_board_diff.x + x * tile_size, .y = pos_board_diff.y + y * tile_size, .width = tile_size, .height = tile_size };
            DrawRectangleRec(r, tile_nn && tile_normal ? GREEN : tile_normal ? WHITE
                    : tile_nn                                                ? RED
                                                                             : BLACK);
        }
    }

    const char* title_normal = "game-of-life";
    const char* title_nn = "net";
    const char* title_diff = "diff view";
    const char* text1_diff = "green/red: net | white: game-of-life";
    const char* text_keys = "W: Refresh board | N: Next step";

    int text_len;

    text_len = MeasureText(title_normal, 25);
    DrawText(title_normal, (500 - text_len) / 2, 500 + 75 / 2.0, 25, WHITE);

    text_len = MeasureText(title_nn, 25);
    DrawText(title_nn, 500 + (500 - text_len) / 2, 500 + 75 / 2.0, 25, GREEN);

    text_len = MeasureText(title_diff, 25);
    DrawText(title_diff, 1000 + (500 - text_len) / 2, 500 + 75 / 2.0, 25, RED);

    text_len = MeasureText(text1_diff, 25);
    DrawText(text1_diff, 1000 + (500 - text_len) / 2, 25 + 500 + 75 / 2.0, 25, WHITE);

    text_len = MeasureText(text_keys, 25);
    DrawText(text_keys, (500 - text_len) / 2, 25 + 500 + 75 / 2.0, 25, GREEN);

    DrawLineEx((Vector2) { 500, 0 }, (Vector2) { 500, 500 }, 10, BLUE);
    DrawLineEx((Vector2) { 1000, 0 }, (Vector2) { 1000, 500 }, 10, BLUE);

    if (IsKeyPressed(KEY_N)) {
        board_calculate_flips(&s->board_normal);
        board_next(&s->board_normal);

        calculate_flips_with_nn(s->net, &s->board_nn);
        board_next(&s->board_nn);
    }

    EndDrawing();
    return 0;
}
