#include <stdcountof.h>
#include <stdio.h>
#include <stdlib.h>

#include "board.h"

int main(int argc, char* argv[])
{
    printf("Generating training data...\n");

    FILE* file_train_random = fopen("./build/data.random.training", "w");
    if (file_train_random == NULL)
        exit(1);

    FILE* file_test_random = fopen("./build/data.random.test", "w");
    if (file_test_random == NULL)
        exit(1);

    FILE* file_train_bitmap = fopen("./build/data.bitmap.training", "w");
    if (file_train_bitmap == NULL)
        exit(1);

    FILE* file_test_bitmap = fopen("./build/data.bitmap.test", "w");
    if (file_test_bitmap == NULL)
        exit(1);

    const int count_test = 64;
    const int count_train = 512;

    const int input_count = 9;
    const int output_count = 1;

    FILE* fs[] = { file_train_bitmap, file_test_bitmap, file_train_random, file_test_random };
    int counts[] = { count_train, count_test, count_train, count_test };
    bool type[] = { false, false, true, true };

    board_t board = board_get(3);

    for (int f = 0; f < countof(fs); f++) {
        FILE* file = fs[f];
        int count = counts[f];
        bool is_random = type[f];

        fprintf(file, "1 %d %d %d\n", input_count, output_count, count);

        for (int i = 0; i < count; i++) {
            if (is_random)
                board_randomize(&board);
            else
                for (int j = 0; j < 9; j++) {
                    unsigned int mask = 1 << j;
                    unsigned int bit = (i & mask) >> j;
                    board.board[j] = bit;
                }
            int flip = board_calculate_flip(&board, 4);
            for (int d = 0; d < board.size * board.size; d++) {
                fprintf(file, "%d", (int)board.board[d]);
            }
            fprintf(file, "%d", flip);
            board_next(&board);
            fprintf(file, "\n");
        }

        fclose(file);
    }

    printf("Generated datas.\n");
}
