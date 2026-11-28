#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "plug.h"

plug_state_t s = { .board_nn.size = 10, .board_normal.size = 10 };

int main(void)
{
    void* handle = NULL;
    bool checking_old_version = false;

    int res = nn_load(&s.net, "./build/net.nn");
    if (res != 0) {
        printf("\n!!!\n'net.nn' not found. Train by running: make net\n");
        exit(1);
    }

    InitWindow(1500, 600, "game-of-life");
    SetTargetFPS(30);
    SetExitKey(KEY_Q);

    system("make plug 1>/dev/null");
    handle = dlopen("./build/plug.so", RTLD_LAZY);
    if (handle == NULL)
        exit(1);

    plug_init_t init = dlsym(handle, "init");
    plug_loop_t loop = dlsym(handle, "loop");
    if (init == NULL || loop == NULL)
        exit(2);

    init(&s);

    while (!WindowShouldClose()) {
        if (IsKeyPressed(KEY_R)) {
            dlclose(handle);
            if (!checking_old_version)
                FileCopy("./build/plug.so", "./build/plug-old.so");
            else
                checking_old_version = false;
            system("make plug 1>/dev/null");
            handle = dlopen("./build/plug.so", RTLD_LAZY);
            if (handle == NULL)
                exit(1);
            loop = dlsym(handle, "loop");
            if (loop == NULL)
                exit(2);
        }

        if (IsKeyPressed(KEY_O) && FileExists("./build/plug-old.so")) {
            checking_old_version = true;
            dlclose(handle);
            handle = dlopen("./build/plug-old.so", RTLD_LAZY);
            if (handle == NULL)
                exit(1);
            loop = dlsym(handle, "loop");
            if (loop == NULL)
                exit(2);
        }

        loop(&s);
    }

    CloseWindow();
    dlclose(handle);

    return 0;
}
