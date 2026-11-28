default: build/main build/plug.so build/train build/generate

DERINN=-I./derinn/ -L./derinn/ -l:derinn.so -lm
RAYLIB=-I./raylib-6.0_linux_amd64/include/ -L./raylib-6.0_linux_amd64/lib/ -lraylib

build:
	mkdir build

derinn/derinn.a: ./derinn/derinn.c ./derinn/matrix.c ./derinn/activation_funcs.c Makefile
	cc -c -o derinn/derinn.o  derinn/derinn.c 
	cc -c -o derinn/matrix.o  derinn/matrix.c 
	cc -c -o derinn/activation_funcs.o derinn/activation_funcs.c
	ar rcv $@ derinn/derinn.o derinn/matrix.o derinn/activation_funcs.o 

derinn/derinn.so: ./derinn/derinn.c ./derinn/matrix.c ./derinn/activation_funcs.c Makefile
	cc ./derinn/derinn.c ./derinn/matrix.c ./derinn/activation_funcs.c -fPIC -shared -o $@ 

build/main: main.c derinn/derinn.so board.c board.h Makefile | build
	cc board.c main.c -o $@ $(RAYLIB) $(DERINN)

build/train: train.c derinn/derinn.so Makefile | build
	cc train.c -o $@ $(DERINN)

build/generate: generate.c board.c board.h derinn/derinn.so Makefile | build
	cc generate.c board.c -o $@ $(RAYLIB)

plug: build/plug.so
build/plug.so: plug.c board.c board.h derinn/derinn.so Makefile | build
	cc board.c plug.c -fPIC -shared -o $@ $(RAYLIB) $(DERINN) $(BOARD)

.PHONY: run clean plug net data
run: build/main build/plug.so
	LD_LIBRARY_PATH=./raylib-6.0_linux_amd64/lib/:./derinn ./build/main

net: build/train
	LD_LIBRARY_PATH=./derinn ./build/train

data: build/generate
	LD_LIBRARY_PATH=./raylib-6.0_linux_amd64/lib/ ./build/generate

clean: 
	rm -fr ./build 
	rm -f ./derinn/*.o ./derinn/*.a ./derinn/*.so
