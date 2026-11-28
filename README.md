<p align=center>
  <img width="1500" height="600" alt="image" src="https://github.com/user-attachments/assets/9c8920ff-7d07-4bd2-bfd0-8b89cb15112c" />
</p>
<h1 align="center">
  game-of-life-with-nn-raylib-c
</h1>
<br><br>
<p align="center">
  play game of life with my neural network library.
</p>
<br>

# run

    make data
    make train
    make run

# configure trained network

you can edit how the network is trained by editing `train.c`. 
- Edit which training data is going to be used [random|bitmap].
- Edit the network layer configuration by editing the `LayerConfig config[]` variable.
- Edit batch count by editing the `size_t train_batch_count` variable.
- Edit how long the network will be trained by editing the `const int epoch` variable.
- Pick between `nn_train()` or `nn_train_with_nesterov_momentum()` to see the effects of momentum on training.
