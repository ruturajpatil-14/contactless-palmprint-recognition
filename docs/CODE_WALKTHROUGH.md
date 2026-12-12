# Code walkthrough

Start with the two diagrams in [Architecture](ARCHITECTURE.md). The walkthrough will follow the executable modules as they are validated.

## src/config.py

`select_device(requested)` uses Torch's hardware checks and returns a `torch.device`. Auto mode tries CUDA, then Apple MPS, then CPU. `check_device(device)` uses a batch of two 16×16 RGB tensors, computes a convolution loss, backpropagates and performs one SGD update. This verifies execution before the dataset is involved. A backward pass calculates the gradient of the loss with respect to each trainable parameter.
