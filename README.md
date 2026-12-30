# PyTorch Practice

Small hands-on exercises for learning PyTorch.

[Student edition](student-edition/) · [Lecture notes (PDF)](student-edition/PyTorch-Student-Edition.pdf) · [Full course (ZIP)](student-edition/PyTorch-Student-Edition.zip) · [Colab notebook](student-edition/Start-Here.ipynb)

- [01. Tensors](01_tensors.py) — Read tensor shapes and select rows and columns.
- [02. Batch Logits](02_batch_logits.py) — Compute class scores with matrix multiplication and broadcasting, then predict with `argmax`.
- [03. Tensor Shapes](03_tensor_shapes.py) — Reshape and transpose tensors to split and reassemble attention heads.
- [04. Data Loading](04_data_loading.py) — Build a custom `Dataset` and group samples into batches with `DataLoader`.
- [05. Transforms](05_transforms.py) — Scale grayscale pixels, add a channel dimension, and transform labels.
- [06. Build Model](06_build_model.py) — Build a small image classifier with `nn.Module`, linear layers, and ReLU.
- [07. Autograd](07_autograd.py) — Compute gradients with `backward()` and apply one gradient descent update by hand.
- [08. Training Loop](08_training_loop.py) — Train a classifier with mini-batches and SGD, then measure test accuracy.
- [09. Save and Load](09_save_load.py) — Verify restored predictions, then run the [separate training and inference example](09_save_load/).
- [10. Fashion-MNIST Capstone](10_fashion_mnist/) — Train and evaluate a clothing classifier, then save and reload it for prediction.
