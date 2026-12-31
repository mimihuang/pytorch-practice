# PyTorch Practice

Small hands-on exercises for learning PyTorch.

[Lecture Notes](lecture-notes/) · [PDF](lecture-notes/PyTorch-Basic-lecturenote.pdf) · [Full course (ZIP)](lecture-notes/PyTorch-Basic-lecturenote.zip) · [Colab notebook](lecture-notes/Start-Here.ipynb)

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

## Acknowledgments

I started these exercises to prepare for [Stanford CS336](https://cs336.stanford.edu/). Thank you to the authors of PyTorch’s [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) for guiding my first steps.

- **Dataset** — [Han Xiao, Kashif Rasul and Roland Vollgraf (2017)](https://arxiv.org/abs/1708.07747) created [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) at Zalando Research. The capstone and lecture notes use its images and labels. [MIT license, © 2017 Zalando SE](lecture-notes/practice/FASHION-MNIST-LICENSE.txt).
- **Code and figures** — Thank you to the contributors behind [Python](https://docs.python.org/3/), [PyTorch](https://pytorch.org/), [TorchVision](https://github.com/pytorch/vision), [NumPy](https://numpy.org/) and [Matplotlib](https://matplotlib.org/).
- **Study tools** — The examples run in [VS Code](https://code.visualstudio.com/docs/python/python-tutorial) or [Google Colab](https://colab.research.google.com/) with [Jupyter](https://jupyter.org/) and [IPython](https://ipython.org/). The PDF was typeset with [LaTeX](https://www.latex-project.org/).

See [Appendix D](lecture-notes/Lecture-Notes.md#appendix-d--credits-and-references) for the full references, including [Attention Is All You Need](https://arxiv.org/abs/1706.03762) for the attention-head exercise.

Thank you, ChatGPT, for working through the PyTorch exercises with me and helping me write these lecture notes.

If I’ve missed anyone or overlooked a source, please let me know so I can give proper credit.
