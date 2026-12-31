# PyTorch Practice

Small hands-on exercises for learning PyTorch.

[Lecture Notes](lecture-notes/) · [PDF](lecture-notes/PyTorch-Basic-lecturenote.pdf) · [Full course (ZIP)](lecture-notes/PyTorch-Basic-lecturenote.zip) · [Colab notebook](lecture-notes/Start-Here.ipynb) · **[Play The Last Train](https://mimihuang.github.io/pytorch-practice/)**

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

## The Last Train

Houtong, Taiwan, 1934. You’re Miso, a station cat with Grandpa’s birthday present tucked under one paw. The ticket office door has locked behind you. Can you solve ten PyTorch puzzles, piece together the door code from your ticket stubs and catch the last train to Ruifang?

**Play online**  [English](https://mimihuang.github.io/pytorch-practice/?lang=en) · [繁體中文](https://mimihuang.github.io/pytorch-practice/?lang=zh-Hant) · [日本語](https://mimihuang.github.io/pytorch-practice/?lang=ja)

[Download for offline play (ZIP)](the-last-train/The-Last-Train-Houtong.zip?raw=true) · [How to play](the-last-train/) · [Bonus coding exercise](the-last-train/training_mission.py)

Play for free in your browser. Use the globe menu to switch languages without losing your progress. You don’t need an account or a Python installation. Each game draws ten puzzles, one from each chapter of the [lecture notes](lecture-notes/PyTorch-Basic-lecturenote.pdf). When you reach Ruifang, check your results and choose **Play again** for a fresh set.

[![Miso’s first puzzle in The Last Train, with four clues on a railway print and a PyTorch tensor slicing challenge](the-last-train/preview.png)](https://mimihuang.github.io/pytorch-practice/)

### Artwork and photograph

The two Japanese woodblock prints show the railway at Takanawa in Tokyo. [The Metropolitan Museum of Art](https://www.metmuseum.org/hubs/open-access) makes both public-domain images available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

- **Ticket office** — Tsukioka Yoshitoshi, [*Illustration of Steam Locomotive Tracks at Takanawa*, from *Famous Places in Tokyo*](https://www.metmuseum.org/art/collection/search/73551), 1872.
- **Grandpa’s gift** — Utagawa Kuniteru, [*Illustration of a Steam Locomotive Running on the Takanawa Railroad in Tokyo*](https://www.metmuseum.org/art/collection/search/55340), ca. 1873.
- **Miso’s portrait** — [*Orange and white cat at Houtong Cat Village February 2026*](https://commons.wikimedia.org/wiki/File:Orange_and_white_cat_at_Houtong_Cat_Village_February_2026.jpg), photograph © [4300streetcar](https://commons.wikimedia.org/wiki/User:4300streetcar) via Wikimedia Commons, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The game and screenshot use a circular crop of the photograph.

[Full image credits and railway history](the-last-train/Art-and-Sources.md) · [Font licenses](the-last-train/Font-Licenses.txt)

If I’ve missed anyone or overlooked a source, please let me know so I can give proper credit.
