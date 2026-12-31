# Fashion-MNIST Capstone

Train a ten-class image classifier, save its weights, and load them in a separate prediction script.

Run these commands from the repository root using a Python environment with PyTorch installed.

```bash
python 10_fashion_mnist/prepare_data.py
python 10_fashion_mnist/train.py
python 10_fashion_mnist/predict.py --index 0
```

The dataset and generated checkpoints stay local.

## Dataset credit

The images and labels come from Zalando Research’s [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), created by [Han Xiao, Kashif Rasul and Roland Vollgraf (2017)](https://arxiv.org/abs/1708.07747). The download script uses the archive checksums published with the dataset. See the [MIT license and copyright notice](../lecture-notes/practice/FASHION-MNIST-LICENSE.txt) from Zalando SE.
