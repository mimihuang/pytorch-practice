# PyTorch from Tensors to Inference

A first course for Python programmers

## Contents

- [Before you begin](#before-you-begin)
- [01 Tensors and Indexing](#01-tensors-and-indexing)
- [02 Scores for a Batch](#02-scores-for-a-batch)
- [03 Changing Tensor Shapes](#03-changing-tensor-shapes)
- [04 Datasets and DataLoaders](#04-datasets-and-dataloaders)
- [05 Preparing Images and Labels](#05-preparing-images-and-labels)
- [06 Building a Model](#06-building-a-model)
- [07 Gradients and One Training Step](#07-gradients-and-one-training-step)
- [08 Training and Evaluating a Classifier](#08-training-and-evaluating-a-classifier)
- [09 Saving and Loading Models](#09-saving-and-loading-models)
- [10 A Fashion-MNIST Classifier](#10-a-fashion-mnist-classifier)
- [Appendix A | From features to attention heads](#appendix-a--from-features-to-attention-heads)
- [Appendix B | Inside the image files](#appendix-b--inside-the-image-files)
- [Appendix C | Worked answers](#appendix-c--worked-answers)
- [Appendix D | Credits and references](#appendix-d--credits-and-references)

## Before you begin

How can a program tell a boot from a sandal? We will start with six numbers in a Python list. By Chapter 10 you will have trained a classifier that takes 784 pixels and assigns a score to each of ten kinds of clothing.

PyTorch is a Python library for computing with arrays called **tensors**. It can track how a result depends on earlier calculations. That lets us adjust a model when its predictions are wrong. You should be able to read a loop, a function and a simple Python class. Chapter 7 uses basic differentiation and works through the chain rule with numbers.

### Get the course files

If you received **the full package**, keep `PyTorch-Basic-lecturenote.zip` and extract a copy. Open the `PyTorch-Basic-lecturenote` folder. It includes these notes, the practice programs, Fashion-MNIST data and a reference training run. You can work without a GitHub account.

If you received **only this PDF**, use a desktop PDF reader's Attachments panel to save `practice.zip`. Extract it. The smaller archive includes the same programs and notebook. Chapter 10 downloads the images on first use. If your viewer hides attachments, try a desktop reader or ask for the full course ZIP.

In either archive, `Lecture-Notes.md` sits next to the `practice` and `figures` folders. Open it to copy code with its indentation intact. Keep the figures beside the Markdown file.

### Choose where to run Python

The local instructions use standard 64-bit CPython 3.12 or 3.13. The table describes the prebuilt packages on PyPI for [PyTorch 2.12.1](https://pypi.org/project/torch/2.12.1/#files), [TorchVision 0.27.1](https://pypi.org/project/torchvision/0.27.1/#files) and [Matplotlib 3.11.2](https://pypi.org/project/matplotlib/3.11.2/#files). A CPU is sufficient.

| System | Local setup on page iii |
|---|---|
| macOS | Apple silicon with macOS 14 or later and native ARM64 Python |
| Windows | 64-bit x86 Python on an Intel or AMD computer (x64) |
| Linux | x86-64 or ARM64 Linux with glibc 2.28 or newer |

**Use Google Colab on page iv** if you have an Intel Mac, macOS 13 or earlier, native Windows on ARM, or a computer where you cannot install packages. You can also choose Colab if pip reports that it cannot find a matching distribution.

### Local setup

Install [Python](https://www.python.org/downloads/) and open the extracted `practice` folder in VS Code. Choose **Terminal** and then **New Terminal**. Check that `requirements.txt` is in this folder. Use just the block for your shell. If you have Python 3.12, replace `3.13` with `3.12` in the commands.

**macOS or Linux** (bash or zsh). On an Apple silicon Mac, run the first line alone and check for `arm64`. If you see `x86_64`, your Python is running as an Intel program. Select a native ARM64 Python before creating the environment, or use Colab on page iv.

```bash
python3.13 -c "import platform; print(platform.machine())"
python3.13 -m venv .venv
source .venv/bin/activate
```

**Windows** (Command Prompt)

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
```

**Windows** (PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

A virtual environment keeps a project's interpreter and installed packages together. In a fresh terminal, repeat just the activation line. In VS Code, use **Python: Select Interpreter** and choose the interpreter inside `.venv`. See [Virtual environments](https://docs.python.org/3/library/venv.html).

### Install and test the packages

After activation, run these commands from `practice`. The first one needs internet access. The second checks the installed packages for incompatible requirements.

```bash
python -m pip install -r requirements.txt
python -m pip check
python 01_tensors.py
```

The script should print `Shape: torch.Size([2, 3])` followed by a row and a column. If PowerShell blocks activation, try Command Prompt or call the interpreter directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_tensors.py
```

On macOS and Linux the corresponding executable is `.venv/bin/python`. If an import fails, check which Python is running and which packages it sees.

```bash
python -c "import sys; print(sys.executable)"
python -c "import torch, torchvision, matplotlib; print(torch.__version__)"
```

You can now go to Chapter 1. The last section on page iv explains the code listings.

### Google Colab in a browser

Colab runs Python on a remote computer. Keep the original course ZIP and the notebook you extracted from it. You will need an internet connection and a Google account. You can use the standard CPU runtime for every chapter.

**1. Open the notebook.** Visit [Google Colab](https://colab.research.google.com/). Choose **File**, then **Upload notebook** and open `Start-Here.ipynb` from the folder containing `Lecture-Notes.md`. Save a copy of the notebook in your Drive if you want to keep your edits.

**2. Load your course files.** Run the first code cell with Shift+Enter. When prompted, select one original ZIP, either `PyTorch-Basic-lecturenote.zip` or `practice.zip`. The cell extracts it into a temporary folder and switches to `practice`. It prints the package versions. Use Colab's preinstalled packages. Their versions can differ from the local setup.

**3. Check the first script.** Run the next cell. Look for `Shape: torch.Size([2, 3])`. The notebook runs the same scripts as the terminal instructions in the book. In a new Colab code cell, prefix a terminal command with an exclamation mark.

```bash
!python 01_tensors.py
```

For a Python expression, use a regular cell without an exclamation mark.

```python
import torch
x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(x[:, 1])
```

The result is a column of two numbers, 2 and 5, returned as a one-dimensional tensor. The next chapter explains the indexing. Each command that starts with `!python` runs a separate program, so its variables stay inside that program.

**4. Keep your work.** The notebook shows saved plots under their cells. Download any files you want to keep before the runtime ends. Saving a notebook preserves your cells but the runtime can discard files such as `best.pt`. After a reset, upload the archive again. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

### Read a chapter at the keyboard

Chapters 1 through 8 build one script per chapter. Optional experiments use separate files. Chapters 9 and 10 show excerpts from several scripts. Run the complete files in `practice`.

Green listings contain Python and blue listings contain commands. Printed results have an **Output** label. Predict a value or shape before running each block. Click a teal exercise number in the PDF to see its answer in Appendix C. Click the answer number to return.

Each chapter opens with a link to the relevant [PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) and the name of the file or folder to open.

## 01 Tensors and Indexing

A tensor is an array whose entries have a common data type. A single number, a line of numbers and a table can all be tensors. In this chapter you will build a two-dimensional tensor and select values by row and column.

**Official tutorial** [Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) · **File** `01_tensors.py`

### Make a tensor from a Python list

```python
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("Shape:", x.shape)
```

`import torch` makes PyTorch available to the script. The list has two rows with three values each, so the tensor's shape is `[2, 3]`. A shape gives the size of each **axis**, or dimension. Axis 0 counts rows and axis 1 counts columns.

### Select a row or a column

```python
first_row = x[0, :]
second_column = x[:, 1]

print(first_row)       # tensor([1, 2, 3])
print(second_column)   # tensor([2, 5])
```

Indices start at zero, and a colon selects every position along an axis. `x[0, :]` reads all of row 0. `x[:, 1]` reads column 1 from every row and returns 2 and 5. An integer index removes its axis, so the results have shapes `[3]` and `[2]`, respectively.

### Keep an axis with a slice

```python
one_column = x[:, 1:2]
print(one_column)             # tensor([[2], [5]])
print(one_column.shape)       # torch.Size([2, 1])
print(x.dtype, x.device)      # torch.int64 cpu
```

The slice `1:2` selects column 1 and keeps the column axis, giving a shape of `[2, 1]`. `dtype` describes how the values are stored. Here PyTorch chooses 64-bit integers from the Python input. `device` tells you where the tensor lives, here the CPU.

**Exercises**

> 1.1 Predict the shapes of `x[1]` and `x[1:2]`. Which one could you pass to a function that expects a two-dimensional table?

> 1.2 Take the last two columns of both rows in a single slice. What shape and values should you see?

## 02 Scores for a Batch

A classifier assigns a score to each possible category, or **class**, and predicts the class with the highest score. Here you will calculate four scores for each of two examples. The two examples form a **batch**, a group that the same operation processes together.

**Official tutorial** [Tensors: Operations on Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html#operations-on-tensors) · **File** `02_batch_logits.py`

### Multiply the feature table by the weight table

```python
import torch

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
weights = torch.tensor([
    [ 1., 0., 2., 0.],
    [ 0., 1., 0., 0.],
    [-1., 0., 0., 1.],
])
raw_scores = x @ weights
```

Each row of `x` holds three **features**, the numeric inputs for one example. Each column of `weights` holds the three values used to calculate one class score. A weight controls how much the corresponding feature contributes. The trailing dot in `1.` makes it a floating-point value. Python's `@` operator performs matrix multiplication, pairing every row in `x` with every column in `weights`.

To check the first score, pair the first example `[1, 2, 3]` with the weight column `[1, 0, -1]`. Multiply the pairs, then add. In shape terms, `[2, 3] @ [3, 4]` gives `[2, 4]`. The three features are summed over, leaving two examples and four classes.

$$
1(1) + 2(0) + 3(-1) = -2.
$$

### Add one bias per class

```python
bias = torch.tensor([0.5, -1.0, 0.0, 0.25])
logits = raw_scores + bias
print(logits)
```

A **bias** is a constant added to a score. The first bias is 0.5, so the score you just calculated becomes -1.5. PyTorch matches the four entries of `bias` to the last axis of `raw_scores` and applies the same addition to each row. This is **broadcasting**. It lets you write one vector of offsets for the entire batch.

**Output**

```text
tensor([[-1.5000,  1.0000,  2.0000,  3.2500],
        [-1.5000,  4.0000,  8.0000,  6.2500]])
```

These numbers are **logits**, the raw scores a model produces for classification. Chapter 8 feeds them directly to the loss function, which measures how well the scores match the true class.

### Find the winning column

Look at the same scores with the indices written above them. Keep one row fixed and compare its four entries.

| Example | Class 0 | Class 1 | Class 2 | Class 3 |
|---|---|---|---|---|
| Row 0 | -1.50 | 1.00 | 2.00 | **3.25** |
| Row 1 | -1.50 | 4.00 | **8.00** | 6.25 |



```python
predictions = torch.argmax(logits, dim=1)
print(predictions)                              # tensor([3, 2])

assert logits.shape == (2, 4)
torch.testing.assert_close(logits[0, 0], torch.tensor(-1.5))
assert predictions.tolist() == [3, 2]
```

Read `dim=1` as “search along the class axis.” In row 0, the largest score is 3.25 at column 3. In row 1, the largest score is 8 at column 2. `argmax` returns the *positions* of those values, so the predictions are `[3, 2]`. These two positions fit in a tensor of shape `[2]`.

The assertions check three different things. The shape catches a missing or swapped dimension. The first score gives you a result you can check by hand. The last assertion verifies the predicted classes.

### A score and its position

For the first image classifier you will build, the output column determines the class name. Sometimes you also want to know the winning score. Ask for both in one operation.

```python
scores, positions = logits.max(dim=1)
print(scores.tolist())
print(positions.tolist())
```

**Output**

```text
[3.25, 8.0]
[3, 2]
```

The same position can win by a little or a lot. Subtract the runner-up from the winner in row 0 and you get 1.25. In row 1 the gap is 1.75. Neither score is a probability. Chapter 8 turns a whole row into probabilities and uses the true class to calculate a loss.

**Exercises**

> 2.1 Find the winning row in each column with `dim=0`. Write down the entire result, including what happens to the tie in column 0.

> 2.2 Remove the decimal points from `x` and leave `weights` unchanged. Predict which line will fail, print both dtypes, and repair the calculation without editing the six integers.

## 03 Changing Tensor Shapes

Reshaping a tensor and swapping two of its axes can produce the same shape while placing the numbers in different positions. You will compare the two operations on six values, then flatten two small images while keeping their batch axis. Appendix A applies the same ideas to attention heads.

**Official tutorial** [Tensor attributes](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html#attributes-of-a-tensor) · [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html) · **File** `03_tensor_shapes.py`

### Compare two ways to get a three-by-two table

```python
import torch

small = torch.arange(6).reshape(2, 3)
reshaped = small.reshape(3, 2)
transposed = small.transpose(0, 1)

print(reshaped)     # [[0, 1], [2, 3], [4, 5]]
print(transposed)   # [[0, 3], [1, 4], [2, 5]]
```

`torch.arange(6)` creates the integers 0 through 5. The first `reshape` puts them in two rows of three. The next `reshape(3, 2)` keeps the logical element order and groups it into rows of two. Its first row is `[0, 1]`.

`transpose(0, 1)` exchanges the row and column axes. The first column of `small` becomes the first row of `transposed`, which is `[0, 3]`. Both results have shape `[3, 2]`. Checking a specific value or row tells you whether you chose the operation you intended.

![The shaded values form the original first column. Transpose makes them a row.](figures/layout.png)

### Flatten an image without mixing two examples

```python
images = torch.arange(12).reshape(2, 1, 2, 3)
flat = images.flatten(start_dim=1)
print(flat)
```

**Output**

```text
tensor([[ 0,  1,  2,  3,  4,  5],
        [ 6,  7,  8,  9, 10, 11]])
```

Image batches in this book use `[B, C, H, W]`. The letters stand for batch size, channels, height and width. Here we have two single-channel images of height 2 and width 3. The first image contains values 0 through 5. The second contains 6 through 11.

### Trace one pixel through the operation

Think of reading the first picture one row at a time. The second row starts after the first three numbers. Its middle pixel sits at position 4 in the flattened row, counting from zero.

```python
print(images[0, 0, 1, 1].item())
print(flat[0, 4].item())
restored = flat.reshape(images.shape)
assert torch.equal(restored, images)
```

The two print statements both give 4. A check like this is useful when two operations produce the same shape. One carefully chosen coordinate can distinguish the two arrangements. The final assertion checks every coordinate after the reverse reshape.

### Let PyTorch infer one length

```python
rows = images.reshape(images.size(0), -1)
assert torch.equal(rows, flat)
```

The first argument keeps the number of examples. A single `-1` asks PyTorch to infer the remaining length from the total number of elements. If you had 24 values and three images, this line would give a table with three rows and eight columns.

For a different operation, suppose you need to swap the height and width of every picture. Exchanging the last two axes preserves the batch and channel positions.

```python
swapped = images.transpose(2, 3)
assert swapped.shape == (2, 1, 3, 2)
assert swapped[1, 0, 2, 0] == images[1, 0, 0, 2]
```

Changing the shape alone would rearrange the entries differently. Always check a coordinate away from the top left corner, which often stays fixed even when the axes are wrong.

**Exercises**

> 3.1 Compare `small.reshape(3, 2)[1, 0]` with `small.transpose(0, 1)[1, 0]`. Trace each value back to its location in the original table.

> 3.2 Try `images.reshape(2, 5)`. Explain the error, then flatten each image while preserving the batch axis. How would you write that operation if the batch size were unknown?

## 04 Datasets and DataLoaders

A `Dataset` answers two questions. How many examples are available, and what is example number $i$? A `DataLoader` takes those individual examples and groups them into batches. You will build both using five examples whose values you can inspect by hand.

**Official tutorial** [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · **File** `04_data_loading.py`

### Define what one example looks like

```python
import torch
from torch.utils.data import DataLoader, Dataset

class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]
```

`FeatureDataset` stores two tensors. Row $i$ in `features` and entry $i$ in `labels` belong to the same example. A **label** is the correct class ID. Python calls `__len__` for `len(dataset)` and `__getitem__` for `dataset[index]`. Returning a pair keeps the input and its label together.

### Put examples into batches

```python
features = torch.arange(1, 16, dtype=torch.float32).reshape(5, 3)
labels = torch.tensor([3, 2, 0, 1, 3], dtype=torch.long)
dataset = FeatureDataset(features, labels)

sample, label = dataset[1]   # tensor([4., 5., 6.]), tensor(2)
loader = DataLoader(dataset, batch_size=2, shuffle=False)
```

There are five examples and three features per example. `torch.arange(1, 16)` generates the numbers 1 through 15, and the reshape divides them into five rows. The second example is `[4., 5., 6.]` with label 2.

`batch_size=2` asks for two examples per full batch. `shuffle=False` lets you check the results in their order in the dataset. Inside the loop, the loader stacks input rows into one tensor and labels into another.

### Look at the last batch

```python
feature_batches, label_batches = [], []
for batch_x, batch_y in loader:
    print(batch_x.shape, batch_y.tolist())
    feature_batches.append(batch_x)
    label_batches.append(batch_y)

assert torch.equal(torch.cat(feature_batches), features)
assert torch.equal(torch.cat(label_batches), labels)
```

| Batch | `batch_x.shape` | `batch_y.tolist()` |
|---|---|---|
| 1 | `[2, 3]` | `[3, 2]` |
| 2 | `[2, 3]` | `[0, 1]` |
| 3 | `[1, 3]` | `[3]` |

By default the loader keeps the one remaining example as its final batch. You can choose to drop incomplete batches with `drop_last=True`. `torch.cat` joins the batches along axis 0 by default. The two assertions check that this reproduces the original data and labels in order. Chapter 8 will use the actual size of each batch, including the smaller final one, to compute the mean loss.

### Check a batch against the dataset

```python
first_x, first_y = next(iter(loader))
row, target = dataset[0]
assert torch.equal(first_x[0], row)
assert first_y[0].item() == target.item()
```

An iterator remembers a position in a sequence. `iter(loader)` starts a new pass and `next` takes its first batch. The comparisons work here because we kept the original order. If you turn on shuffling, one row and its label still travel together, but the first row of the batch may come from another index.

**Exercises**

> 4.1 Set `batch_size=3` with the original five examples. Predict both input shapes and the second batch's labels.

> 4.2 Set `drop_last=True` with the original batch size of 2. Which example is missing? Explain why the two checks in Section 4.3 fail. Would the checks in Section 4.4 still pass if run separately?

## 05 Preparing Images and Labels

Image files often store each pixel as an integer from 0 to 255. The model in the next chapter takes floating-point inputs, and it expects each image to include a channel axis. Here you will write two functions, one for an image and one for its label, then tell the dataset when to apply them.

**Official tutorial** [Transforms](https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html) · **File** `05_transforms.py`

### Inspect the raw pixels

```python
import torch
from torch.utils.data import DataLoader, Dataset

pixels = torch.tensor(
    [[0, 64, 255], [128, 32, 192]], dtype=torch.uint8
)
print(pixels.shape)     # torch.Size([2, 3])
```

Each integer is a brightness measurement. Zero is black, 255 is white, and the values between them represent shades of gray. `torch.uint8` is an unsigned eight-bit integer type that can store all 256 possible values. This tiny image has two rows and three columns, so its shape is `[2, 3]`.

### Make one transform for each kind of data

```python
def prepare_image(image):
    scaled = image.to(torch.float32) / 255.0
    return scaled.unsqueeze(0)

def prepare_label(label):
    return torch.tensor(label, dtype=torch.long)

sample = prepare_image(pixels)
assert sample.shape == (1, 2, 3)
assert sample.dtype == torch.float32
```

`prepare_image` converts the pixels to `float32` and divides by 255. A black pixel becomes 0.0, a white pixel becomes 1.0, and 128 becomes approximately 0.502. The scaling puts the pixel values on a consistent range for the model.

`unsqueeze(0)` inserts a length-one axis at the front. The shape changes from `[H, W]` to `[C, H, W]`, where `C` is the number of channels. A grayscale image has one channel. An RGB image has three.

`prepare_label` returns a scalar, a tensor with one value and zero dimensions. It uses `torch.long`, PyTorch's 64-bit integer type. The classification loss in Chapter 8 uses that integer as the index of the correct class.

### Apply the transforms when the dataset is indexed

```python
class GrayImageDataset(Dataset):
    def __init__(self, images, labels, transform=None, target_transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label
```

The constructor stores the functions themselves. In `__getitem__`, the dataset reads the raw image and label and invokes each function if it was supplied. This keeps the conversion in one place, so callers receive the same representation whether they request one image or load a batch.

```python
images = torch.tensor([
    [[0, 64, 255], [128, 32, 192]],
    [[255, 0, 64], [0, 128, 32]],
    [[32, 128, 0], [255, 192, 64]],
], dtype=torch.uint8)

dataset = GrayImageDataset(
    images, [2, 1, 0],
    transform=prepare_image, target_transform=prepare_label,
)
batch_x, batch_y = next(iter(DataLoader(dataset, batch_size=2)))
print(batch_x.shape, batch_y)   # torch.Size([2, 1, 2, 3]), tensor([2, 1])
```

Passing `transform=prepare_image` gives the dataset a function to call later. `iter(...)` starts a pass through the loader, and `next(...)` retrieves the first batch. Its images have shape `[2, 1, 2, 3]`, in the order batch, channel, height, width. Its labels are `[2, 1]`, one class ID per image.

**Exercises**

> 5.1 Which raw pixel does `sample[0, 1, 0]` select? Find its value after scaling, and describe the job of the first index.

> 5.2 Remove `unsqueeze(0)` in `prepare_image`. Predict which check fails first. If you temporarily skip that check, what shape will the first batch have?

## 06 Building a Model

A model is a function that maps an input to a prediction. A neural network builds this function by applying layers in sequence. You will use `nn.Module` to write a small network that reads two grayscale images and assigns three class scores to each image.

**Official tutorial** [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) · **File** `06_build_model.py`

### Create the layers, then define the calculation

```python
import torch
from torch import nn

class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(6, 4)
        self.activation = nn.ReLU()
        self.output = nn.Linear(4, 3)

    def forward(self, images):
        x = self.flatten(images)
        x = self.hidden(x)
        x = self.activation(x)
        return self.output(x)
```

`nn.Module` is the base class for PyTorch models and layers. `super().__init__()` initializes that base class. Assigning modules to attributes such as `self.hidden` lets PyTorch find their parameters later when you train or save the model. A **parameter** is a value, such as a weight or bias, that training can adjust.

`forward` describes the path from inputs to scores. `Flatten` makes each image a six-value vector and keeps the batch axis. `Linear(6, 4)` produces four intermediate values per image by applying weights and biases. `ReLU` replaces negative intermediate values with zero. This nonlinear step lets a stack of layers represent functions beyond a single linear map with a bias. The last linear layer maps those four values to three class scores.

![One image passes through the network. Each line between two columns of circles represents a weight. Biases are omitted.](figures/layers.png)

### Follow the shape of a batch

```python
torch.manual_seed(336)
images = torch.tensor([
    [[[0, 64, 255], [128, 32, 192]]],
    [[[255, 0, 64], [0, 128, 32]]],
], dtype=torch.float32) / 255.0

model = ImageClassifier()
logits = model(images)
print(images.shape, logits.shape)
assert logits.shape == (2, 3)
```

Use `model(images)` to run the forward calculation. Each input image has shape `[1, 2, 3]` and the two images together have shape `[2, 1, 2, 3]`. The first axis stays at 2 as the images pass through the network.

| Stage | Shape | Meaning |
|---|---|---|
| Input | `[2, 1, 2, 3]` | Two grayscale images |
| Flatten | `[2, 6]` | Six pixels per image |
| First linear layer | `[2, 4]` | Four intermediate values per image |
| ReLU | `[2, 4]` | The same shape after clipping negatives |
| Output layer | `[2, 3]` | Three class scores per image |

`torch.manual_seed(336)` sets the random seed before the model is created. This helps you reproduce the initial weights when you run the example again in the same setting.

### Check the result with matrix multiplication

```python
parameter_count = sum(p.numel() for p in model.parameters())
assert parameter_count == 43

with torch.no_grad():
    flat = images.reshape(2, 6)
    hidden = flat @ model.hidden.weight.T + model.hidden.bias
    activated = hidden.clamp_min(0)
    expected = activated @ model.output.weight.T + model.output.bias

torch.testing.assert_close(logits, expected)
```

There are $6(4)+4=28$ values in the first layer and $4(3)+3=15$ in the second. `numel()` counts the entries in a tensor. Summing over the parameters gives 43.

PyTorch stores the weight of `nn.Linear` in `[out_features, in_features]` order. Use `.T` to transpose the weight when writing the equivalent multiplication from Chapter 2. `clamp_min(0)` reproduces ReLU for this check. `assert_close` compares the network output with the result from these explicit operations, allowing for floating-point rounding. Chapter 7 explains why `no_grad()` is appropriate for a calculation that only checks the answer.

**Exercises**

> 6.1 Change the number of output classes from three to five. Predict the output shape and the new parameter count. Update the checks before you run the model.

> 6.2 Change only `nn.Linear(6, 4)` to `nn.Linear(5, 4)`. At which operation does the shape first become incompatible? What does the number 6 measure?

## 07 Gradients and One Training Step

A training step changes a model's parameters to reduce its error. PyTorch can compute the derivatives needed for that step. You will use a model with only two weights and one bias, so you can check the effect of the update with a calculator.

**Official tutorial** [Automatic Differentiation with torch.autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) · **File** `07_autograd.py`

### Calculate a prediction and its loss

```python
import torch

def half_squared_error(prediction, target):
    return 0.5 * (prediction - target) ** 2

x = torch.tensor([1., 2.])
target = torch.tensor(5.)
weights = torch.tensor([0., 1.], requires_grad=True)
bias = torch.tensor(0., requires_grad=True)

prediction = x @ weights + bias
loss = half_squared_error(prediction, target)
print(prediction.item(), loss.item())  # 2.0 4.5
```

The prediction is `1*0 + 2*1 + 0`, which is 2. The **target** is the value we want to predict, here 5. The **loss** is a single number that measures the mismatch. Half the squared difference is $0.5(2-5)^2 = 4.5$.

`requires_grad=True` tells PyTorch to record operations involving the parameters so it can compute derivatives later. `loss.item()` extracts a Python number for display. Keep the tensor `loss` for the next step, because it carries the record of how it was calculated.

### Compute the gradients

```python
loss.backward()
print("Weight gradients:", weights.grad)   # tensor([-3., -6.])
print("Bias gradient:", bias.grad)          # tensor(-3.)
```

A **gradient** tells you how the loss responds to a small change in each parameter. The negative entries here mean that increasing any of the three parameters slightly would reduce the loss at this point. `loss.backward()` works backward through the recorded operations and places the results in `.grad` on the parameter tensors.

You can verify the signs without following PyTorch's internal logic. The derivative of the loss with respect to the prediction is `prediction - target = -3`. Increasing the first weight by a tiny amount changes the prediction by one times that amount. The second weight changes it by two times that amount, and the bias by one. Multiply each by -3 to get -3, -6, and -3.

### Update in the direction that reduces the loss

```python
learning_rate = 0.1
with torch.no_grad():
    weights -= learning_rate * weights.grad
    bias -= learning_rate * bias.grad
    updated_prediction = x @ weights + bias
    updated_loss = half_squared_error(updated_prediction, target)

print(f"Updated prediction: {updated_prediction.item():.2f}")
print(f"Updated loss: {updated_loss.item():.2f}")
```

The **learning rate** scales the size of the update. Subtracting 0.1 times each gradient moves the weights to `[0.3, 1.6]` and the bias to 0.3. Plug them back into the same formula. The prediction is 3.8 and the loss is 0.72.

The `no_grad()` block pauses gradient recording while you change the parameters in place and check the new answer. The parameters still have `requires_grad=True`, so a forward pass outside the block can start a new record. Chapter 8 uses an optimizer to apply this update rule repeatedly.

### Why the sign matters

If $p$ is the prediction and $t$ is the target, the square in the loss gives a derivative of $2(p-t)$. The factor $1/2$ cancels that 2. In the model $p=x_1w_1+x_2w_2+b$, changing $w_2$ by a small amount changes $p$ by $x_2$ times that amount. Putting the two slopes together is the chain rule.

$$
\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial p}\frac{\partial p}{\partial w_2} = (p-t)x_2 = (2-5)\times 2 = -6.
$$

After the update, the prediction is closer to the target. The calculation used to produce that prediction took place inside `no_grad()`. To continue training, compute a new prediction outside that block. PyTorch will construct a fresh graph of the operations it needs to differentiate.

**Exercises**

> 7.1 Start again with a target of 1. Predict the three gradients, then compute the new prediction and loss after one update.

> 7.2 Immediately after the first `backward()`, recompute the prediction and loss and call `backward()` again. Keep the parameters fixed and leave the existing gradients in place. Compare the new gradients with the first ones. What would happen if you reused the original loss tensor?

## 08 Training and Evaluating a Classifier

You have seen how to calculate scores, read a batch, and apply a gradient update. This chapter combines those operations in a training loop. The task is to decide whether the first of two numbers is larger. Its simple rule lets you check both the training labels and the model's predictions.

**Official tutorial** [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) · **File** `08_training_loop.py`

### Make labeled data and set up the loaders

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

train_x = torch.tensor([
    [-3., 0.], [0., -3.], [-2., 0.], [0., -2.],
    [-1., 2.], [2., -1.], [-3., -2.], [-2., -3.],
    [1., 3.], [3., 1.], [0., 2.], [2., 0.],
])
test_x = torch.tensor([
    [-2., 1.], [1., -2.], [0., 3.], [3., 0.],
    [-2., -1.], [-1., -2.], [1., 2.], [2., 1.],
])
train_y = (train_x[:, 0] > train_x[:, 1]).long()
test_y = (test_x[:, 0] > test_x[:, 1]).long()
```

The comparison produces one Boolean per row. `.long()` converts `True` to 1 and `False` to 0. That gives us twelve labeled training examples and eight labeled test examples. The training set supplies the examples the model learns from. The test set lets you measure how well the learned rule works on separate examples.

```python
train_loader = DataLoader(
    TensorDataset(train_x, train_y),
    batch_size=4,
    shuffle=True,
    generator=torch.Generator().manual_seed(336),
)
test_loader = DataLoader(
    TensorDataset(test_x, test_y), batch_size=4, shuffle=False
)
```

`TensorDataset` pairs already-created tensors along their first axis, like the class you wrote in Chapter 4. The training loader shuffles the order as each pass begins, and its seed makes that sequence of orders repeatable. The test loader keeps a fixed order for inspection.

### From scores to probabilities

```python
model = nn.Linear(2, 2)
nn.init.zeros_(model.weight)
nn.init.zeros_(model.bias)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
```

Both class scores start at zero. This single linear classifier can learn because the two output classes receive different error signals. If you copy that initialization to every layer of a multilayer network, identical hidden units can receive identical updates, or no useful update at all. For the networks in Chapters 6 and 10, keep the default random initialization of the linear layers.

Suppose the true class is 0. The **softmax** function exponentiates each score and divides it by the sum of the exponentials. That gives a distribution of positive probabilities that sum to one. For a pair of scores $z_0,z_1$, the probability of class 0 is $p_0$. The **cross-entropy** for a single example with label 0 is the negative natural logarithm of $p_0$.

$$
p_0=\frac{e^{z_0}}{e^{z_0}+e^{z_1}}, \qquad L=-\ln p_0.
$$

With scores `[0, 0]`, the two exponentials both equal 1. The true class gets probability $1/2$, so $-\ln(0.5)\approx0.693$. With `[2, 0]`, its probability rises to $7.389/(7.389+1)\approx0.881$ and its loss drops to about 0.127.

Run `cross_entropy.py` to check the two hand calculations. The rows represent two examples. Each label is the column index of the correct class.

```python
"""Check the two examples in Chapter 8, one row at a time."""
import torch
from torch import nn

scores = torch.tensor([[0., 0.], [2., 0.]])
targets = torch.tensor([0, 0])
probabilities = scores.softmax(dim=1)
print(probabilities)
print(-probabilities[:, 0].log())
loss_per_row = nn.CrossEntropyLoss(reduction="none")(scores, targets)
print(loss_per_row)
print(nn.CrossEntropyLoss()(scores, targets))
```

The first print shows both probability distributions. The next two lines of output agree, up to rounding. The default loss averages the two values, about 0.410. In training, pass the original logits to `CrossEntropyLoss`. It computes log probabilities internally in a numerically stable way. Feeding it the probabilities would apply a second normalization and change the loss. See [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

### Carry out one pass through the training set

An **optimizer** holds references to the parameters and the settings it uses to change them. Here `SGD` stands for stochastic gradient descent. It applies the update rule from Chapter 7 using one batch at a time.

```python
def train_one_epoch(loader, model, loss_fn, optimizer):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(batch_y)
        sample_count += len(batch_y)
    return loss_sum / sample_count
```

An **epoch** is one pass through the training examples. At the start of each batch, `zero_grad()` clears the gradients from the previous one. Then the model computes scores, the loss compares them with the labels, and `backward()` computes gradients. `step()` applies the parameter update. Clearing at the start matters because successive backward calls accumulate gradients by default.

The loss function returns a batch mean. To get a mean over examples, multiply each batch mean by its actual size, add the resulting totals, and divide by the number of examples. Suppose four examples have mean loss 0.2 and one final example has loss 0.7. Averaging the two batch means would give 0.45, giving the last example as much influence as all four earlier ones combined. Counting each example once gives

$$
\frac{4(0.2)+1(0.7)}{4+1}=0.30.
$$

### Measure accuracy on the test set

```python
def accuracy(loader, model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            logits = model(batch_x)
            predicted = logits.argmax(dim=1)
            correct += (predicted == batch_y).sum().item()
            total += len(batch_y)
    return correct / total
```

A [Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html) layer randomly zeros some activations during training and passes them through during evaluation. Calling `model.eval()` selects evaluation behavior. Our model contains just one linear layer, so this switch leaves its scores unchanged. `torch.no_grad()` pauses the recording used for backpropagation. In this loop, `argmax(dim=1)` supplies one prediction per row. Comparing with the labels gives a Boolean tensor. Its sum counts correct predictions, and accuracy is that count divided by the total number of examples.

### Run fifteen epochs

```python
print(f"Initial test accuracy: {accuracy(test_loader, model):.0%}")

for epoch in range(1, 16):
    train_loss = train_one_epoch(train_loader, model, loss_fn, optimizer)
    if epoch in (1, 5, 10, 15):
        print(f"Epoch {epoch:2d} | train loss {train_loss:.4f}")

print(f"Final test accuracy: {accuracy(test_loader, model):.0%}")
```

With twelve training examples and batches of four, you have three updates per epoch and 45 updates altogether. In a reference CPU run the mean training loss fell from 0.5982 in the first epoch to 0.0769 in the last. Accuracy on this eight-example test set rose from 50% to 100%. Each example is worth 12.5 percentage points, so the score can saturate quickly. Check the loss after accuracy reaches 100%. Even when every decision is correct, the model can still increase the probability of the true class. Chapter 10 uses a separate validation set to monitor learning.

**Exercises**

> 8.1 Change only the training batch size to 5. Predict the batch sizes, the number of updates per epoch, and the count over 15 epochs.

> 8.2 For logits `[0, 2]` with true class 0, estimate the probability of the true class and the loss. Compare it with a model that gives the classes equal scores.

> 8.3 Start with an empty file, `my_loop.py`. Use the specification below to write a training loop from memory. Count the updates, print the mean loss for each epoch and predict two unseen pairs.

**Data.** Use the six rows `[[2., 0.], [0., 2.], [3., 1.], [1., 3.], [0., -1.], [-1., 0.]]`. The label is 1 when the first value is greater and 0 otherwise. Hold out `[4., 1.]` and `[1., 4.]` for prediction.

**Setup.** Train a zero-initialized `nn.Linear(2, 2)` for three epochs. Use batches of four in the given order, cross-entropy and SGD with learning rate 0.1. Include the short last batch.

## 09 Saving and Loading Models

Training may run in one program and prediction in another. A **checkpoint** is a file saved during or after training that you can load later. This chapter first checks a save-and-load cycle with known weights. It then shows how the same idea works across two independent scripts.

**Official tutorial** [Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) · **File** `09_save_load.py`

### Pick a model with a known answer

```python
from pathlib import Path

import torch
from torch import nn

model = nn.Linear(2, 2)
with torch.no_grad():
    model.weight.copy_(torch.tensor([[-1., 1.], [1., -1.]]))
    model.bias.copy_(torch.tensor([0.25, -0.25]))

inputs = torch.tensor([[-2., 1.], [1., -2.], [0., 2.]])
model.eval()
with torch.no_grad():
    original_logits = model(inputs)
```

`nn.Linear(2, 2)` takes two input features and produces two scores. Set the weights and biases to fixed values so you can repeat the experiment. `copy_` writes into parameters already held by the layer. Here `no_grad()` lets you assign their values without recording an update. Run the three inputs through this model to obtain three pairs of reference scores.

### Save the parameter values

```python
checkpoint = (
    Path(__file__).resolve().parent / "checkpoints" / "linear_classifier.pt"
)
checkpoint.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), checkpoint)
```

`model.state_dict()` makes a mapping from names such as `weight` and `bias` to tensors. Models can also include saved buffers, for example running averages in some layers. `torch.save` writes that mapping to disk. The `.pt` suffix is a convention used by PyTorch projects.

`Path(__file__)` uses the script's own location to find its `checkpoints` folder. This works even if you launch the script from another directory. Run this example as a saved `.py` file so Python provides `__file__`.

### Rebuild, load, and compare

```python
restored = nn.Linear(2, 2)
weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
restored.load_state_dict(weights)
restored.eval()

with torch.no_grad():
    restored_logits = restored(inputs)

max_difference = (original_logits - restored_logits).abs().max().item()
print("Largest score difference:", max_difference)
torch.testing.assert_close(restored_logits, original_logits)
```

`torch.load` reads the mapping from the file. `restored.load_state_dict(weights)` fills the named parameters in the new layer. The layer is created with the same input and output sizes so those saved tensors fit. `map_location="cpu"` loads the saved tensor data onto the CPU.

The argument `weights_only=True` restricts how the loader reconstructs objects from a file. It supports plain tensor state dictionaries and certain basic types. It does not select which layer to load, and a file should still come from a trusted source. See the [serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization.html).

`restored` is a fresh object with methods such as `load_state_dict()` and `eval()`. Put it in evaluation mode and pass in the same three inputs. A maximum difference of 0.0 means the scores for those inputs match exactly. The assertion turns the comparison into a test you can run again after making changes.

### What the comparison checks

The two objects allow us to perform a controlled experiment. Both receive the same inputs, and the second object knows only what we gave it through the checkpoint. Matching three scores per class is a useful spot check. We can check each saved parameter directly as well.

```python
assert restored is not model
for name, value in model.state_dict().items():
    torch.testing.assert_close(value, restored.state_dict()[name])
```

Use the same architecture for this comparison. The weight of the original layer has two output rows and two input columns. The bias has one value for each output row.

### Save in one script and predict in another

Open the `09_save_load` folder. Its `train.py` learns the two-class rule from Chapter 8. It imports the same `build_model()` function used by `predict.py`. The snippets below mark where each piece belongs.

```python
# In 09_save_load/predict.py
def build_model():
    return nn.Linear(2, 2)
```

```python
# In 09_save_load/train.py
from predict import DEFAULT_CHECKPOINT, build_model

# Inside main(), after the training loop
args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), args.checkpoint)
```

The training process writes its learned state. The prediction process starts later, creates its own model, reads the checkpoint, and prepares an input tensor. This makes it possible to run a prediction without starting training.

```python
# 09_save_load/predict.py, after parsing the CLI arguments
model = build_model()
weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
model.load_state_dict(weights)
model.eval()

features = torch.tensor([[args.feature_a, args.feature_b]], dtype=torch.float32)
with torch.no_grad():
    logits = model(features)
    prediction = logits.argmax(dim=1).item()
```

`[[args.feature_a, args.feature_b]]` has an outer list for the batch and an inner list for the two features. Shape `[1, 2]` lets the model and `argmax(dim=1)` work the same way they do on larger batches. The result is one class ID, which `.item()` returns as a Python integer.

Run the complete files from the `practice` folder. The first command writes the weights. The other two evaluate the pairs `(3, 1)` and `(-2, 1)`. The reference classifier predicts class 1 and class 0, respectively.

```bash
python 09_save_load/train.py
python 09_save_load/predict.py 3 1
python 09_save_load/predict.py -2 1
```

**Exercises**

> 9.1 Run the two-script example with inputs `2 5`. Predict the result from the original rule before running the command.

> 9.2 In a copy of the single-file example, rebuild the model with `nn.Linear(3, 2)`. Which line fails before prediction? Compare the expected and saved weight shapes.

## 10 A Fashion-MNIST Classifier

Train a classifier on Zalando Research’s [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset, introduced by [Han Xiao, Kashif Rasul and Roland Vollgraf (2017)](https://arxiv.org/abs/1708.07747). Inspect the images, follow a batch through the network, save the best validation checkpoint and predict a new image in a separate program.

**Official tutorial** [Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) · **Folder** `10_fashion_mnist`

### Inspect the data

Run the commands from `practice`. The first one shows six training examples. The next three train the model, draw its history, and predict a single test image. Run them one at a time. Close each figure window to return to the terminal.

```bash
python 10_fashion_mnist/show_images.py
python 10_fashion_mnist/train.py --epochs 10
python 10_fashion_mnist/plot_history.py
python 10_fashion_mnist/predict.py --index 1
```

The full lecture notes ZIP includes the four original compressed data files. TorchVision checks the archives and extracts them on first use. If you have only the PDF attachment and the default download fails, run `python appendix_b/prepare_data.py` and retry. That script fetches the archives from the public dataset repository.

The file `data.py` imports `FashionMNIST` from `torchvision.datasets` and `ToTensor` from `torchvision.transforms`. Its `ROOT` points to the data folder beside the script.

```python
def load_images(train):
    return FashionMNIST(
        root=ROOT,
        train=train,
        transform=ToTensor(),
        download=True,
    )
```

The training split holds 60,000 images. The separate test split holds 10,000. For each item, `ToTensor()` converts the grayscale image to floating-point values in the range 0 to 1 and adds its channel axis. TorchVision returns an integer label. The loader collects the labels into a tensor for each batch. See the [FashionMNIST dataset reference](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html).

### Show one picture before training

The first thing to check is whether an image and its label agree. Save this short example beside `data.py` or open `show_images.py`, which uses the same steps to draw six examples.

```python
import matplotlib.pyplot as plt
from data import load_images

dataset = load_images(train=True)
image, label = dataset[0]
print(image.shape, label)
plt.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
plt.title(dataset.classes[label])
plt.axis("off")
plt.show()
```

![The first six training images and their labels from Zalando Research’s Fashion-MNIST.](figures/samples-print.png)

The tensor has shape `[1, 28, 28]`. Calling `squeeze(0)` removes the single channel for display and gives `imshow` the two-dimensional grid it expects for grayscale. The fixed range makes the same brightness mean the same thing in every image. The downloaded data use integer IDs. The list `dataset.classes` gives each ID a name.

### Reserve a validation set

```python
def split_training_data():
    images = load_images(train=True)
    return random_split(
        images, [54000, 6000],
        generator=torch.Generator().manual_seed(336),
    )
```

A **validation set** is a group of examples kept out of gradient updates. Every epoch we measure how well the model predicts these examples. We use their loss to choose a checkpoint, so we still need an untouched test set for the final assessment.

The split uses a fixed seed. Both subsets come from the original training data and share the same transform. The test split stays separate. The sampling order for training can change each epoch without changing which examples belong to validation.

#### Choosing a device before the first batch

Chapter 6 gave us a model and Chapter 8 showed how an optimizer updates it. Where should these calculations happen? The CPU works for all the examples. A graphics processor (GPU) can run many operations in parallel. On a supported NVIDIA system PyTorch calls the device `cuda`. On a supported Mac it uses Apple's Metal backend, `mps`.

Run the following from `practice` to check what this particular installation can use.

```bash
python device_check.py
```

```python
"""Use the first available accelerator for a tiny calculation."""
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

x = torch.tensor([[1., 2., 3.]], device=device)
model = torch.nn.Linear(3, 2).to(device)
scores = model(x)
print(scores.shape, scores.device)
print(scores.detach().cpu())
```

The script chooses the first available device, creates a row of three features on it and moves a linear layer to the same place. The layer produces two scores. Check for `torch.Size([1, 2])` and a device name. The scores vary because the layer starts with random weights. The last line detaches the result from the graph and brings it back to the CPU for display.

**Keep each batch together.** Move the model before constructing its optimizer. Then move both inputs and labels inside the loop. If you see a device mismatch, compare `images.device`, `labels.device` and `next(model.parameters()).device`.

**Choose one run.** The command in Section 10.1 uses the CPU. If the check reports `cuda` or `mps`, you may use the corresponding alternative below. Each training run writes its own results to the same two files, `best.pt` and `history.csv`. Save copies before comparing devices.

```bash
python 10_fashion_mnist/train.py --epochs 10 --device cuda
python 10_fashion_mnist/train.py --epochs 10 --device mps
```

If the script reports `cpu`, continue with the default. For more on accelerator support see the [PyTorch installation selector](https://pytorch.org/get-started/locally/) and the [MPS notes](https://docs.pytorch.org/docs/stable/notes/mps.html).


### Read the first batch

The architecture lives in `model.py`. Compare this with the model in Chapter 6. The input width is now $28\times28=784$ and the output has one score for each of ten clothing categories.

```python
def build_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
```

The training program imports `build_model` from `model.py` and `split_training_data` from `data.py`. Its command-line argument `args.device` defaults to `cpu`. The model moves to that device before the optimizer is created.

```python
device = torch.device(args.device)
torch.manual_seed(336)
train_set, val_set = split_training_data()
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64)
model = build_model().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
```

To inspect a batch yourself, temporarily insert the following lines after the setup in `train.py`. You can remove them before the reference run. Starting a shuffled iterator consumes random numbers and can change the order of later batches.

```python
images, labels = next(iter(train_loader))
with torch.no_grad():
    scores = model(images.to(device))
print(images.shape, labels.shape, scores.shape)
```

**Output**

```text
torch.Size([64, 1, 28, 28]) torch.Size([64]) torch.Size([64, 10])
```

The loader delivers 64 images. Flatten makes a table with 64 rows and 784 columns. The hidden layer maps this to 128 columns, and the output has ten. Each row in the result has exactly one matching label.

### Train and measure one epoch

Read the two functions together. The training pass updates the parameters after every batch. It records the loss each batch produced just before its update.

```python
def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0
    count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        count += len(labels)
    return loss_sum / count
```

Dividing 54,000 by 64 gives 843 full batches and a final batch of 48. Counting `len(labels)` gives the last batch its correct weight. The following pass measures the model with its parameters held fixed.

```python
def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    count = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * len(labels)
            predicted = logits.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            count += len(labels)
    return loss_sum / count, correct / count
```

Each score table supplies two measurements. The correct column's probability determines the loss. The winning column determines the predicted class. Evaluation uses every example, including the last 48 of the validation set. The validation loader holds 6,000 examples, so it takes 94 batches to finish.

### Choose a checkpoint

This is the outer loop in `train.py`. It calls both functions from the previous page and saves weights whenever validation loss reaches a new low.

```python
history = []
best_loss = float("inf")
best_epoch = None
for epoch in range(1, args.epochs + 1):
    train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
    history.append((epoch, train_loss, val_loss, val_acc))
    print(f"Epoch {epoch:2}  train {train_loss:.4f}  "
          f"validation {val_loss:.4f}  accuracy {val_acc:.2%}")
    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch
        torch.save(model.state_dict(), CHECKPOINT)
```

Starting `best_loss` at infinity means the first finite loss sets the initial record. The script writes one row per epoch to `history.csv`, with columns for epoch, training loss, validation loss and validation accuracy. It writes weights to `best.pt` in the same directory.

After all ten epochs, load the selected weights before measuring the test set. The last weights in memory can differ from those selected on validation.

```python
state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model.load_state_dict(state)
test_loader = DataLoader(load_images(train=False), batch_size=64)
test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
```

The Mac CPU run selected epoch 10 and classified 8,680 of 10,000 test images correctly (86.80%, mean loss 0.3563). A reader using the same versions, seed and CPU mode on Linux reported epoch 9 and 87.17%. Your results can vary across computers.

### Read the measurements

| Epoch | Train loss | Validation loss | Validation accuracy |
|---|---|---|---|
| 1 | 0.6435 | 0.4821 | 82.77% |
| 4 | 0.3745 | 0.3685 | 86.77% |
| 5 | 0.3563 | 0.3904 | 85.80% |
| 7 | 0.3261 | 0.3810 | 85.32% |
| 9 | 0.3053 | 0.3220 | 88.35% |
| 10 | 0.2976 | 0.3216 | 88.08% |

### Interpret the learning curves

Run `python 10_fashion_mnist/plot_history.py`. It reads the CSV file, saves `curves.png` and displays both plots. The dotted vertical line marks the selected epoch.

![Ten epochs on Fashion-MNIST. Both loss curves use cross-entropy. Accuracy on the right is measured on the validation split.](figures/curves-print.png)

**Why your result can differ.** The seed fixes the random starting point. Computers can still add floating-point numbers in different orders. Small differences can accumulate over many updates. Epochs 9 and 10 differ by only 0.0004 in the displayed validation losses. Check that your script selects the lowest loss in *your* log. See [Reproducibility](https://docs.pytorch.org/docs/2.12/notes/randomness.html).

Look first at epochs 4 and 5. The training loss fell, yet the validation loss rose. If we had stopped watching there, we would have missed the recovery in epoch 6. A second rise in epoch 7 also gave way to a lower loss.

**Overfitting** is a pattern in which the model keeps fitting the training examples better while its performance on unseen examples deteriorates. A growing gap over several epochs is a reason to look more closely. These ten points show a few short reversals, followed by further improvement. A single rise gives too little evidence to conclude that overfitting has set in.

The training line averages batches seen while the weights were changing. The validation line uses the model at the end of each epoch. This helps explain why the initial training loss can be higher even though the training examples produced the updates.

### Reproduce a curve from the CSV

Inside `plot_history.py`, `rows` is a list of dictionaries read by `csv.DictReader`. The first column becomes the horizontal axis. The other columns supply the observations.

```python
epochs = [int(row["epoch"]) for row in rows]
validation = [float(row["val_loss"]) for row in rows]
plt.plot(epochs, validation, "o-")
plt.xlabel("Epoch")
plt.ylabel("Validation cross-entropy")
plt.show()
```

Recall Chapter 8. A change in a probability can change the loss without changing the prediction.

### Predict one image in a new process

The following terminal command selects the second test image. The option starts with two ASCII hyphens.

```bash
python 10_fashion_mnist/predict.py --index 1
```

The file `predict.py` creates the same network, loads `best.pt` onto the CPU, and draws the image alongside its true and predicted labels. This excerpt starts after the command-line argument and test index have been checked.

```python
model = build_model()
weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()
image, label = test_set[args.index]
with torch.no_grad():
    logits = model(image.unsqueeze(0))
predicted = logits.argmax(dim=1).item()

actual_name = test_set.classes[label]
predicted_name = test_set.classes[predicted]
print(f"Image {args.index} | true {actual_name} | predicted {predicted_name}")
plt.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
plt.title(f"True: {actual_name}     Predicted: {predicted_name}")
plt.axis("off")
```

`unsqueeze(0)` adds a batch dimension for the model. Later, `squeeze(0)` removes the image's single channel for display. The variable `image` itself stays three-dimensional.

![Fashion-MNIST test images from Zalando Research. Each dataset label appears above the model’s prediction.](figures/predictions.png)

The script also saves the figure as `prediction_1.png` for index 1. Use the indices printed below the examples to inspect a correct prediction and a mistake. The specific mistakes can change when you train again.

**Exercises**

> 10.1 Use the supplied learning curves. Which epoch would you select by validation accuracy? Which would you select by validation loss? Explain why the choices can differ.

> 10.2 Run the single-image predictor with index 1. Trace the image shape from the dataset to the class ID. Does omitting `unsqueeze(0)` raise an error in this particular model? Explain your result.

#### Design a learning-rate experiment

> 10.3 You have time for five epochs per run. Which learning rate would you use for this classifier? Write down a prediction and a reason before you run any code. Design a comparison that would let you change your mind.

**Decide what to measure.** Suppose one run peaks early and another improves slowly. Would you compare their highest accuracies, their last accuracies or their losses? Write down your criterion first. To compare with Appendix C, also record validation accuracy at the end of epoch 5.

**Make the runs comparable.** Try `0.001`, `0.01`, `0.1` and `1.0`. List what must stay fixed. Explain why training a single model for twenty epochs and changing its learning rate every five epochs would answer a different question.

**Build the experiment.** Start with an empty file beside `train.py`. Reuse `train_epoch` and `evaluate`. Write a loop that creates a fresh model and optimizer for each rate and records the validation scores after each epoch. Keep the test set untouched. If you want to check your design, the supplied program runs the four trials and saves `learning_rates.csv`.

```bash
python 10_fashion_mnist/compare_rates.py
python 10_fashion_mnist/plot_rates.py
```

These runs use the CPU. They leave `best.pt` and `history.csv` alone. The second program reads the CSV and writes `learning_rates.png`.

#### Read the evidence

For each row record the validation accuracy at the end of the first and fifth epochs. Include a brief observation about the three intervening points. If a run becomes unstable, record that too.

| Rate | Epoch 1 | Epoch 5 | Observation |
|---|---|---|---|
| 0.001 | | | |
| 0.01 | | | |
| 0.1 | | | |
| 1.0 | | | |

A classifier that guesses uniformly among ten labels has expected accuracy 10%. If a run scores near 10%, check the ten prediction counts printed at the end of the trial. What would those counts look like if the classifier always gave the same answer?

**Hand in** your prediction, the table, the plot and a short recommendation. Cite two numbers. Propose one new run that could challenge your explanation. You might choose a rate between two you already tried, or repeat one trial with a different seed.

## Appendix A | From features to attention heads

Run `appendix_a.py` to apply Chapter 3 to multi-head attention ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762), Section 3.2.2). See [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html) for the shape operations.

### Split one axis, then swap two axes

```python
import torch

B, T, N, D = 2, 3, 2, 4
x = torch.arange(B * T * N * D).reshape(B, T, N * D)

split_heads = x.reshape(B, T, N, D)
by_head = split_heads.transpose(1, 2)
```

For this exercise, a **token** is one position in a sequence, like a word or part of a word in a text model. Each token has eight features. A **head** gets its own group of those features. You only need to know how they are grouped to follow this code.

| Symbol | Meaning here |
|---|---|
| `B` | Two sequences in the batch |
| `T` | Three token positions per sequence |
| `N` | Two heads per token |
| `D` | Four features per head |

Reshape `[B, T, N*D]` to `[B, T, N, D]` to split the last axis into two. Then swap axes 1 and 2. The result is `[B, N, T, D]`, a layout where you can select a head and get its features across the sequence.

### Make sure the values survived

```python
assert split_heads[0, 2, 1].tolist() == [20, 21, 22, 23]
assert by_head[0, 1, 2].tolist() == [20, 21, 22, 23]

restored = by_head.transpose(1, 2).reshape(B, T, N * D)
assert torch.equal(restored, x)
```

In `split_heads[0, 2, 1]`, the three indices select batch 0, token 2, and head 1. After swapping axes, use `by_head[0, 1, 2]` to retrieve the same four numbers. Swap the axes back and combine the last two to reconstruct the original tensor. `torch.equal` checks that all 48 values are back in their original positions.

The batch, token, head and feature axes have lengths 2, 3, 2 and 4. The letter `N` counts heads here. In image code `H` continues to mean height. If you follow the first four values of batch 1 through both transformations, you should still find `[24, 25, 26, 27]` at `by_head[1, 0, 0]`.

## Appendix B | Inside the image files

TorchVision takes care of file formats in Chapter 10. Here we open the same archives ourselves. Run both scripts from `practice`. The first one checks the downloads. The second one reads the images and labels and prints the first example's shape and class.

```bash
python appendix_b/prepare_data.py
python appendix_b/data.py
```

### Download and check the data

Each split has an image archive and a label archive. In `appendix_b/prepare_data.py`, `ARCHIVES` pairs each filename with a checksum published by [Zalando Research](https://github.com/zalandoresearch/fashion-mnist). The functions below use the imports and constants at the top of that file.

```python
def checksum(path: Path) -> str:
    digest = md5(usedforsecurity=False)
    with path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

The function reads up to one mebibyte at a time and returns a short description of the file's bytes. A mismatch can reveal an incomplete or corrupted download. If the local file already matches, the next function can return immediately.

```python
def download(name: str, expected_checksum: str) -> None:
    destination = DATA_DIR / name
    if destination.is_file() and checksum(destination) == expected_checksum:
        print(f"Verified {name}")
        return

    # Replace the destination only after the full archive is verified.
    print(f"Downloading {name}", flush=True)
    with TemporaryDirectory(dir=DATA_DIR) as folder:
        temporary = Path(folder) / name
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            with temporary.open("wb") as output:
                copyfileobj(response, output)
        if checksum(temporary) != expected_checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        temporary.replace(destination)
    print(f"Verified {name}")
```

The temporary directory lives inside `DATA_DIR`. The script checks the new file there before moving it into place. If the transfer fails, Python cleans up the temporary directory and leaves the previous destination alone.

### Read images and labels from the archives

The functions here and on the next page come from `appendix_b/data.py`. A gzip archive compresses an IDX file. Opening it with `gzip.open` lets us read the original bytes, starting with a short header that describes what follows.

```python
def read_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        magic, count, height, width = struct.unpack(">IIII", stream.read(16))
        pixels = bytearray(stream.read())
    shape_ok = (magic, height, width) == (2051, 28, 28)
    if not shape_ok or len(pixels) != count * height * width:
        raise ValueError(f"Invalid Fashion-MNIST image archive: {path}")
    data = torch.frombuffer(pixels, dtype=torch.uint8)
    return data.reshape(count, height, width)


def read_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        labels = bytearray(stream.read())
    if magic != 2049 or len(labels) != count:
        raise ValueError(f"Invalid Fashion-MNIST label archive: {path}")
    return torch.frombuffer(labels, dtype=torch.uint8).to(torch.long)
```

The `>` in `">IIII"` means that the most significant byte comes first. Each `I` reads a four-byte unsigned integer. The four fields in an image header are a format identifier, the number of images, their height and their width. A label header uses only the first two fields.

| Archive | Header size | Expected data after the header |
|---|---|---|
| Images | 16 bytes | One byte per pixel, `count * 28 * 28` bytes |
| Labels | 8 bytes | One byte per class ID, `count` bytes |

For the training set the image payload should contain $60{,}000 \times 28 \times 28 = 47{,}040{,}000$ bytes. The length check catches a mismatch before `reshape`. The original values run from 0 to 255, which fit in `torch.uint8`. For the class IDs we convert to `torch.long`, the integer type used for class targets in Chapter 8.

The first image and first label describe the same item. That pairing relies on reading the two files in the same order.

### Fetch one labeled image

The reader returns a stack of raw images. An individual image at this point has two axes. To give it the shape and range used in Chapter 10 we add a channel axis and divide the floating-point pixel values by 255.

```python
def prepare_image(pixels: torch.Tensor) -> torch.Tensor:
    """Scale pixels and add one channel axis."""
    return pixels.to(torch.float32).unsqueeze(0) / 255.0
```

The dataset constructor chooses a pair of files and makes sure their counts agree. In the excerpt below the two methods are shown as they appear inside the dataset class, with the common indentation removed.

```python
def __len__(self) -> int:
    return len(self.images)

def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    return prepare_image(self.images[index]), self.labels[index]
```

`__len__` reports the number of examples. The index in `__getitem__` selects an image and the corresponding label. Only the selected image is converted to floating point, so the rest of the stack can remain in its original byte representation.

### Check the first item

```python
if __name__ == "__main__":
    images = FashionMNIST(train=True)
    image, label = images[0]
    print(len(images), image.shape, CLASS_NAMES[label.item()])
```

**Output**

```text
60000 torch.Size([1, 28, 28]) Ankle boot
```

The first value counts the training records. The next three numbers give the number of channels, height and width of one image. The class ID indexes `CLASS_NAMES`. Compare this answer with the first picture in Section 10.2.

Change `train=True` to `train=False` in a copy of the last block. Which number must change? The test archive contains 10,000 images with the same dimensions as the training images.

## Appendix C | Worked answers

Use the printed examples as starting points. For experiments that intentionally break a script, make a copy and change one line at a time. The explanations below refer to the original inputs.

### Tensors and indexing

**1.1** A single integer selects one row and removes its axis. The result of `x[1]` has shape `[3]`. A slice keeps the axis, so `x[1:2]` has shape `[1, 3]` and is the two-dimensional input.

**1.2** Use `x[:, 1:]`. It takes every row and starts at column 1. The result is `[[2, 3], [5, 6]]` with shape `[2, 2]`. The equivalent slice `x[:, -2:]` also works.

### Reading scores

**2.1** The result is `[0, 1, 1, 1]`. Both rows score -1.5 in the first column. For a tie, `argmax` returns the first index that attains the maximum. Row 1 has the larger score in the other three columns.

**2.2** The first failing operation is `x @ weights`. The integer literals give `x` the type `torch.int64` and the weights are `torch.float32`. Use `x = x.to(weights.dtype)` before matrix multiplication. You can also supply `dtype=torch.float32` when creating `x`.

### Shape and order

**3.1** Reshape takes the next pair in order, so the entry is 2, originally at `small[0, 2]`. Transpose exchanges indices, so the entry is 1, originally at `small[0, 1]`.

**3.2** There are twelve entries and `[2, 5]` has room for only ten. Use `images.reshape(2, 6)` or `images.flatten(start_dim=1)`. The latter keeps axis 0 for any batch size. Another valid form is `images.reshape(images.size(0), -1)`.

### Batching

**4.1** The two batches have shapes `[3, 3]` and `[2, 3]`. The second contains dataset indices 3 and 4, with labels `[1, 3]`.

**4.2** Index 4, with input `[13., 14., 15.]` and label 3, is dropped. Concatenating the full batches now gives four examples. Both checks in Section 4.3 compare four rows with five. The first stops the script before the second runs. The checks in Section 4.4 still pass in isolation because the first batch is unchanged.

### Image transforms

**5.1** The indices are channel 0, row 1, column 0. That pixel has value 128. Its scaled value is $128/255 \approx 0.502$. The first index selects the only grayscale channel.

**5.2** The sample shape check fails. Without the channel axis, the single image has shape `[2, 3]`. Stacking two such images gives `[2, 2, 3]`. The expected layout has a separate channel axis, `[2, 1, 2, 3]`.

### Building a model

**6.1** Each of two images receives five scores. The shape is `[2, 5]`. The first layer has $6\times4+4=28$ parameters. The output layer has $4\times5+5=25$, for 53 total.

**6.2** The first linear layer receives six features but expects five. A one-channel image of height 2 and width 3 contains six pixels. Restore `nn.Linear(6, 4)` to make its input width match the flattened image.

### Gradients

**7.1** Prediction 2 minus target 1 gives 1. The gradients are `[1, 2]` and 1. Subtracting 0.1 times those gradients gives weights `[-0.1, 0.8]` and bias -0.1. The new prediction is $-0.1+1.6-0.1=1.4$ and the loss is $0.5(1.4-1)^2=0.08$.

**7.2** Insert these lines just after the first backward pass, before the update, with the original target of 5.

```python
second_loss = half_squared_error(x @ weights + bias, target)
second_loss.backward()
print(weights.grad, bias.grad)
```

The second forward pass creates a fresh graph. The same two weight gradients accumulate to `[-6., -12.]` and the bias gradient becomes -6. Calling `loss.backward()` again on the old graph in this example raises an error because saved intermediates have already been released. Restart the example before running the original update.

### Training and evaluation

**8.1** Twelve examples form batches of 5, 5 and 2. There are three calls to `optimizer.step()` in each epoch and 45 over 15 epochs. The last batch contributes only two examples to the mean.

**8.2** The probability of class 0 is $1/(1+e^2) \approx 0.1192$. Its negative natural logarithm is about 2.127. This is a much larger penalty than the 0.693 for equal scores, because the true class receives much less probability.


**8.3** Here is one solution. Compare your own update count and predictions before comparing individual lines. The complete file is `solutions/08_from_scratch.py`.

```python
"""A worked solution to Exercise 8.3."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

x = torch.tensor([[2., 0.], [0., 2.], [3., 1.], [1., 3.],
                  [0., -1.], [-1., 0.]])
y = (x[:, 0] > x[:, 1]).long()
loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
model = nn.Linear(2, 2)
nn.init.zeros_(model.weight)
nn.init.zeros_(model.bias)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

updates = 0
for epoch in range(1, 4):
    model.train()
    total = 0.0
    for inputs, labels in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), labels)
        loss.backward()
        optimizer.step()
        updates += 1
        total += loss.item() * len(labels)
    print(epoch, round(total / len(x), 4))

model.eval()
with torch.no_grad():
    unseen = torch.tensor([[4., 1.], [1., 4.]])
    predictions = model(unseen).argmax(dim=1)
print("Updates:", updates)
print("Predictions:", predictions.tolist())
```

The two batches have four and two examples. Three passes therefore make six updates. The printed means in one CPU run were 0.6769, 0.5655 and 0.4804. The held-out pairs gave classes `[1, 0]`.

If the count is three, check whether the optimizer step slipped outside the inner loop. If your predictions agree but your mean losses differ, check how you weight the two batches. Each of the six examples should count equally.

### Saving and loading

**9.1** Run the following from the `practice` folder after training the split example.

```bash
python 09_save_load/predict.py 2 5
```

The rule labels a pair as class 1 when its first value is larger. The reference model predicts class 0 for this pair.

**9.2** The call to `load_state_dict` fails on the weight tensor. The saved layer has shape `[2, 2]` for its weight. A layer with three input features requires `[2, 3]`. Its two bias entries still fit. Rebuild the original architecture before restoring its weights.

### Fashion-MNIST

**10.1** In the reference run, accuracy peaks at epoch 9 (88.35%), while validation loss reaches its minimum at epoch 10 (0.3216). Accuracy counts correct decisions. Cross-entropy changes even when the winning class stays the same, because the probability of the true class can still change. The training script selects by validation loss.

**10.2** The image starts at `[1, 28, 28]`. After adding a batch axis it becomes `[1, 1, 28, 28]`. The network turns it into `[1, 784]`, then `[1, 128]` and `[1, 10]`. The maximum along axis 1 gives a one-element vector. The call to `.item()` returns a Python integer.

There is a subtlety here. Without the extra axis, this particular grayscale example still runs. `Flatten` treats the one channel as a batch of one and produces the same shape `[1, 784]` by accident. Check `batch.ndim == 4` before the forward pass. Preserving the distinction matters as soon as you change the number of channels or introduce an image layer that uses them.

### Comparing learning rates

**10.3** I would expect a very small step to make slow progress in five epochs. I would also expect a sufficiently large step to overshoot a useful set of weights. I would therefore try the two middle rates before looking at the scores.

In `compare_rates.py` the same split is used four times. Each trial resets the seed to 336 before making the loaders and initializing a new model. Batch size, order, model, optimizer type and number of epochs stay fixed. A single twenty-epoch run would give each later rate weights already changed by its predecessors.

Our criterion is validation accuracy after five epochs. The full ZIP contains this CPU run in `reference/learning_rates.csv`.

| Learning rate | Epoch 1 | Epoch 5 | Epoch 5 loss |
|---|---|---|---|
| 0.001 | 59.02% | 67.70% | 0.9956 |
| 0.01 | 74.17% | 81.97% | 0.5159 |
| 0.1 | 82.77% | 85.80% | 0.3904 |
| 1.0 | 9.82% | 10.78% | 2.2879 |

![Validation accuracy for four independent training runs. Each point uses the same 6,000 validation images.](figures/learning-rates.png)

**My choice is 0.1 for this budget.** At epoch 5 it leads 0.01 by 3.83 percentage points. It also falls from 86.77% at epoch 4 to 85.80% at epoch 5. I would try 0.05 next and repeat the comparison over several seeds to see how often that lead holds.

**Look at the labels.** At rate 1.0, the classifier predicted Bag on 5,925 of 6,000 images and Sandal on the other 75. Uniform guessing would give roughly 600 predictions per class. Accuracy alone hid a strong preference for a single label.

## Appendix D | Credits and references

### The dataset and the figures

Han Xiao, Kashif Rasul and Roland Vollgraf (2017). [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747). arXiv:1708.07747.

[Zalando Research](https://github.com/zalandoresearch/fashion-mnist) provides the images, labels and archive checksums used in Chapter 10 and Appendix B. The cover recolors the first six training images. Figure 10.1 shows them in grayscale. Figure 10.3 pairs test images and their labels with predictions from the saved model.

The [MIT license](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) for Fashion-MNIST credits Zalando SE (2017). Both course archives include the full notice in `practice/FASHION-MNIST-LICENSE.txt`.

The training curves in Figure 10.2 and the learning-rate comparison in Figure C.1 come from runs of the supplied scripts. The full ZIP includes the measurements in `reference/history.csv` and `reference/learning_rates.csv`.

### Tutorials and further reading

Suraj Subramanian, Seth Juarez, Cassie Breviu, Dmitry Soshnikov and Ari Bornstein. [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), PyTorch Tutorials. This series guided the progression from tensors to training and saving a model. Each chapter links to its corresponding lesson.

[Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/), motivated these exercises. For the attention heads in Appendix A, see Ashish Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Section 3.2.2.

### Software and acknowledgments

Adam Paszke et al. (2019). [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703). NeurIPS. Chapter 10 also uses the [TorchVision](https://github.com/pytorch/vision) maintainers’ [FashionMNIST loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) and [ToTensor transform](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.ToTensor.html).

The figures use [NumPy](https://numpy.org/) and [Matplotlib](https://matplotlib.org/). See Charles R. Harris et al. (2020), [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2), and John D. Hunter (2007), [Matplotlib: A 2D Graphics Environment](https://doi.org/10.1109/MCSE.2007.55).

The exercises use [Python](https://docs.python.org/3/). The setup guide covers [VS Code](https://code.visualstudio.com/docs/python/python-tutorial) and [Google Colab](https://colab.research.google.com/). The [Jupyter](https://jupyter.org/) notebook displays figures with [IPython](https://ipython.org/). The PDF uses [LaTeX](https://www.latex-project.org/) and [Latin Modern](https://ctan.org/pkg/lm). The diagrams use [DejaVu](https://dejavu-fonts.github.io/) type.

Thank you, ChatGPT, for working through the PyTorch exercises with me and helping me write these lecture notes.

If I’ve missed anyone or overlooked a source, please let me know so I can give proper credit.
