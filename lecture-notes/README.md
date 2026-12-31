# PyTorch from Tensors to Inference — Lecture Notes

[Read the PDF](PyTorch-Basic-lecturenote.pdf) · [Browse the notes](Lecture-Notes.md) · [Download the full course](PyTorch-Basic-lecturenote.zip) · [Open the notebook](Start-Here.ipynb)

The 10 chapters cover tensors, training, and inference. The 22 exercises include writing a training loop from scratch and comparing four learning rates on Fashion-MNIST. Worked answers are in Appendix C.

## Getting started

- **Local Python** — Extract the course ZIP, open its `practice` folder in VS Code, and follow pages ii and iii of the PDF.
- **Google Colab** — Upload [Start-Here.ipynb](Start-Here.ipynb) to [Colab](https://colab.research.google.com/). Choose the original course ZIP when the first cell asks for it. See page iv.
- **From a clone** — Run the book's commands from [the practice folder for these lecture notes](practice/). Chapter 10 downloads Fashion-MNIST on first use.

The [reference folder](reference/) contains the measurements for the training curves and learning-rate exercise. The full ZIP also includes the reference model weights and all four compressed Fashion-MNIST files.

## Credits and references

The exercises follow the topics in PyTorch’s [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html). [Han Xiao, Kashif Rasul and Roland Vollgraf (2017)](https://arxiv.org/abs/1708.07747) created [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) at Zalando Research. Its images appear on the cover and in Chapter 10. The training curves and learning-rate results come from the included practice programs.

See [Appendix D](Lecture-Notes.md#appendix-d--credits-and-references) for full citations, software credits and acknowledgments. The [Fashion-MNIST license](practice/FASHION-MNIST-LICENSE.txt) accompanies the data and figures.
