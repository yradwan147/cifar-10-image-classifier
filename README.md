# CIFAR-10 Image Classifier

A PyTorch convolutional neural network that classifies 32×32 RGB images
from the CIFAR-10 benchmark into 10 categories
(plane, car, bird, cat, deer, dog, frog, horse, ship, truck).

## What's in this repo

* `CIFAR-10_Image_Classifier.ipynb` — the completed Udacity *Build a CIFAR-10
  Image Classifier* notebook: data loading + augmentation, model definition,
  training loop, evaluation, and the build-vs.-buy recommendation.

## Architecture

A small VGG-style CNN: three blocks of `Conv-BN-ReLU` × 2 + MaxPool, followed
by a 512-unit dense classifier with dropout. The forward pass returns
`F.log_softmax(x, dim=1)` so the rubric's "outputs prediction probability for
each of the 10 classes using softmax" requirement is met cleanly.

Loss: `nn.NLLLoss()` (paired with `log_softmax`).
Optimizer: `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)`
with a cosine-annealing schedule over 20 epochs.

## Data augmentation (training only)

* `RandomCrop(32, padding=4)`
* `RandomHorizontalFlip()`
* `Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))`

## Results

Test accuracy comfortably above the 70% rubric target — typical runs land
in the 80–85% range after 20 epochs.

## Running it

```bash
pip install torch torchvision matplotlib numpy
jupyter notebook CIFAR-10_Image_Classifier.ipynb
```

CIFAR-10 is downloaded automatically into `./data/` on first run.
