# Week 16 mini project — MNIST from scratch

**Why this project:** it proves you understand the training loop, not just `.fit()`.

You will first build a tiny autograd engine (micrograd) by hand, then train a neural network on MNIST handwritten digits in PyTorch with a loop you write yourself. You will plot training against validation loss, add dropout, compare the two runs, and reach **97%+ test accuracy**.

**What the end result looks like:**

```text
(venv) D:\Data Science\09-deep-learning\practice\w16-mnist-pytorch>python evaluate.py --name mlp_dropout0.2
Loaded models\mlp_dropout0.2.pt
Test accuracy: 98.03%  (9803 / 10000 correct)
Saved results\test_predictions.png
```

plus `results/loss_curves.png`, a chart with four lines (train and validation loss, with and without dropout).

**Skills practised:** autograd and backpropagation, tensors, `Dataset`/`DataLoader`, `nn.Module`, a manual training loop, `train()`/`eval()` modes, overfitting diagnosis, dropout, saving and loading weights, matplotlib.

**Time estimate:** 6–9 hours (about 2.5 hours of that is the micrograd video).

Study guide for this week: [../../RESOURCES.md](../../RESOURCES.md).

---

## Setup

Open **cmd** (not PowerShell) and run:

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install torch torchvision matplotlib
```

This installs the CPU build of PyTorch, which is fine here: MNIST trains in a few minutes on a laptop CPU. If you want a record of versions, run `pip freeze > requirements.txt` inside the project folder after setup.

Check it worked:

```bat
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

You should see something like `2.5.1+cpu 0.20.1+cpu` (any 2.x is fine).

Create the folders:

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w16-mnist-pytorch"
mkdir data models results
```

Folder tree at the start:

```text
w16-mnist-pytorch/
├── README.md          (this file)
├── data/              MNIST downloads here (git-ignored)
├── models/            saved weights *.pt (git-ignored)
└── results/           plots and JSON histories (committed)
```

**Dataset.** You do not download MNIST by hand. In Step 2, `torchvision` downloads it (about 12 MB compressed, 4 files) into `data/MNIST/raw/` the first time you run the code. The repo's `.gitignore` ignores `data/` and `*.pt`, so the data and model files stay on your computer only. If you clone the repo on another machine, running Step 2 again re-downloads it.

---

## Step 1 — Watch Karpathy's micrograd video and build micrograd alongside

**What and why.** PyTorch's `loss.backward()` feels like magic until you build it yourself. Karpathy's first "Neural Networks: Zero to Hero" video (https://karpathy.ai/zero-to-hero.html) builds *micrograd*: a `Value` class that stores a number, remembers which operations created it, and walks backwards through them with the chain rule. Pause the video often and type the code yourself. The version below is what you should end up with (it matches the video's ideas, slightly trimmed). Compare yours with it at the end.

**File:** `micrograd.py`

```python
"""A tiny autograd engine, built while watching Karpathy's micrograd video."""
import math
import random


class Value:
    """A single number that remembers how it was made, so it can backpropagate."""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only number powers"
        out = Value(self.data**k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        # Topological order: visit every node after all nodes it depends on.
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    # Helpers so that 2 * v, v - 1, -v and v / 2 also work
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1


class Neuron:
    def __init__(self, n_in):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out):
        self.neurons = [Neuron(n_in) for _ in range(n_out)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, n_in, sizes):
        dims = [n_in] + sizes
        self.layers = [Layer(dims[i], dims[i + 1]) for i in range(len(sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


if __name__ == "__main__":
    # 1) Check one gradient by hand: d = a*b + c, so dd/da = b
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    d.backward()
    print("d =", d.data, "| da =", a.grad, "| db =", b.grad, "| dc =", c.grad)

    # 2) Train a tiny MLP on 4 points (Karpathy's example)
    random.seed(42)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    net = MLP(3, [4, 4, 1])
    for step in range(50):
        preds = [net(x) for x in xs]
        loss = sum((p - y) ** 2 for p, y in zip(preds, ys))
        for p in net.parameters():
            p.grad = 0.0
        loss.backward()
        for p in net.parameters():
            p.data -= 0.05 * p.grad
        if step % 10 == 0 or step == 49:
            print(f"step {step:2d} loss {loss.data:.4f}")
    print("predictions:", [round(net(x).data, 2) for x in xs], "targets:", ys)
```

**Run it:**

```bat
python micrograd.py
```

**You should see something like:**

```text
d = 4.0 | da = -3.0 | db = 2.0 | dc = 1.0
step  0 loss 5.2788
step 10 loss 0.3966
step 20 loss 0.1106
step 30 loss 0.0577
step 40 loss 0.0377
step 49 loss 0.0282
predictions: [0.95, -0.9, -0.93, 0.9] targets: [1.0, -1.0, -1.0, 1.0]
```

**Quick check.** `da = -3.0` because d = a·b + c, so ∂d/∂a = b = −3. Loss falls towards 0 and predictions approach the targets. Notice the three lines inside the loop: *reset gradients, backward, update*. They become `optimizer.zero_grad()`, `loss.backward()` and `optimizer.step()` in PyTorch.

---

## Step 2 — Load MNIST with torchvision

**What and why.** MNIST has 70,000 grayscale 28x28 images of digits 0–9: 60,000 for training and 10,000 for testing. You will split the 60,000 into **50,000 train** and **10,000 validation**. The validation set is for choosing settings (like dropout); the test set is touched only once at the end, so the final score is honest.

`transforms.ToTensor()` turns each image into a float tensor of shape `(1, 28, 28)` with values 0–1. `Normalize((0.1307,), (0.3081,))` subtracts the MNIST mean pixel value and divides by its standard deviation, which helps training.

**File:** `data.py`

```python
"""Load MNIST and build train / validation / test DataLoaders."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).parent / "data"
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])


def get_datasets():
    full_train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=TRANSFORM)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=TRANSFORM)
    generator = torch.Generator().manual_seed(42)  # same split every run
    train, val = random_split(full_train, [50_000, 10_000], generator=generator)
    return train, val, test


def get_loaders(batch_size=128):
    train, val, test = get_datasets()
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=1000)
    test_loader = DataLoader(test, batch_size=1000)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_loaders()
    print("train / val / test sizes:",
          len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    images, labels = next(iter(train_loader))
    print("batch images:", images.shape, images.dtype)
    print("batch labels:", labels.shape, labels[:10].tolist())
    print(f"pixel mean {images.mean():.3f}, std {images.std():.3f}")
```

**Run it:**

```bat
python data.py
```

**You should see something like** (the first run also prints download progress bars):

```text
train / val / test sizes: 50000 10000 10000
batch images: torch.Size([128, 1, 28, 28]) torch.float32
batch labels: torch.Size([128]) [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
pixel mean 0.004, std 1.002
```

**Quick check.** `data\MNIST\raw\` now contains the MNIST files. The mean is close to 0 and the std close to 1, so normalisation worked. Your label list will differ because of shuffling.

---

## Step 3 — Write an MLP and a manual training loop

**What and why.** An MLP (multi-layer perceptron) is a stack of fully connected layers. You flatten each 28x28 image into 784 numbers, pass them through two hidden layers with ReLU, and output 10 *logits* (raw scores, one per digit). `nn.CrossEntropyLoss` applies softmax internally, so do **not** add softmax to the model.

The training script runs the loop from the study guide: for each batch, forward, loss, `zero_grad`, `backward`, `step`; after each epoch, evaluate on the validation set in `eval()` mode under `torch.no_grad()`. It saves the weights and a JSON history so Step 4 can plot it. The `--dropout` option is used in Step 4; for now it defaults to 0.

**File:** `model.py`

```python
"""The MLP used for MNIST."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                 # (N, 1, 28, 28) -> (N, 784)
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),           # logits for digits 0-9
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    import torch
    model = MLP()
    print(model)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("output shape:", model(torch.randn(4, 1, 28, 28)).shape)
```

**File:** `train.py`

```python
"""Train the MNIST MLP with a hand-written training loop."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from data import get_loaders
from model import MLP

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def evaluate(model, loader, loss_fn, device):
    """Return (average loss, accuracy) on a DataLoader."""
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss, count = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)               # 1. forward
        loss = loss_fn(logits, labels)       # 2. loss
        optimizer.zero_grad()                # 3. clear old gradients
        loss.backward()                      # 4. backpropagation
        optimizer.step()                     # 5. update weights
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"mlp_dropout{args.dropout}"
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, _ = get_loaders(args.batch_size)
    model = MLP(dropout=args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    print(f"Training {name} on {device} for {args.epochs} epochs")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        saved = ""
        if val_loss < best_val_loss:          # keep the best epoch, not the last one
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")
            saved = "  <- saved best"
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"| val acc {val_acc:.2%} | {time.time() - start:.1f}s{saved}")

    out = RESULTS_DIR / f"history_{name}.json"
    out.write_text(json.dumps(history, indent=2))
    print(f"Best val loss {best_val_loss:.4f}. History saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python model.py
python train.py
```

**You should see something like:**

```text
MLP(
  (net): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=784, out_features=256, bias=True)
    ...
  )
)
parameters: 235146
output shape: torch.Size([4, 10])

Training mlp_dropout0.0 on cpu for 15 epochs
epoch  1 | train loss 0.2701 | val loss 0.1349 | val acc 95.96% | 9.8s  <- saved best
epoch  2 | train loss 0.1046 | val loss 0.1041 | val acc 96.86% | 9.5s  <- saved best
epoch  3 | train loss 0.0688 | val loss 0.0896 | val acc 97.31% | 9.6s  <- saved best
...
epoch  8 | train loss 0.0170 | val loss 0.0921 | val acc 97.79% | 9.7s
...
epoch 15 | train loss 0.0085 | val loss 0.1164 | val acc 97.81% | 9.6s
Best val loss 0.0868. History saved to results\history_mlp_dropout0.0.json
```

**Quick check.** Training loss keeps falling, but validation loss bottoms out after a few epochs and then *rises*. That is overfitting, and it is exactly what Step 4 fixes. `models\mlp_dropout0.0.pt` exists.

---

## Step 4 — Plot train vs validation loss; add dropout and compare

**What and why.** A loss plot is the main diagnostic tool in deep learning. The gap between the train and validation curves shows overfitting. *Dropout* randomly zeroes 20% of hidden activations during training, so the network cannot rely on any single neuron. It should keep validation loss lower and flatter.

**Run training again with dropout:**

```bat
python train.py --dropout 0.2
```

**You should see something like:**

```text
Training mlp_dropout0.2 on cpu for 15 epochs
epoch  1 | train loss 0.3489 | val loss 0.1452 | val acc 95.62% | 10.1s  <- saved best
...
epoch 12 | train loss 0.0398 | val loss 0.0734 | val acc 98.02% | 10.0s  <- saved best
...
epoch 15 | train loss 0.0352 | val loss 0.0761 | val acc 98.05% | 10.0s
Best val loss 0.0734. History saved to results\history_mlp_dropout0.2.json
```

Training loss is *higher* with dropout (the network is handicapped during training), but validation loss is *lower*. That is the point.

**File:** `plot_losses.py`

```python
"""Plot train vs validation loss for every run in results/."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent / "results"


def main():
    histories = sorted(RESULTS_DIR.glob("history_*.json"))
    if not histories:
        raise SystemExit("No history files found. Run train.py first.")

    fig, ax = plt.subplots(figsize=(8, 5))
    for path in histories:
        name = path.stem.replace("history_", "")
        h = json.loads(path.read_text())
        epochs = range(1, len(h["train_loss"]) + 1)
        line, = ax.plot(epochs, h["train_loss"], linestyle="--", label=f"{name} train")
        ax.plot(epochs, h["val_loss"], color=line.get_color(), label=f"{name} val")
        best = min(range(len(h["val_loss"])), key=h["val_loss"].__getitem__)
        print(f"{name:16s} best epoch {best + 1:2d} | val loss {h['val_loss'][best]:.4f} "
              f"| val acc {h['val_acc'][best]:.2%}")

    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("MNIST MLP: train (dashed) vs validation (solid)")
    ax.legend()
    ax.grid(alpha=0.3)
    out = RESULTS_DIR / "loss_curves.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python plot_losses.py
```

**You should see something like:**

```text
mlp_dropout0.0   best epoch  4 | val loss 0.0868 | val acc 97.52%
mlp_dropout0.2   best epoch 12 | val loss 0.0734 | val acc 98.02%
Saved loss_curves.png
```

Open `results\loss_curves.png`. Without dropout, the solid validation line turns upward while the dashed training line keeps falling. With dropout, the two lines stay closer together.

**Quick check.** Write two sentences in your `notes.md` describing what you see in the plot. This is the kind of explanation interviewers ask for.

---

## Step 5 — Reach 97%+ accuracy and push

**What and why.** Now (and only now) you touch the test set, with the model that had the best validation loss. If it scores 97% or more, you are done. If not, see the tips below the script.

**File:** `evaluate.py`

```python
"""Evaluate a saved model on the MNIST test set and plot sample predictions."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from data import MNIST_MEAN, MNIST_STD, get_loaders
from model import MLP

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="mlp_dropout0.2")
    args = parser.parse_args()

    weights_path = ROOT / "models" / f"{args.name}.pt"
    model = MLP()  # dropout value does not matter in eval mode
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    print(f"Loaded {weights_path.relative_to(ROOT)}")

    _, _, test_loader = get_loaders()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)
    print(f"Test accuracy: {correct / total:.2%}  ({correct} / {total} correct)")

    # Show 12 test images with predicted (and true) labels; wrong ones in red
    images, labels = next(iter(test_loader))
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    fig, axes = plt.subplots(2, 6, figsize=(10, 4))
    for ax, img, pred, true in zip(axes.flat, images, preds, labels):
        ax.imshow(img.squeeze() * MNIST_STD + MNIST_MEAN, cmap="gray")
        ax.set_title(f"pred {pred.item()} (true {true.item()})",
                     color="green" if pred == true else "red", fontsize=9)
        ax.axis("off")
    out = ROOT / "results" / "test_predictions.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
```

**Run it:**

```bat
python evaluate.py --name mlp_dropout0.2
python evaluate.py --name mlp_dropout0.0
```

**You should see something like:**

```text
Loaded models\mlp_dropout0.2.pt
Test accuracy: 98.03%  (9803 / 10000 correct)
Saved results\test_predictions.png
Loaded models\mlp_dropout0.0.pt
Test accuracy: 97.61%  (9761 / 10000 correct)
Saved results\test_predictions.png
```

**If you are below 97%:** check that you used `model.eval()`, that normalisation matches between training and evaluation (both use `TRANSFORM` from `data.py`), and try `--epochs 20` or `--lr 5e-4`.

**Quick check.** Both runs are above 97%; the dropout run is usually a little higher. Write the final numbers in your project notes.

Now write a short project summary at the top of a new file `RESULTS.md` (your own words): the architecture, the two test accuracies, and the loss plot (`![loss curves](results/loss_curves.png)`). Then push (next section).

---

## Run the whole thing

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w16-mnist-pytorch"
"D:\Data Science\venv\Scripts\activate"
python micrograd.py
python data.py
python train.py
python train.py --dropout 0.2
python plot_losses.py
python evaluate.py --name mlp_dropout0.2
```

Final folder tree:

```text
w16-mnist-pytorch/
├── README.md
├── RESULTS.md                    your summary
├── micrograd.py                  Step 1
├── data.py                       Step 2
├── model.py                      Step 3
├── train.py                      Step 3
├── plot_losses.py                Step 4
├── evaluate.py                   Step 5
├── data/MNIST/raw/...            git-ignored
├── models/
│   ├── mlp_dropout0.0.pt         git-ignored
│   └── mlp_dropout0.2.pt         git-ignored
└── results/
    ├── history_mlp_dropout0.0.json
    ├── history_mlp_dropout0.2.json
    ├── loss_curves.png
    └── test_predictions.png
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 09-deep-learning/practice/w16-mnist-pytorch
git commit -m "Week 16: MNIST MLP from scratch with micrograd, dropout comparison, 98% test accuracy"
git push
```

`git status` should **not** list anything under `data/` or any `.pt` file. If it does, check `.gitignore` before committing. Or use GitHub Desktop: tick the files, write the same message, **Commit to main**, then **Push origin**.

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| `'python' is not recognized` / packages missing | venv not active | `cd /d "D:\Data Science"` then `venv\Scripts\activate`; prompt shows `(venv)` |
| `ModuleNotFoundError: No module named 'data'` | Running from another folder | `cd` into `w16-mnist-pytorch` first; the scripts import each other |
| `URLError` / `HTTP Error 503` while downloading MNIST | Mirror down or office proxy | Retry later or on a home network; torchvision tries several mirrors |
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x784 and 256x10)` | Layer sizes do not chain | Each `Linear(in, out)`'s `out` must equal the next layer's `in` |
| `Expected all tensors to be on the same device` | Model on GPU, batch on CPU | `images, labels = images.to(device), labels.to(device)` |
| Accuracy stuck around 10% | Forgot `optimizer.step()` / `zero_grad()`, or lr far too high | Check the five loop lines; try lr `1e-3` |
| `Error(s) in loading state_dict ... Unexpected key(s)` | Model definition changed after saving | Retrain, or load into the same `MLP` class that saved it |
| `PermissionError` saving PNG | Image open in another program | Close the image viewer and rerun |
| Very slow first epoch on Windows | Antivirus scanning the data folder | Normal once; later epochs are faster |

---

## Stretch goals

1. Replace the MLP with a small CNN (two `Conv2d` + `MaxPool2d` blocks) and reach 99%+.
2. Add `nn.BatchNorm1d` after each hidden `Linear` and compare curves with dropout.
3. Add early stopping (patience 3) to `train.py` so it stops when validation loss stops improving.
4. Train on Fashion-MNIST (`datasets.FashionMNIST`, same code) and compare the difficulty.
5. Rewrite the model and training in Keras (as in the course) and compare code length and accuracy.

---

## What to write in the project README / resume

- Built a scalar autograd engine (micrograd) from scratch to implement backpropagation, then trained a PyTorch MLP on MNIST with a hand-written training loop, reaching **98.0% test accuracy**.
- Diagnosed overfitting from train/validation loss curves and reduced validation loss by about 15% with dropout and best-checkpoint selection.
- Kept a clean train/validation/test split (50k/10k/10k) so the reported test score is untouched by tuning.

(Replace the numbers with your own results.)
