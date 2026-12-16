# Part 9 — Deep learning with PyTorch: study guide

Deep learning means training neural networks: stacks of simple maths layers that learn patterns from raw data such as pixels, sound and text. Almost every modern AI product (image search, speech-to-text, ChatGPT-style models) runs on it.

Employers care because ML engineer and GenAI engineer roles expect you to read, train, debug and fine-tune neural networks. Most of the industry and almost all research code uses **PyTorch**, so that is what this guide teaches. The Udemy course uses **TensorFlow/Keras**; each section shows the short Keras equivalent so you can follow the course videos too.

---

## Where it fits

| Plan week | Title | Mini project |
| --- | --- | --- |
| Week 16 | Neural networks in PyTorch | [MNIST from scratch](practice/w16-mnist-pytorch/README.md) |
| Week 17 | CNNs, RNNs and transfer learning | [Image classifier app](practice/w17-image-classifier-app/README.md) |

- **Course part:** Part 9 — Deep learning (course uses TensorFlow; you also learn PyTorch).
- **Comes before:** Part 8 NLP (week 18 trains an LSTM) and Part 10 Transformers (week 19 fine-tunes DistilBERT). Both reuse the training loop you learn here.
- **Install (once, CPU build is fine for week 16):**

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install torch torchvision matplotlib
```

If you have an NVIDIA GPU, get the exact install command from the selector on the PyTorch homepage (https://pytorch.org/). Otherwise use Google Colab or Kaggle for GPU work (see "GPU basics" below).

---

## Concepts

### 1. Perceptron, layers, weights and biases

**Plain English.** A *neuron* (perceptron) takes some numbers in, multiplies each by a *weight*, adds them up, adds a *bias*, and passes the result through an *activation function*. A *layer* is many neurons side by side. A *network* is layers stacked one after another. "Learning" means finding good values for all the weights and biases.

**Analogy.** A neuron is a judge scoring a dish. Each weight says how much the judge cares about salt, spice and presentation. The bias is the judge's mood before tasting anything.

Formula for one layer: `output = activation(X @ W + b)`.

```python
import torch

x = torch.tensor([[1.0, 2.0, 3.0]])        # 1 sample, 3 features
W = torch.tensor([[0.2], [0.5], [-0.1]])   # 3 inputs -> 1 neuron
b = torch.tensor([0.1])
z = x @ W + b
print(z)               # tensor([[0.9000]])
print(torch.relu(z))   # tensor([[0.9000]])

# The same thing as a PyTorch layer (weights start random)
layer = torch.nn.Linear(in_features=3, out_features=4)
print(layer.weight.shape, layer.bias.shape)  # torch.Size([4, 3]) torch.Size([4])
print(layer(x).shape)                        # torch.Size([1, 4])
```

**Parameter count.** `Linear(784, 128)` has `784*128 + 128 = 100,480` parameters. Count them with:

```python
model = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
print(sum(p.numel() for p in model.parameters()))  # 101770
```

**Keras equivalent:** `keras.layers.Dense(128, activation="relu")`. Keras infers the input size; PyTorch asks you for it.

**Common mistakes**
- Mixing up shapes. `nn.Linear(in, out)` expects the *last* dimension of the input to equal `in`.
- Thinking a deeper network is always better. More layers means more data and more training time needed.

### 2. Forward pass and backpropagation

**Plain English.**
- **Forward pass:** push inputs through the network to get a prediction, then compare it with the truth to get a *loss* (a single number for "how wrong").
- **Backpropagation:** use the chain rule from calculus to work out, for every weight, how much the loss would change if that weight moved a tiny bit. That number is the *gradient*.
- **Gradient descent:** nudge every weight a small step in the direction that lowers the loss. The step size is the *learning rate*.

**Analogy.** You are blindfolded on a hill and want to reach the valley. You feel the slope under your feet (gradient) and take a small step downhill (learning rate). Repeat thousands of times.

```python
import torch

w = torch.tensor(3.0, requires_grad=True)
for step in range(3):
    loss = (w - 1.0) ** 2          # minimum is at w = 1
    loss.backward()                # computes d(loss)/dw = 2*(w-1)
    with torch.no_grad():
        w -= 0.25 * w.grad         # gradient descent step
    print(step, round(loss.item(), 3), round(w.item(), 3))
    w.grad.zero_()
# 0 4.0 2.0
# 1 1.0 1.5
# 2 0.25 1.25
```

Andrej Karpathy's micrograd video (week 16, step 1) builds exactly this engine by hand in about 100 lines of Python.

**Common mistakes**
- Forgetting `grad.zero_()` / `optimizer.zero_grad()`. PyTorch *adds* gradients by default, so old gradients pile up.
- Learning rate too large (loss jumps around or becomes `nan`) or too small (loss barely moves).

### 3. Activations: ReLU, sigmoid, softmax

**Why we need them.** Without an activation, stacking linear layers is still just one linear function. Activations add *non-linearity*, so the network can learn curves.

| Activation | Formula | Output range | Use it |
| --- | --- | --- | --- |
| ReLU | `max(0, x)` | 0 to infinity | Hidden layers (default choice) |
| Sigmoid | `1 / (1 + e^-x)` | 0 to 1 | Binary output (probability of "yes") |
| Softmax | `e^xi / sum(e^xj)` | 0 to 1, sums to 1 | Multi-class output (probabilities over classes) |
| Tanh | `(e^x - e^-x)/(e^x + e^-x)` | -1 to 1 | Inside RNN/LSTM cells |

```python
import torch
z = torch.tensor([-2.0, 0.0, 3.0])
print(torch.relu(z))              # tensor([0., 0., 3.])
print(torch.sigmoid(z))           # tensor([0.1192, 0.5000, 0.9526])
print(torch.softmax(z, dim=0))    # tensor([0.0064, 0.0471, 0.9465])
```

**Common mistakes**
- Adding `softmax` before `nn.CrossEntropyLoss`. That loss already applies softmax internally, so your model should output raw scores (*logits*).
- Using sigmoid in deep hidden layers. Gradients become tiny (the *vanishing gradient* problem); use ReLU.

### 4. Loss functions and optimizers (SGD, Adam)

**Loss function** = how wrong the model is. **Optimizer** = the rule that updates weights using gradients.

| Task | PyTorch loss | Model output | Keras loss |
| --- | --- | --- | --- |
| Regression | `nn.MSELoss()` | one number | `"mse"` |
| Binary classification | `nn.BCEWithLogitsLoss()` | one logit | `"binary_crossentropy"` |
| Multi-class | `nn.CrossEntropyLoss()` | one logit per class | `"sparse_categorical_crossentropy"` |

| Optimizer | Idea | Typical learning rate |
| --- | --- | --- |
| SGD | step = lr * gradient | 0.01–0.1 (often with `momentum=0.9`) |
| Adam | SGD plus momentum plus a per-weight adaptive step size | 0.001 (1e-3); 2e-5 to 5e-5 for fine-tuning transformers |
| AdamW | Adam with correct weight decay | Default for transformers |

```python
import torch
from torch import nn

logits = torch.tensor([[2.0, 0.5, -1.0]])   # model scores for 3 classes
target = torch.tensor([0])                  # true class index
print(nn.CrossEntropyLoss()(logits, target))  # tensor(0.2413)

model = nn.Linear(3, 3)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
```

**Common mistakes**
- Passing one-hot targets to `CrossEntropyLoss`. It wants class indices (`torch.long`), shape `(batch,)`.
- Comparing loss values across different loss functions. Only compare loss with the same loss function.

### 5. The training loop (the most important picture in this part)

Every PyTorch project, from MNIST to fine-tuning an LLM, runs this loop. Hugging Face `Trainer` and Keras `.fit()` just hide it.

```mermaid
flowchart TD
    A["Dataset and DataLoader<br/>(batches of X, y)"] --> B["Forward pass<br/>logits = model(X)"]
    B --> C["Loss<br/>loss = loss_fn(logits, y)"]
    C --> D["optimizer.zero_grad()"]
    D --> E["Backward pass<br/>loss.backward()"]
    E --> F["Update weights<br/>optimizer.step()"]
    F --> G{"More batches<br/>in this epoch?"}
    G -- yes --> A
    G -- no --> H["Validate<br/>model.eval() + torch.no_grad()"]
    H --> I{"Validation loss<br/>still improving?"}
    I -- yes --> J["Save best weights<br/>start next epoch"]
    J --> A
    I -- "no, for N epochs" --> K["Early stop<br/>load best weights, test once"]
```

And the shape of a simple network (an MLP, multi-layer perceptron) for MNIST digits:

```mermaid
flowchart LR
    IN["Input image<br/>28 x 28 = 784 pixels"] --> FL["Flatten"]
    FL --> H1["Linear 784 to 128<br/>+ ReLU + Dropout"]
    H1 --> H2["Linear 128 to 64<br/>+ ReLU"]
    H2 --> OUT["Linear 64 to 10<br/>logits, one per digit"]
    OUT --> SM["Softmax<br/>(inside CrossEntropyLoss)"]
```

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(512, 20)
y = (X[:, 0] + X[:, 1] > 0).long()          # a simple rule to learn
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 2))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)

for epoch in range(5):
    model.train()
    total = 0.0
    for xb, yb in loader:
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    print(f"epoch {epoch} loss {total / len(X):.3f}")
# You should see something like (exact numbers vary by machine):
# epoch 0 loss 0.55
# epoch 1 loss 0.26
# ...
# epoch 4 loss 0.09
```

**Keras equivalent of the whole loop:**

```python
from tensorflow import keras
model = keras.Sequential([keras.Input(shape=(20,)),
                          keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(2)])
model.compile(optimizer=keras.optimizers.Adam(1e-2),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
model.fit(X_np, y_np, batch_size=64, epochs=5, validation_split=0.2)
```

**Vocabulary.** *Batch* = a small group of samples processed together. *Epoch* = one full pass over the training set. *Iteration/step* = one batch update.

**Common mistakes**
- Forgetting `model.train()` / `model.eval()`. Dropout and batch norm behave differently in each mode.
- Running validation without `torch.no_grad()`. It wastes memory and time.
- Using `loss` (a tensor) instead of `loss.item()` when summing, which keeps the whole graph in memory.

### 6. Overfitting fixes: dropout, batch norm, early stopping

**Overfitting** = training loss keeps going down but validation loss starts going up. The model memorises instead of generalising.

| Fix | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| Dropout | Randomly switches off a fraction of neurons in training, so no single neuron is relied on | `nn.Dropout(0.3)` | `layers.Dropout(0.3)` |
| Batch norm | Re-centres and re-scales each layer's outputs per batch; trains faster and more stably | `nn.BatchNorm1d(128)` / `nn.BatchNorm2d(c)` | `layers.BatchNormalization()` |
| Early stopping | Stop when validation loss has not improved for N epochs; keep the best weights | Write it yourself (see below) | `callbacks.EarlyStopping(patience=3, restore_best_weights=True)` |
| Weight decay | Penalises large weights (L2) | `AdamW(..., weight_decay=0.01)` | `kernel_regularizer` |
| More data / augmentation | Makes memorising harder | `torchvision.transforms.v2` | `layers.RandomFlip` |

**Analogy.** Dropout is like a football team that trains with random players sitting out, so everyone learns to play every position.

```python
import torch
from torch import nn
drop = nn.Dropout(p=0.5)
x = torch.ones(8)
drop.train(); print(drop(x))   # e.g. tensor([2., 0., 2., 2., 0., 0., 2., 2.])  (survivors scaled by 1/(1-p))
drop.eval();  print(drop(x))   # tensor([1., 1., 1., 1., 1., 1., 1., 1.])

# Minimal early stopping
best, patience, bad = float("inf"), 3, 0
for epoch, val_loss in enumerate([0.50, 0.40, 0.38, 0.39, 0.41, 0.42]):
    if val_loss < best:
        best, bad = val_loss, 0     # here you would torch.save(model.state_dict(), "best.pt")
    else:
        bad += 1
        if bad >= patience:
            print("stop at epoch", epoch); break
# stop at epoch 5
```

**Common mistakes**
- Using dropout and then evaluating in `train()` mode, which makes validation scores random and low.
- Choosing the epoch count by looking at the *test* set. Use validation data; test once at the end.

### 7. PyTorch tensors, autograd and the training loop

**Tensor** = PyTorch's array, like a NumPy array that can live on a GPU and track gradients. **Autograd** = PyTorch's automatic backpropagation: it records operations on tensors with `requires_grad=True` and computes gradients when you call `.backward()`.

```python
import torch, numpy as np

t = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
print(t.shape, t.dtype)          # torch.Size([2, 2]) torch.float32
print(t.mean(), t.sum(dim=0))    # tensor(2.5000) tensor([4., 6.])
print(t.reshape(4))              # tensor([1., 2., 3., 4.])
print(torch.from_numpy(np.arange(3)))   # tensor([0, 1, 2])
print(t.numpy())                 # back to NumPy (CPU tensors only)

device = "cuda" if torch.cuda.is_available() else "cpu"
t = t.to(device)
print(device)                    # cpu  (cuda on a Colab GPU)

a = torch.tensor(2.0, requires_grad=True)
b = a ** 3 + 4 * a
b.backward()
print(a.grad)                    # tensor(16.)   because 3a^2 + 4 = 16
```

**Dataset and DataLoader.** A `Dataset` returns one `(x, y)` pair by index. A `DataLoader` batches, shuffles and loads them.

```python
from torch.utils.data import Dataset, DataLoader
class Squares(Dataset):
    def __len__(self): return 10
    def __getitem__(self, i): return torch.tensor([float(i)]), torch.tensor([float(i * i)])
xb, yb = next(iter(DataLoader(Squares(), batch_size=4)))
print(xb.shape, yb.T)            # torch.Size([4, 1]) tensor([[0., 1., 4., 9.]])
```

**Saving and loading.**

```python
torch.save(model.state_dict(), "model.pt")          # weights only (recommended)
model.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=True))
```

`*.pt` files are git-ignored in this repo, so models stay on your machine.

**Common mistakes**
- `RuntimeError: Expected all tensors to be on the same device`. Move both the model and each batch to `device`.
- `mat1 and mat2 shapes cannot be multiplied`. Print `x.shape` before the failing layer.
- Integer tensors where floats are needed (`torch.tensor([1, 2])` is `int64`).

### 8. Convolutions, pooling, feature maps (week 17)

**Plain English.** A *convolution* slides a small grid of weights (a *kernel* or *filter*, often 3x3) across an image and computes a weighted sum at each position. Each filter learns to detect one pattern (an edge, a corner, a texture). The output grid is a *feature map*. *Pooling* (e.g. 2x2 max pooling) shrinks the map by keeping the strongest value in each block, which makes the network cheaper and less sensitive to exact position.

**Analogy.** A filter is a small magnifying glass looking for one specific shape as you sweep it over a photo.

Why not an MLP on images? A 224x224 colour image has 150,528 inputs. A CNN reuses the same small filter everywhere (*weight sharing*), so it needs far fewer parameters and understands that a cat in the corner is still a cat.

```python
import torch
from torch import nn
img = torch.randn(1, 3, 32, 32)          # (batch, channels, height, width)
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
pool = nn.MaxPool2d(2)
fmap = conv(img)
print(fmap.shape)                         # torch.Size([1, 16, 32, 32])
print(pool(torch.relu(fmap)).shape)       # torch.Size([1, 16, 16, 16])
```

Output size formula: `out = (in + 2*padding - kernel) / stride + 1`.

**Keras:** `layers.Conv2D(16, 3, padding="same")`, `layers.MaxPooling2D(2)`. Note Keras uses channels-last `(batch, H, W, C)`; PyTorch uses channels-first `(batch, C, H, W)`.

**Common mistakes**
- Wrong channel order when converting images (PIL/NumPy give H, W, C). `transforms.ToTensor()` fixes it.
- Forgetting to recompute the flatten size after changing conv layers. Use `nn.AdaptiveAvgPool2d(1)` or `nn.LazyLinear` to avoid hand-counting.

### 9. Classic CNNs: LeNet to ResNet

| Model | Year | Key idea |
| --- | --- | --- |
| LeNet-5 | 1998 | Conv, pool, conv, pool, dense. Read digits on cheques. |
| AlexNet | 2012 | Bigger, ReLU, dropout, trained on GPUs. Won ImageNet and started the deep learning boom. |
| VGG | 2014 | Only 3x3 convolutions, very deep and uniform. |
| GoogLeNet / Inception | 2014 | Parallel filters of different sizes. |
| ResNet | 2015 | *Skip connections*: each block outputs `x + F(x)`, so gradients flow through 50–150 layers. |
| EfficientNet, ConvNeXt | 2019+ | Tuned scaling and modern design. |

**Analogy for ResNet.** A skip connection is an express lift: information can bypass floors it does not need, so very tall buildings still work.

```python
from torchvision import models
m = models.resnet18(weights=None)
print(m.fc)                                          # Linear(in_features=512, out_features=1000, bias=True)
print(sum(p.numel() for p in m.parameters()) / 1e6)  # about 11.7 (million parameters)
```

### 10. Transfer learning and fine-tuning

**Plain English.** Instead of training from random weights, start from a model pretrained on a huge dataset (ImageNet, 1.2 million images). Its early layers already detect edges and textures. Replace only the last layer (the *head*) with one for your classes.

- **Feature extraction:** freeze the backbone, train only the new head. Fast, works with little data.
- **Fine-tuning:** also unfreeze some or all backbone layers with a small learning rate. Usually more accurate.

**Analogy.** Hiring an experienced chef and teaching them your restaurant's five dishes, instead of training someone who has never cooked.

```python
import torch
from torch import nn
from torchvision import models

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)       # downloads about 45 MB the first time
for p in model.parameters():
    p.requires_grad = False                    # freeze backbone
model.fc = nn.Linear(model.fc.in_features, 5)  # new head for 5 classes (trainable)
preprocess = weights.transforms()              # the exact resize/normalise used in pretraining
print(sum(p.numel() for p in model.parameters() if p.requires_grad))  # 2565
```

**Keras:** `keras.applications.ResNet50(include_top=False, weights="imagenet")`, set `base.trainable = False`, add a `Dense` head.

**Common mistakes**
- Not using the pretrained model's normalisation (`weights.transforms()`), which hurts accuracy badly.
- A high learning rate when unfreezing, which destroys the pretrained features. Use about 1e-4 or lower.

### 11. Data augmentation

**Plain English.** Make random but realistic changes to training images each epoch (flip, crop, rotate, colour jitter) so the model sees more variety. Apply it to **training data only**; validation and test images get only resize and normalise.

```python
from torchvision.transforms import v2
import torch
train_tf = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.7, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

**Common mistakes**
- Augmenting validation data, which makes scores noisy and not comparable.
- Augmentations that change the label (flipping a "6" can make a "9"; never flip digits or text).

### 12. RNN, LSTM and GRU for sequences

**Plain English.** A *recurrent neural network* (RNN) reads a sequence one step at a time (one word, one day) and keeps a *hidden state*, a running memory of what it has seen. Plain RNNs forget long-range information because gradients vanish over many steps. An **LSTM** (long short-term memory) adds *gates* that decide what to keep, forget and output. A **GRU** is a simpler LSTM with two gates; similar accuracy, faster.

**Analogy.** Reading a novel with a notebook. The LSTM gates decide which notes to cross out, which to add and which to look at right now.

```python
import torch
from torch import nn
lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
x = torch.randn(4, 10, 8)           # 4 sequences, 10 time steps, 8 features each
out, (h, c) = lstm(x)
print(out.shape, h.shape)           # torch.Size([4, 10, 16]) torch.Size([1, 4, 16])
```

Use `h[-1]` (the last hidden state) as a summary of the whole sequence for classification. Week 18 does this for movie reviews.

**Keras:** `layers.LSTM(16)`; `layers.Bidirectional(layers.LSTM(16))`.

**Where they stand today.** Transformers (Part 10) replaced RNNs for most text tasks because they process all positions in parallel and handle long context better. LSTMs still appear in time series, small on-device models, and interviews.

**Common mistakes**
- Forgetting `batch_first=True`; the default shape is `(seq, batch, features)`.
- Padding sequences with zeros and not telling the model. Use `pack_padded_sequence` or at least pad consistently.

### 13. GPU basics: Colab and Kaggle notebooks

**Why.** Training is mostly matrix multiplication, which GPUs do in parallel. Fine-tuning ResNet-18 can take 1 hour on a laptop CPU and 3 minutes on a GPU.

**Google Colab (free tier)**
1. Go to https://colab.research.google.com and sign in with a Google account.
2. **File > New notebook** (or **File > Upload notebook**).
3. **Runtime > Change runtime type > Hardware accelerator: T4 GPU > Save.**
4. Check: run `!nvidia-smi` and `import torch; print(torch.cuda.is_available())` which should print `True`.
5. Files in `/content` disappear when the session ends. Save outputs to Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) or download them (`from google.colab import files; files.download("model.pt")`).

**Kaggle notebooks**
1. https://www.kaggle.com > **Create > New Notebook**.
2. Right panel **Session options > Accelerator > GPU T4 x2** (phone verification required once).
3. Turn on **Internet** in the same panel if you need `pip install` or downloads.
4. Kaggle gives a weekly GPU quota (about 30 hours). Outputs saved to `/kaggle/working` are kept when you **Save Version**.

**The device pattern** (works on CPU and GPU without changes):

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
for xb, yb in loader:
    xb, yb = xb.to(device), yb.to(device)
```

**Common mistakes**
- `CUDA out of memory`: lower the batch size, or use mixed precision (`torch.autocast`).
- Leaving a Colab runtime idle: it disconnects after a while and you lose memory state. Save checkpoints each epoch.

---

## PyTorch vs Keras at a glance

| Task | PyTorch | Keras (course) |
| --- | --- | --- |
| Dense layer | `nn.Linear(in, out)` | `layers.Dense(out)` |
| Model | subclass `nn.Module` or `nn.Sequential` | `keras.Sequential` / functional API |
| Train | write the loop | `model.compile(...)` then `model.fit(...)` |
| Evaluate | loop with `torch.no_grad()` | `model.evaluate(...)` |
| Predict | `model(x).argmax(1)` | `model.predict(x).argmax(1)` |
| Save | `torch.save(model.state_dict(), "m.pt")` | `model.save("m.keras")` |
| Image layout | `(N, C, H, W)` | `(N, H, W, C)` |

You learn the concepts once; the syntax is the only difference.

---

## Cheat sheet

| What | Code |
| --- | --- |
| Create tensor | `torch.tensor(data, dtype=torch.float32)`, `torch.zeros(3, 4)`, `torch.randn(2, 3)` |
| Shape / reshape | `t.shape`, `t.reshape(-1, 784)`, `t.unsqueeze(0)`, `t.squeeze()` |
| Device | `device = "cuda" if torch.cuda.is_available() else "cpu"`; `t.to(device)` |
| Gradients | `requires_grad=True`, `loss.backward()`, `x.grad`, `with torch.no_grad():` |
| Layers | `nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.LSTM`, `nn.Embedding`, `nn.Dropout`, `nn.BatchNorm1d` |
| Activations | `nn.ReLU()`, `torch.sigmoid`, `torch.softmax(x, dim=1)` |
| Losses | `nn.CrossEntropyLoss()`, `nn.BCEWithLogitsLoss()`, `nn.MSELoss()` |
| Optimizers | `torch.optim.SGD(params, lr=0.01, momentum=0.9)`, `torch.optim.Adam(params, lr=1e-3)`, `AdamW` |
| Loop core | `opt.zero_grad(); loss.backward(); opt.step()` |
| Modes | `model.train()`, `model.eval()` |
| Data | `TensorDataset`, `DataLoader(ds, batch_size=64, shuffle=True)` |
| Vision data | `torchvision.datasets.MNIST(root, train=True, download=True)`, `ImageFolder(path, transform)` |
| Pretrained | `models.resnet18(weights=models.ResNet18_Weights.DEFAULT)` |
| Save / load | `torch.save(m.state_dict(), p)`, `m.load_state_dict(torch.load(p, weights_only=True))` |
| Accuracy | `(logits.argmax(1) == y).float().mean()` |
| Reproducible | `torch.manual_seed(42)` |

---

## Practice exercises

1. **(Easy)** Create a 3x4 tensor of random numbers, print its shape, the mean of each column, and convert it to NumPy.
   *Hint:* `mean(dim=0)`.
2. **(Easy)** Use autograd to find the derivative of `y = x**2 + 3*x` at `x = 2`.
   *Hint:* `requires_grad=True`, then `backward()`.
3. **(Easy)** Count the parameters of `nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1))` by hand, then check with code.
4. **(Medium)** Fit `y = 2x + 1` with a single `nn.Linear(1, 1)` and SGD. Print the learned weight and bias.
   *Hint:* generate 100 x values with `torch.linspace`; 500 steps at lr 0.05.
5. **(Medium)** Train the small classifier from concept 5 with and without `nn.Dropout(0.5)`, and compare final training loss.
6. **(Medium)** Compute the output shape of `Conv2d(3, 8, kernel_size=5, stride=1, padding=0)` on a 32x32 image by formula, then verify.
7. **(Medium)** Add early stopping (patience 3) to a training loop that records validation loss each epoch.
8. **(Hard)** Build LeNet-5 for MNIST (`Conv2d(1,6,5,padding=2)`, pool, `Conv2d(6,16,5)`, pool, then `120-84-10`). Reach 98%+.
9. **(Hard)** Load a pretrained ResNet-18, freeze it, replace `fc` for 3 classes and print how many parameters are trainable. Then unfreeze `layer4` and print again.
10. **(Hard)** Rewrite exercise 4 in Keras and compare the code length.

<details>
<summary>Answers</summary>

1. `t = torch.randn(3, 4); print(t.shape, t.mean(dim=0)); a = t.numpy()`
2. ```python
   x = torch.tensor(2.0, requires_grad=True); y = x**2 + 3*x; y.backward(); print(x.grad)  # tensor(7.)
   ```
3. `10*5 + 5 + 5*1 + 1 = 61`. Check: `sum(p.numel() for p in model.parameters())`.
4. ```python
   x = torch.linspace(-1, 1, 100).unsqueeze(1); y = 2*x + 1
   m = nn.Linear(1, 1); opt = torch.optim.SGD(m.parameters(), lr=0.05)
   for _ in range(500):
       loss = nn.functional.mse_loss(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
   print(m.weight.item(), m.bias.item())  # about 2.0 and 1.0
   ```
5. With dropout, training loss is a bit higher (the model is handicapped during training); validation loss is often lower or equal on bigger, noisier problems.
6. `(32 - 5)/1 + 1 = 28`, so `(1, 8, 28, 28)`.
7. See the early stopping snippet in concept 6; save `model.state_dict()` when validation improves, reload it at the end.
8. ```python
   nn.Sequential(nn.Conv2d(1,6,5,padding=2), nn.ReLU(), nn.MaxPool2d(2),
                 nn.Conv2d(6,16,5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                 nn.Linear(16*5*5,120), nn.ReLU(), nn.Linear(120,84), nn.ReLU(), nn.Linear(84,10))
   ```
   Adam lr 1e-3, 5 epochs gives about 98.5–99%.
9. Head only: `512*3 + 3 = 1539`. Unfreeze with `for p in model.layer4.parameters(): p.requires_grad = True`; trainable jumps to about 8.4 million.
10. `keras.Sequential([keras.Input((1,)), layers.Dense(1)])`, `compile(optimizer="sgd", loss="mse")`, `fit(x, y, epochs=500, verbose=0)`. Shorter, but the loop is hidden.

</details>

---

## Interview questions

1. **What is backpropagation?**
2. **Why do we need activation functions?**
3. **Why is ReLU preferred over sigmoid in hidden layers?**
4. **Adam vs SGD — when would you use each?**
5. **How do you detect and reduce overfitting in a neural network?**
6. **What does batch normalisation do?**
7. **Why do CNNs work better than MLPs on images?**
8. **What problem do ResNet skip connections solve?**
9. **What is transfer learning and when does it help most?**
10. **What is the difference between an LSTM and a GRU, and why have transformers replaced them for text?**

<details>
<summary>Model answers</summary>

1. An algorithm that computes the gradient of the loss with respect to every weight by applying the chain rule backwards from the output layer. The optimizer then uses these gradients to update the weights.
2. Without them, any stack of linear layers collapses into one linear function, so the network could only learn straight-line boundaries. Activations add non-linearity.
3. ReLU is cheap and its gradient is 1 for positive inputs, so gradients do not shrink layer after layer (vanishing gradients). Sigmoid saturates near 0 and 1 where its gradient is almost zero.
4. Adam adapts the step size per weight and converges fast with little tuning, so it is the default for most work and for transformers (AdamW). SGD with momentum can generalise slightly better on some vision tasks when well tuned, and is cheaper in memory.
5. Detect: training loss falls while validation loss rises. Reduce: more data or augmentation, dropout, weight decay, smaller model, early stopping, batch norm, transfer learning.
6. It normalises each layer's activations within a batch to zero mean and unit variance, then applies a learned scale and shift. Training is faster and more stable and tolerates higher learning rates. It uses batch statistics in training and running averages in eval mode.
7. Convolutions share weights across positions and look at local neighbourhoods, so they need far fewer parameters, learn hierarchical features (edges to shapes to objects) and are robust to where the object is.
8. Very deep networks became harder to train (degradation and vanishing gradients). A skip connection adds the input back to the block's output, so the block only needs to learn a residual and gradients flow straight through.
9. Reusing a model pretrained on a large dataset and adapting it to your task. It helps most when you have little labelled data and your task is similar to the pretraining data.
10. Both use gates to keep long-term memory; the GRU merges gates (2 instead of 3) and has no separate cell state, so it is smaller and faster. Transformers use attention to look at all positions at once, train in parallel on GPUs and capture long-range context better.

</details>

---

## Resources

**Watch**
- [3Blue1Brown — Neural networks series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — start of week 16; builds intuition for neurons, gradient descent and backprop visually.
- [Andrej Karpathy — Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) — week 16 mini project step 1; build micrograd by hand, then the later videos for language models.
- StatQuest — LSTM clearly explained — search YouTube for "StatQuest LSTM clearly explained" (channel: [StatQuest with Josh Starmer](https://www.youtube.com/@statquest)); week 17, before the RNN section.
- [Andrej Karpathy's channel](https://www.youtube.com/@AndrejKarpathy) and [3Blue1Brown's channel](https://www.youtube.com/@3blue1brown) — extra deep dives when a concept is fuzzy.
- [Krish Naik](https://www.youtube.com/@krishnaik06) — your course instructor; extra deep learning project walkthroughs.

**Read**
- [PyTorch — Learn the basics](https://pytorch.org/tutorials/beginner/basics/intro.html) — week 16; the official tensors, datasets, model, autograd and training loop tutorial. Do it before the MNIST project.
- [Free book: Dive into Deep Learning](https://d2l.ai/) — reference with runnable code for every concept here; read the MLP, CNN and RNN chapters.
- [Stanford CS231n notes](https://cs231n.github.io/) — week 17; the clearest written explanation of CNNs and transfer learning.
- [Hands-On Machine Learning (Géron) — code repo](https://github.com/ageron/handson-ml3) — Keras versions of everything, matches the course style.

**Do**
- [fast.ai — Practical Deep Learning (free)](https://course.fast.ai/) — week 17; top-down course where you train image models in lesson 1.
- [Kaggle Learn](https://www.kaggle.com/learn) — short "Intro to Deep Learning" and "Computer Vision" courses with free GPU notebooks.
- Mini projects: [w16 MNIST from scratch](practice/w16-mnist-pytorch/README.md), [w17 Image classifier app](practice/w17-image-classifier-app/README.md).

---

## Self-check

- [ ] I can explain a neuron, weights, bias and activation in my own words.
- [ ] I can explain forward pass, loss, backpropagation and gradient descent, and why `zero_grad()` is needed.
- [ ] I can choose the right output activation and loss for regression, binary and multi-class problems.
- [ ] I can write a full PyTorch training and validation loop from memory.
- [ ] I can create, reshape and move tensors between CPU and GPU, and use autograd.
- [ ] I can spot overfitting on a loss plot and fix it with dropout, batch norm, weight decay or early stopping.
- [ ] I can compute a convolution output shape and explain pooling and feature maps.
- [ ] I can name LeNet, VGG and ResNet and explain skip connections.
- [ ] I can fine-tune a pretrained ResNet on my own classes with augmentation.
- [ ] I can explain RNN vs LSTM vs GRU and run an `nn.LSTM` on a batch.
- [ ] I can switch on a GPU in Colab or Kaggle and save my model before the session ends.
- [ ] I can read the Keras version of any of the above in the course videos.
