# Week 17 mini project — Image classifier app

**Why this project:** a deployed demo recruiters can click.

You will take 5 food classes from the Food-101 dataset, fine-tune a pretrained ResNet-18 on a free Colab GPU, measure how much data augmentation helps, wrap the model in a Gradio web app, and deploy it to Hugging Face Spaces so anyone can try it from a link.

**What the end result looks like:** a public web page at `https://huggingface.co/spaces/<your-username>/food-classifier` where you drop in a photo and see:

```text
Prediction                 (Gradio "Label" output)
ramen      ███████████████████  91%
sushi      ██                    6%
pizza      ▏                     2%
```

and a results table you generated:

```text
run                  val_acc  test_acc
no_augmentation       0.904    0.897
with_augmentation     0.931    0.926
```

**Skills practised:** transfer learning, `ImageFolder`, `torchvision.transforms.v2`, GPU training on Colab, data augmentation, experiment comparison, Gradio, Hugging Face Spaces, `huggingface_hub`.

**Time estimate:** 6–8 hours (Food-101 download on Colab takes about 10 minutes; each training run about 5 minutes on a T4 GPU).

Study guide: [../../RESOURCES.md](../../RESOURCES.md) (concepts 8–13: CNNs, ResNet, transfer learning, augmentation, GPU basics).

---

## Setup

You work in two places:

| Where | What | Why |
| --- | --- | --- |
| Google Colab (GPU) | Steps 1–3: data, training, comparison | Food-101 is 5 GB and training needs a GPU |
| Your laptop (CPU) | Steps 4–5: Gradio app and deployment | Predicting one image is fast on CPU |

### Laptop

```bat
cd /d "D:\Data Science"
venv\Scripts\activate
pip install torch torchvision gradio huggingface_hub pillow
```

Optional: `pip freeze > requirements.txt` inside the project folder to record versions.

Create the folders:

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w17-image-classifier-app"
mkdir results space space\examples
```

```text
w17-image-classifier-app/
├── README.md                 (this file)
├── train_colab.ipynb         downloaded from Colab after Step 3
├── results/                  comparison table and plots (committed)
├── space/                    exactly the files that go to Hugging Face Spaces
│   ├── app.py
│   ├── requirements.txt
│   ├── classes.json
│   ├── food_resnet18.pt      model weights (git-ignored by *.pt; lives on the Space)
│   └── examples/             3-5 sample photos
└── upload_space.py           deploy script (Step 5)
```

### Colab

1. Go to https://colab.research.google.com, sign in, **File > New notebook**. Rename it `train_colab.ipynb` (click the title at the top left).
2. **Runtime > Change runtime type > Hardware accelerator: T4 GPU > Save.**
3. First cell, run it to confirm the GPU:

```python
import torch, torchvision
print(torch.__version__, torchvision.__version__, "GPU:", torch.cuda.is_available())
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

You should see something like:

```text
2.5.1+cu121 0.20.1+cu121 GPU: True
name, memory.total [MiB]
Tesla T4, 15360 MiB
```

4. Mount Google Drive so your trained model survives when Colab disconnects:

```python
from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
OUT = Path("/content/drive/MyDrive/w17-food")
OUT.mkdir(parents=True, exist_ok=True)
```

Click through the Google permission pop-up. Colab and PyTorch are preinstalled; you do not need `pip install` there.

**Dataset.** Food-101 (101 dishes, 1,000 photos each: 750 train and 250 test) is downloaded by `torchvision` in Step 1 straight into Colab's disk, not your laptop. Nothing from it goes into git.

---

## Step 1 — Pick 3–5 classes from an open image dataset (Food-101 subset via torchvision)

**What and why.** Training on all 101 classes is slow; 5 visually different dishes give a strong demo in minutes. torchvision downloads Food-101 into `food-101/images/<class>/<id>.jpg` with official splits in `food-101/meta/train.txt` and `meta/test.txt`. You copy only your 5 classes into the standard **ImageFolder** layout (`split/class_name/image.jpg`), which any PyTorch tutorial can read. You also split the official training images 80/20 into train and validation, and keep the official test images for the final score.

**Colab cell 1.1 — download Food-101 (about 5 GB, 5–10 minutes):**

```python
from torchvision import datasets
RAW = Path("/content/raw")
datasets.Food101(root=RAW, split="train", download=True)   # downloads and extracts everything
print(sorted((RAW / "food-101" / "images").iterdir())[:5])
```

**Colab cell 1.2 — build the 5-class subset:**

```python
import random, shutil, json

CLASSES = ["hamburger", "ice_cream", "pizza", "ramen", "sushi"]   # pick your own 3-5 from meta/classes.txt
SRC = RAW / "food-101"
DATA = Path("/content/food5")
random.seed(42)

def read_split(name):
    """Return {class: [image ids]} for train.txt or test.txt, only for CLASSES."""
    out = {c: [] for c in CLASSES}
    for line in (SRC / "meta" / f"{name}.txt").read_text().splitlines():
        cls, img_id = line.split("/")
        if cls in out:
            out[cls].append(img_id)
    return out

def copy_images(ids, cls, split):
    dest = DATA / split / cls
    dest.mkdir(parents=True, exist_ok=True)
    for img_id in ids:
        shutil.copy(SRC / "images" / cls / f"{img_id}.jpg", dest / f"{img_id}.jpg")

train_ids, test_ids = read_split("train"), read_split("test")
for cls in CLASSES:
    ids = train_ids[cls][:]
    random.shuffle(ids)
    n_val = len(ids) // 5                       # 20% of 750 = 150
    copy_images(ids[n_val:], cls, "train")
    copy_images(ids[:n_val], cls, "val")
    copy_images(test_ids[cls], cls, "test")

for split in ["train", "val", "test"]:
    counts = {c: len(list((DATA / split / c).glob("*.jpg"))) for c in CLASSES}
    print(split, counts)
(OUT / "classes.json").write_text(json.dumps(CLASSES))
```

**You should see:**

```text
train {'hamburger': 600, 'ice_cream': 600, 'pizza': 600, 'ramen': 600, 'sushi': 600}
val {'hamburger': 150, 'ice_cream': 150, 'pizza': 150, 'ramen': 150, 'sushi': 150}
test {'hamburger': 250, 'ice_cream': 250, 'pizza': 250, 'ramen': 250, 'sushi': 250}
```

**Colab cell 1.3 — look at the data:**

```python
import matplotlib.pyplot as plt
from PIL import Image
fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 3))
for ax, cls in zip(axes, CLASSES):
    ax.imshow(Image.open(next((DATA / "train" / cls).glob("*.jpg"))))
    ax.set_title(cls); ax.axis("off")
plt.show()
```

**Quick check.** Each split has the same number of images per class (balanced), and the pictures match their labels. Food-101's training photos are intentionally a bit noisy (some wrong colours or labels); that is normal.

---

## Step 2 — Fine-tune a pretrained ResNet-18 on Colab GPU

**What and why.** ResNet-18 was pretrained on ImageNet (1.2 million images, 1,000 classes). You replace its final layer (`fc`, 512 to 1,000) with a new one (512 to 5) and train the *whole* network with a small learning rate (1e-4) so the pretrained features are adjusted, not destroyed. `weights.transforms()` gives the exact resize, crop and normalisation used in pretraining. This first run uses **no augmentation**; it is the baseline for Step 3.

**Colab cell 2.1 — data loaders and training function (reused in Step 3):**

```python
import time, copy
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

device = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = models.ResNet18_Weights.DEFAULT
EVAL_TF = WEIGHTS.transforms()           # resize 256, centre crop 224, normalise

def make_loaders(train_tf, batch_size=64):
    train_ds = ImageFolder(DATA / "train", transform=train_tf)
    val_ds = ImageFolder(DATA / "val", transform=EVAL_TF)
    test_ds = ImageFolder(DATA / "test", transform=EVAL_TF)
    assert train_ds.classes == CLASSES, train_ds.classes   # ImageFolder sorts alphabetically
    return (DataLoader(train_ds, batch_size, shuffle=True, num_workers=2),
            DataLoader(val_ds, batch_size, num_workers=2),
            DataLoader(test_ds, batch_size, num_workers=2))

def build_model(n_classes):
    model = models.resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model.to(device)

@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / total

def train_run(name, train_tf, epochs=6, lr=1e-4):
    torch.manual_seed(42)
    train_dl, val_dl, test_dl = make_loaders(train_tf)
    model = build_model(len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state, history = 0.0, None, []
    for epoch in range(1, epochs + 1):
        model.train(); start = time.time(); running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item() * len(y)
        train_loss = running / len(train_dl.dataset)
        val_acc = accuracy(model, val_dl)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
        print(f"[{name}] epoch {epoch} | train loss {train_loss:.3f} | val acc {val_acc:.3f} | {time.time()-start:.0f}s")
    model.load_state_dict(best_state)
    test_acc = accuracy(model, test_dl)
    print(f"[{name}] best val acc {best_acc:.3f} | test acc {test_acc:.3f}")
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    return {"run": name, "val_acc": round(best_acc, 3), "test_acc": round(test_acc, 3), "history": history}
```

**Colab cell 2.2 — baseline run (no augmentation):**

```python
results = {}
results["no_augmentation"] = train_run("no_augmentation", train_tf=EVAL_TF)
```

**You should see something like:**

```text
[no_augmentation] epoch 1 | train loss 0.612 | val acc 0.871 | 48s
[no_augmentation] epoch 2 | train loss 0.198 | val acc 0.893 | 41s
[no_augmentation] epoch 3 | train loss 0.071 | val acc 0.904 | 41s
[no_augmentation] epoch 4 | train loss 0.030 | val acc 0.899 | 41s
[no_augmentation] epoch 5 | train loss 0.017 | val acc 0.901 | 41s
[no_augmentation] epoch 6 | train loss 0.012 | val acc 0.897 | 41s
[no_augmentation] best val acc 0.904 | test acc 0.897
```

**Quick check.** Validation accuracy is around 0.88–0.92 after the first couple of epochs (transfer learning is fast). Training loss goes almost to 0 while validation accuracy stalls: the model is memorising the 3,000 training photos. If an epoch takes several minutes, the GPU is not on; check `device`.

---

## Step 3 — Add augmentation and compare accuracy

**What and why.** Augmentation shows the model a slightly different version of each photo every epoch (random crop and zoom, flip, colour change), so it cannot memorise. Food looks the same flipped horizontally, so flipping is safe here. Validation and test images are **not** augmented. Train for a few more epochs because the task is now harder.

**Colab cell 3.1 — augmented run:**

```python
AUG_TF = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.6, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(15),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
results["with_augmentation"] = train_run("with_augmentation", train_tf=AUG_TF, epochs=10)
```

**You should see something like:**

```text
[with_augmentation] epoch 1 | train loss 0.802 | val acc 0.865 | 52s
...
[with_augmentation] epoch 8 | train loss 0.189 | val acc 0.931 | 50s
...
[with_augmentation] epoch 10 | train loss 0.164 | val acc 0.928 | 50s
[with_augmentation] best val acc 0.931 | test acc 0.926
```

**Colab cell 3.2 — compare and save results:**

```python
import json
import matplotlib.pyplot as plt

print(f"{'run':20s} val_acc  test_acc")
for r in results.values():
    print(f"{r['run']:20s} {r['val_acc']:.3f}    {r['test_acc']:.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
for r in results.values():
    ax.plot([h["epoch"] for h in r["history"]], [h["val_acc"] for h in r["history"]], marker="o", label=r["run"])
ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("ResNet-18 on 5 Food-101 classes")
fig.savefig(OUT / "val_accuracy.png", dpi=120, bbox_inches="tight")
(OUT / "comparison.json").write_text(json.dumps(results, indent=2))

# Copy the better model to the name the app expects
best = max(results.values(), key=lambda r: r["val_acc"])
shutil.copy(OUT / f"{best['run']}.pt", OUT / "food_resnet18.pt")
print("App model:", best["run"])

# Save 5 example images for the demo (one per class, from the test split)
(OUT / "examples").mkdir(exist_ok=True)
for cls in CLASSES:
    shutil.copy(next((DATA / "test" / cls).glob("*.jpg")), OUT / "examples" / f"{cls}.jpg")
```

**You should see something like:**

```text
run                  val_acc  test_acc
no_augmentation      0.904    0.897
with_augmentation    0.931    0.926
App model: with_augmentation
```

**Bring the files to your laptop.** Open Google Drive in your browser, folder `w17-food`, and download:

| File from Drive | Put it in |
| --- | --- |
| `food_resnet18.pt` (about 45 MB) | `space\food_resnet18.pt` |
| `classes.json` | `space\classes.json` |
| `examples\*.jpg` (5 files) | `space\examples\` |
| `comparison.json`, `val_accuracy.png` | `results\` |

Finally, in Colab **File > Download > Download .ipynb** and save it as `train_colab.ipynb` in the project folder.

**Quick check.** Augmentation gives a few points more on both validation and test. If yours did not, write that down honestly too; it can happen with short training. Better photos for your demo: take a picture of your own lunch.

---

## Step 4 — Build a Gradio demo

**What and why.** Gradio turns a Python function into a web page with an upload box. The function receives a PIL image, applies the same `EVAL_TF` preprocessing as validation, runs the model, and returns a `{class: probability}` dictionary, which `gr.Label` shows as bars. The app only needs CPU. Every path is relative to `app.py`, so the same file works on your laptop and on Hugging Face Spaces.

**File:** `space/app.py`

```python
"""Gradio demo: classify a food photo into one of 5 Food-101 classes."""
import json
from pathlib import Path

import gradio as gr
import torch
from torch import nn
from torchvision import models

HERE = Path(__file__).parent
CLASSES = json.loads((HERE / "classes.json").read_text())
PREPROCESS = models.ResNet18_Weights.DEFAULT.transforms()  # no weight download needed


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    state = torch.load(HERE / "food_resnet18.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


MODEL = load_model()


def predict(image):
    if image is None:
        return {}
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0)    # (1, 3, 224, 224)
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0]
    return {cls: float(p) for cls, p in zip(CLASSES, probs)}


examples = [[str(p)] for p in sorted((HERE / "examples").glob("*.jpg"))]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Food photo"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    examples=examples or None,
    title="Food classifier (ResNet-18, fine-tuned)",
    description=f"Upload a photo of one of: {', '.join(CLASSES)}. "
                "Fine-tuned on a 5-class subset of Food-101 with PyTorch.",
)

if __name__ == "__main__":
    demo.launch()
```

**File:** `space/requirements.txt` (what Hugging Face installs; Gradio itself comes from the Space settings)

```text
torch
torchvision
```

**Run it:**

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w17-image-classifier-app\space"
python app.py
```

**You should see something like:**

```text
* Running on local URL:  http://127.0.0.1:7860
To create a public link, set `share=True` in `launch()`.
```

Open http://127.0.0.1:7860 in your browser, click an example image, then **Submit**. Press `Ctrl+C` in cmd to stop.

**Quick check.** Each example shows the right class as the top bar. Try a photo of something not in the 5 classes (a car): the model still picks a food, with lower confidence. Note this limitation in your README; it is a good interview talking point.

---

## Step 5 — Deploy it to Hugging Face Spaces and link it in your README

**What and why.** Hugging Face Spaces hosts Gradio apps for free on CPU. A Space is a git repository; when you add files, it builds and runs `app.py`.

1. Create a free account at https://huggingface.co (**Sign Up**). Verify your email.
2. Create an access token: profile picture > **Settings > Access Tokens > Create new token**, type **Write**, name `laptop`. Copy it somewhere safe (never into code or git).

### Option A — web upload (simplest)

3. Profile picture > **New Space**. Name `food-classifier`, licence `mit`, **SDK: Gradio**, template Blank, hardware **CPU basic (free)**, Public. Click **Create Space**.
4. Open the **Files** tab > **Add file > Upload files**. Drag in `app.py`, `requirements.txt`, `classes.json`, `food_resnet18.pt`. Commit. Then upload the 5 example images into a folder `examples/` (in the upload box, type `examples/` as the path prefix, or drag the folder).
5. Open the **App** tab. Status goes **Building** then **Running** (2–5 minutes).

### Option B — script (repeatable)

**File:** `upload_space.py` (in the project root, not inside `space/`)

```python
"""Create (if needed) and upload the space/ folder to a Hugging Face Space."""
from pathlib import Path

from huggingface_hub import HfApi

SPACE_ID = "your-username/food-classifier"     # change to your username
SPACE_DIR = Path(__file__).parent / "space"

api = HfApi()
api.create_repo(SPACE_ID, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(
    folder_path=SPACE_DIR,
    repo_id=SPACE_ID,
    repo_type="space",
    ignore_patterns=["__pycache__/*", "*.pyc", "flagged/*"],
    commit_message="Deploy food classifier",
)
print(f"Done: https://huggingface.co/spaces/{SPACE_ID}")
```

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w17-image-classifier-app"
python -c "from huggingface_hub import login; login()"
python upload_space.py
```

Paste the token when asked (it is hidden as you type). **You should see something like:**

```text
food_resnet18.pt: 100%|████████████| 44.8M/44.8M [00:20<00:00, 2.2MB/s]
Done: https://huggingface.co/spaces/your-username/food-classifier
```

Large files such as the `.pt` are stored with Git LFS automatically.

### Link it

6. Test the live app with an example and with your own photo.
7. Add the link to a new `RESULTS.md` in the project folder and to the main `README.md` of the repo:

```markdown
**Live demo:** https://huggingface.co/spaces/your-username/food-classifier

| run | val acc | test acc |
| --- | --- | --- |
| no augmentation | 0.904 | 0.897 |
| with augmentation | 0.931 | 0.926 |

![validation accuracy](results/val_accuracy.png)
```

**Quick check.** Open the Space link in a private browser window (not logged in). It works for anyone.

---

## Run the whole thing

1. Colab (GPU on): cells 1.1–3.2, then download the files from Drive.
2. Laptop:

```bat
cd /d "D:\Data Science\09-deep-learning\practice\w17-image-classifier-app\space"
"D:\Data Science\venv\Scripts\activate"
python app.py
cd ..
python upload_space.py
```

Final folder tree:

```text
w17-image-classifier-app/
├── README.md
├── RESULTS.md
├── train_colab.ipynb
├── upload_space.py
├── results/
│   ├── comparison.json
│   └── val_accuracy.png
└── space/
    ├── app.py
    ├── requirements.txt
    ├── classes.json
    ├── food_resnet18.pt          git-ignored here, stored on the Space
    └── examples/
        ├── hamburger.jpg
        ├── ice_cream.jpg
        ├── pizza.jpg
        ├── ramen.jpg
        └── sushi.jpg
```

---

## Push to GitHub

```bat
cd /d "D:\Data Science"
git status
git add 09-deep-learning/practice/w17-image-classifier-app
git commit -m "Week 17: fine-tuned ResNet-18 food classifier, augmentation comparison, Gradio app on HF Spaces"
git push
```

Check that `food_resnet18.pt` is **not** in `git status` (the `*.pt` rule ignores it). The model lives on the Space; GitHub links to it.

---

## Common errors and fixes

| Error | Cause | Fix |
| --- | --- | --- |
| Colab epochs take 5+ minutes | GPU not enabled | **Runtime > Change runtime type > T4 GPU**, then rerun all cells |
| `FileNotFoundError: /content/food5/...` after a break | Colab session reset wipes `/content` | Rerun cells 1.1 and 1.2 (outputs on Drive are safe) |
| `CUDA out of memory` | Batch too big | `make_loaders(train_tf, batch_size=32)` |
| `AssertionError` on `train_ds.classes` | `CLASSES` not in alphabetical order | Sort the list: `CLASSES = sorted([...])` |
| `size mismatch for fc.weight` when loading | Different number of classes in app vs training | Use the `classes.json` from the same run as the `.pt` |
| `_pickle.UnpicklingError` with `weights_only=True` | Saved the whole model, not `state_dict()` | Save with `torch.save(model.state_dict(), path)` |
| Gradio `OSError: Cannot find empty port` | 7860 in use | Close the other app or `demo.launch(server_port=7861)` |
| Space shows **Runtime error** | Missing package or file | Open the **Logs** tab; usually a missing file or a typo in `requirements.txt` |
| `401 Unauthorized` on upload | Token is read-only or not logged in | Create a **Write** token and run the `login()` command again |
| Windows `PermissionError` downloading from Drive | File open in another program | Close it and download again |

---

## Stretch goals

1. Plot a confusion matrix on the test set and show the 8 most confident wrong predictions.
2. Try `models.efficientnet_b0` or `convnext_tiny` and compare accuracy, size and CPU speed.
3. Add an "unknown" answer when the top probability is below 0.5.
4. Export the model to ONNX and compare inference time in the app.
5. Scale to 20 classes and see how accuracy and training time change.

---

## What to write in the project README / resume

- Fine-tuned a pretrained ResNet-18 (PyTorch) on a 5-class Food-101 subset on a Colab GPU, reaching **92.6% test accuracy**; data augmentation added about 3 points over the baseline.
- Built and deployed a Gradio image-classification app on Hugging Face Spaces: [live demo link].
- Kept separate train/validation/test splits and selected the checkpoint on validation accuracy only.

(Use your own numbers and link.)
