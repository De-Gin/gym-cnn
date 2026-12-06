from collections import defaultdict
from pathlib import Path
import copy
import random
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

HERE = Path(__file__).parent
DATA = HERE / "data"
FIGURES = HERE / "figures"

SEED = 42
IMG_SIZE = 160
BATCH_SIZE = 64
NUM_WORKERS = 4
FRACTIONS = [0.25, 0.5, 1.0]
EPOCHS_CNN = 20
EPOCHS_HEAD = 10
EPOCHS_FINETUNE = 10
LR = 1e-3
LR_FINETUNE = 1e-4
PRETRAINED = ResNet18_Weights.IMAGENET1K_V1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class Images(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), label


def video_id(path):
    match = re.search(r"_(\d+)\.jpg$", Path(path).name)
    video = f"video{int(match.group(1)) // 100000}" if match else Path(path).name
    return f"{Path(path).parent.name}/{video}"


def group_by_video(indices, samples):
    groups = defaultdict(lambda: defaultdict(list))
    for i in indices:
        path, label = samples[i]
        groups[label][video_id(path)].append(i)
    return groups


def split_by_video(samples, rng, target={"train": 0.70, "val": 0.15, "test": 0.15}):
    split = {name: [] for name in target}
    for videos in group_by_video(range(len(samples)), samples).values():
        names = list(videos)
        rng.shuffle(names)
        names.sort(key=lambda v: -len(videos[v]))
        total = sum(len(v) for v in videos.values())
        size = {name: 0 for name in target}
        for v in names:
            name = min(target, key=lambda s: size[s] / total - target[s])
            split[name] += videos[v]
            size[name] += len(videos[v])
    return split


def subset_by_video(indices, samples, fraction, rng):
    if fraction >= 1:
        return list(indices)
    kept = []
    for videos in group_by_video(indices, samples).values():
        names = list(videos)
        rng.shuffle(names)
        goal = fraction * sum(len(v) for v in videos.values())
        count = 0
        for v in names:
            if count >= goal:
                break
            if count and count + len(videos[v]) - goal > goal - count:
                continue
            kept += videos[v]
            count += len(videos[v])
    return kept


def loader(samples, indices, transform, shuffle):
    return DataLoader(Images([samples[i] for i in indices], transform),
                      batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=NUM_WORKERS > 0)


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def frozen_resnet(n_classes):
    model = resnet18(weights=PRETRAINED)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def unfreeze_last_block(model):
    for p in model.layer4.parameters():
        p.requires_grad = True
    return model


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def set_train_mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
            m.eval()


@torch.no_grad()
def predict(model, data):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    loss, preds, labels = 0.0, [], []
    for x, y in data:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        out = model(x)
        loss += loss_fn(out, y).item()
        preds.append(out.argmax(1).cpu())
        labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return loss / len(labels), (preds == labels).mean(), preds, labels


def train(model, train_data, val_data, epochs, lr, name):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history, best_acc, best_state = [], -1.0, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        set_train_mode(model)
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_data:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            out = model(x)
            loss = loss_fn(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        val_loss, val_acc, _, _ = predict(model, val_data)
        history.append(dict(train_loss=loss_sum / seen, train_acc=correct / seen,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"  {name:20s} epoch {epoch:2d}  train loss {loss_sum / seen:.3f} acc {correct / seen:.3f}"
              f"  |  val loss {val_loss:.3f} acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    return history, seconds


@torch.no_grad()
def inference_ms(model, x, repeats=20):
    model.eval()
    sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)
    for _ in range(3):
        model(x)
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    sync()
    return (time.perf_counter() - start) / (repeats * len(x)) * 1000


def plot_curves(curves, finetune_start):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (name, history), color in zip(curves.items(), ["tab:blue", "tab:orange", "tab:green"]):
        h = pd.DataFrame(history)
        epochs = range(1, len(h) + 1)
        if name == "fine-tuned":
            h, epochs = h.iloc[finetune_start:], epochs[finetune_start:]
        for ax, metric in zip(axes, ["loss", "acc"]):
            ax.plot(epochs, h[f"train_{metric}"], color=color, label=f"{name} (train)")
            ax.plot(epochs, h[f"val_{metric}"], color=color, linestyle="--", label=f"{name} (val)")
    for ax, title in zip(axes, ["Cross-entropy loss", "Accuracy"]):
        ax.axvline(finetune_start + 0.5, color="grey", linewidth=0.8)
        ax.set(title=f"{title} (100% training data)", xlabel="epoch")
        ax.grid(alpha=0.3)
    axes[1].text(finetune_start + 0.7, 0.05, "layer4 unfrozen", color="grey")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "curves.png", dpi=120)


def plot_size(results):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, part in results.groupby("approach", sort=False):
        ax.plot(part["train_images"], part["test_acc"], marker="o", label=name)
    ax.set(title="Test accuracy vs. training set size", xlabel="training images",
           ylabel="test accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "training_size.png", dpi=120)


def plot_confusion(labels, preds, classes, title):
    n = len(classes)
    matrix = np.zeros((n, n))
    np.add.at(matrix, (labels, preds), 1)
    matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    ax.set(title=title, xlabel="predicted", ylabel="true")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=120)

    off = matrix.copy()
    np.fill_diagonal(off, 0)
    print("\nMost confused pairs (share of the true class):")
    for k in np.argsort(off, axis=None)[::-1][:5]:
        t, p = divmod(k, n)
        if off[t, p] > 0:
            print(f"  {classes[t]:22s} -> {classes[p]:22s} {off[t, p]:.0%}")


def main():
    FIGURES.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    print(f"device: {torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'cpu'}")

    folder = datasets.ImageFolder(DATA)
    samples, classes = folder.samples, folder.classes
    split = split_by_video(samples, rng)
    for name, idx in split.items():
        n_videos = len({video_id(samples[i][0]) for i in idx})
        print(f"{name:5s}: {len(idx):5d} images from {n_videos:3d} videos/groups")

    val_data = loader(samples, split["val"], EVAL_TF, shuffle=False)
    test_data = loader(samples, split["test"], EVAL_TF, shuffle=False)
    timing_batch = next(iter(test_data))[0].to(DEVICE)

    results, curves, best = [], {}, None

    def record(name, fraction, n_train, model, seconds, history):
        nonlocal best
        _, test_acc, preds, labels = predict(model, test_data)
        trainable, total = count_params(model)
        results.append(dict(approach=name, train_fraction=fraction, train_images=n_train,
                            val_acc=max(h["val_acc"] for h in history), test_acc=test_acc,
                            trainable_params=trainable, total_params=total,
                            train_time_s=seconds, inference_ms=inference_ms(model, timing_batch)))
        if fraction == 1.0:
            curves[name] = history
            if best is None or results[-1]["val_acc"] > best[0]:
                best = (results[-1]["val_acc"], name, labels, preds)

    for fraction in FRACTIONS:
        train_idx = subset_by_video(split["train"], samples, fraction, rng)
        train_data = loader(samples, train_idx, TRAIN_TF, shuffle=True)
        print(f"\n=== training set {fraction:.0%}: {len(train_idx)} images ===")

        torch.manual_seed(SEED)
        cnn = SmallCNN(len(classes)).to(DEVICE)
        history, seconds = train(cnn, train_data, val_data, EPOCHS_CNN, LR, "own CNN")
        record("own CNN", fraction, len(train_idx), cnn, seconds, history)

        torch.manual_seed(SEED)
        resnet = frozen_resnet(len(classes)).to(DEVICE)
        head_history, head_seconds = train(resnet, train_data, val_data, EPOCHS_HEAD, LR,
                                           "frozen + head")
        record("frozen + head", fraction, len(train_idx), resnet, head_seconds, head_history)

        resnet = unfreeze_last_block(resnet)
        ft_history, ft_seconds = train(resnet, train_data, val_data, EPOCHS_FINETUNE,
                                       LR_FINETUNE, "fine-tuned")
        record("fine-tuned", fraction, len(train_idx), resnet, head_seconds + ft_seconds,
               head_history + ft_history)

    results = pd.DataFrame(results)
    results.to_csv(HERE / "results.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n" + results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_curves(curves, finetune_start=EPOCHS_HEAD)
    plot_size(results)
    _, name, labels, preds = best
    plot_confusion(labels, preds, classes, f"Confusion matrix: {name}, 100% data (test set)")
    print(f"\nSaved results.csv and figures/ (curves, training_size, confusion_matrix)")


if __name__ == "__main__":
    main()