"""DSCI 552 Final Project - Transfer Learning for Image Classification.

Author: Gina Mao (ruoxuanm116, USC ID 8885483334)

Pre-trained backbones (ImageNet weights, frozen): ResNet50, ResNet101, EfficientNetB0, VGG16.
NOTE: Keras does not ship a "ResNet100"; ResNet101 is the closest standard model and is used.

Only the new classification head is trained on top of the global-average-pooled features of
each backbone (= the original penultimate layer for ResNet50/101 and EfficientNetB0;
for VGG16 the 512-d output of the last convolutional block, not the 4096-d fc2 layer):
    features -> Dense(256, ReLU, L2) -> BatchNorm -> Dropout(0.2) -> Dense(n_classes, softmax)
Optimizer: Adam, loss: categorical (multinomial) cross-entropy, one-hot labels.
Training-set augmentation: random crop, zoom, rotation, flip, contrast, translation.
Early stopping on the validation set (20% of each class), best weights restored.

Keras 3 runs on the PyTorch backend (TensorFlow has no reliable support for the
RTX 50-series GPU on this machine). Results are identical in spirit to tf.keras.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# keep local W&B files inside this project folder
os.environ.setdefault("WANDB_DIR", os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())

import argparse
import gc
import json
import random
import time
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_SIZE = 224
SEED = 552
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
WANDB_PROJECT = "dsci552-final-gina"

BACKBONES = {
    "ResNet50": (keras.applications.ResNet50, "caffe"),
    "ResNet101": (keras.applications.ResNet101, "caffe"),
    "EfficientNetB0": (keras.applications.EfficientNetB0, "raw"),
    "VGG16": (keras.applications.VGG16, "caffe"),
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def find_split_dirs(root):
    """Locate the train / test folders (each holding one sub-folder per class)."""
    root = Path(root)
    train_dir = test_dir = None
    for p in sorted(root.rglob("*")):
        if not p.is_dir() or p.name.startswith("."):
            continue
        name = p.name.lower()
        has_class_dirs = any(c.is_dir() for c in p.iterdir())
        if not has_class_dirs:
            continue
        if train_dir is None and "train" in name:
            train_dir = p
        elif test_dir is None and "test" in name:
            test_dir = p
    if train_dir is None or test_dir is None:
        raise FileNotFoundError(f"Could not find train/test folders under {root}")
    return train_dir, test_dir


def list_images(split_dir, classes=None):
    split_dir = Path(split_dir)
    if classes is None:
        classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for f in sorted((split_dir / c).rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                paths.append(str(f))
                labels.append(ci)
    return paths, np.array(labels), classes


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


# Training augmentation: crop + zoom (RandomResizedCrop), rotation, translation (RandomAffine),
# horizontal flip, contrast (ColorJitter). Evaluation: plain resize to 224x224.
TRAIN_TF = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1)),  # random crop + zoom
    T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=15, translate=(0.1, 0.1)),  # rotation + translation
    T.ColorJitter(contrast=0.3),
    T.PILToTensor(),
])
EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.PILToTensor()])

CAFFE_MEAN_BGR = torch.tensor([103.939, 116.779, 123.68]).view(3, 1, 1)


def to_model_input(x_uint8_chw, mode):
    """uint8 CHW RGB -> float HWC in the backbone's expected preprocessing."""
    x = x_uint8_chw.float()
    if mode == "caffe":  # ResNet / VGG: RGB->BGR, subtract ImageNet mean
        x = x[[2, 1, 0]] - CAFFE_MEAN_BGR
    # EfficientNet: raw [0,255] (rescaling/normalisation is built into the Keras model)
    return x.permute(1, 2, 0).contiguous()


class SceneDataset(Dataset):
    def __init__(self, paths, labels, n_classes, train, mode):
        self.paths, self.labels, self.n = paths, labels, n_classes
        self.tf = TRAIN_TF if train else EVAL_TF
        self.mode = mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = to_model_input(self.tf(load_rgb(self.paths[i])), self.mode)
        y = torch.zeros(self.n)
        y[self.labels[i]] = 1.0  # one-hot
        return x, y


def make_loader(paths, labels, n_classes, train, mode, batch_size, workers=8):
    ds = SceneDataset(paths, labels, n_classes, train, mode)
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers, generator=g,
                      pin_memory=True, persistent_workers=workers > 0, drop_last=False)


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
def build_model(name, n_classes, l2=1e-4, dropout=0.2, hidden=256, lr=1e-3):
    """Returns (backbone, head, full_model).

    backbone : pre-trained network without its classification top; output = global-average-pooled
               features (= original penultimate layer for ResNet/EfficientNet; 512-d last conv block for VGG16).
               All its layers are frozen (trainable=False).
    head     : the layers we train: Dense(ReLU, L2) -> BatchNorm -> Dropout(0.2) -> Dense(softmax, L2),
               compiled with Adam and multinomial (categorical) cross-entropy.
    full     : backbone + head chained, i.e. the final image classifier.
    """
    ctor, _ = BACKBONES[name]
    base = ctor(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg")
    base.trainable = False  # freeze every pre-trained layer

    f_in = keras.Input((base.output_shape[-1],), name="features")
    x = keras.layers.Dense(hidden, activation="relu", kernel_regularizer=keras.regularizers.l2(l2), name="fc_relu")(f_in)
    x = keras.layers.BatchNormalization(name="bn")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    out = keras.layers.Dense(n_classes, activation="softmax", kernel_regularizer=keras.regularizers.l2(l2), name="softmax")(x)
    head = keras.Model(f_in, out, name=f"{name}_head")
    head.compile(optimizer=keras.optimizers.Adam(lr), loss="categorical_crossentropy", metrics=["accuracy"])

    img = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    full = keras.Model(img, head(base(img, training=False)), name=f"{name}_transfer")
    return base, head, full


_calls = 0


def extract(base, x):
    """Penultimate-layer features of the frozen backbone (inference mode, no autograd graph)."""
    # Keras' torch backend leaves each call's activations in Python reference cycles that the
    # garbage collector only frees occasionally -> collect explicitly so GPU memory stays bounded.
    global _calls
    _calls += 1
    if _calls % 5 == 0:
        gc.collect()
    with torch.no_grad():
        return base(x.cuda(non_blocking=True), training=False)


def run_epoch(base, head, loader, train):
    """One pass over `loader`. Training: augmented images, one Adam step per batch.
    Returns sample-weighted mean loss (cross-entropy + L2 penalty, as Keras reports it) and accuracy."""
    tot_loss = tot_acc = n = 0.0
    for x, y in loader:
        f = extract(base, x)
        y = y.cuda(non_blocking=True)
        head.reset_metrics()  # Keras 3 *_on_batch metrics are cumulative; we want per-batch values
        if train:
            r = head.train_on_batch(f, y, return_dict=True)
        else:
            r = head.test_on_batch(f, y, return_dict=True)
        bs = len(x)
        tot_loss += float(r["loss"]) * bs
        tot_acc += float(r["accuracy"]) * bs
        n += bs
    return tot_loss / n, tot_acc / n


def predict_proba(base, head, loader):
    probs, ys = [], []
    for x, y in loader:
        probs.append(np.asarray(head.predict_on_batch(extract(base, x))))
        ys.append(y.numpy().argmax(1))
    return np.concatenate(probs), np.concatenate(ys)


def compute_metrics(y_true, prob, n_classes):
    y_pred = prob.argmax(1)
    m = {"accuracy": float((y_pred == y_true).mean())}
    for avg in ("macro", "weighted"):
        m[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"auc_{avg}"] = roc_auc_score(y_true, prob, multi_class="ovr", average=avg, labels=list(range(n_classes)))
    return {k: float(v) for k, v in m.items()}


def plot_history(hist, name, out_png):
    ep = np.arange(1, len(hist["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(ep, hist["loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set(title=f"{name}: cross-entropy loss", xlabel="epoch", ylabel="loss")
    ax[1].plot(ep, 1 - np.array(hist["accuracy"]), label="train")
    ax[1].plot(ep, 1 - np.array(hist["val_accuracy"]), label="validation")
    ax[1].set(title=f"{name}: classification error", xlabel="epoch", ylabel="error (1 - accuracy)")
    best = int(np.argmin(hist["val_loss"])) + 1
    for a in ax:
        a.axvline(best, color="gray", ls="--", lw=1, label=f"best epoch ({best})")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data", help="folder containing the train/test folders (auto-detect)")
    ap.add_argument("--train", default="Data/seg_train/seg_train", help="train folder (one sub-folder per class)")
    ap.add_argument("--test", default="Data/seg_test", help="test folder (one sub-folder per class)")
    ap.add_argument("--models", nargs="+", default=list(BACKBONES))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed()

    if args.train and args.test:
        train_dir, test_dir = Path(args.train), Path(args.test)
    else:
        train_dir, test_dir = find_split_dirs(args.data)
    paths, labels, classes = list_images(train_dir)
    test_paths, test_labels, _ = list_images(test_dir, classes)
    n_classes = len(classes)
    # 20% of EACH class as validation (stratified random split)
    tr_p, va_p, tr_y, va_y = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=SEED)
    info = {"train_dir": str(train_dir), "test_dir": str(test_dir), "classes": classes,
            "n_train": len(tr_p), "n_val": len(va_p), "n_test": len(test_paths)}
    print(json.dumps(info, indent=2))
    (out / "data_info.json").write_text(json.dumps(info, indent=2))

    all_metrics = {}
    if (out / "metrics.json").exists():
        all_metrics = json.loads((out / "metrics.json").read_text())

    for name in args.models:
        set_seed()
        mode = BACKBONES[name][1]
        tr_aug = make_loader(tr_p, tr_y, n_classes, True, mode, args.batch, args.workers)
        tr_eval = make_loader(tr_p, tr_y, n_classes, False, mode, 32, args.workers)
        va_eval = make_loader(va_p, va_y, n_classes, False, mode, 32, args.workers)
        te_eval = make_loader(test_paths, test_labels, n_classes, False, mode, 32, args.workers)

        base, head, model = build_model(name, n_classes, l2=args.l2, lr=args.lr)
        ckpt = out / f"{name}_best_head.weights.h5"
        run = None
        if not args.no_wandb:
            import wandb
            run = wandb.init(project=WANDB_PROJECT, name=name, reinit="finish_previous",
                             config={**vars(args), "backbone": name, "n_classes": n_classes, "img_size": IMG_SIZE,
                                     "hidden": 256, "dropout": 0.2, **{k: v for k, v in info.items() if k.startswith("n_")}})

        print(f"\n===== {name}: trainable params = {sum(int(np.prod(w.shape)) for w in head.trainable_weights):,}"
              f" (frozen backbone params = {base.count_params():,}) =====", flush=True)
        hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        best, wait = np.inf, 0
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            loss, acc = run_epoch(base, head, tr_aug, train=True)
            vloss, vacc = run_epoch(base, head, va_eval, train=False)
            for k, v in zip(hist, (loss, acc, vloss, vacc)):
                hist[k].append(v)
            improved = vloss < best
            if improved:  # keep the parameters with the lowest validation error (loss)
                best, wait = vloss, 0
                head.save_weights(str(ckpt))
            else:
                wait += 1
            print(f"Epoch {ep}/{args.epochs} - {time.time() - t0:.0f}s - loss {loss:.4f} - acc {acc:.4f} - "
                  f"val_loss {vloss:.4f} - val_acc {vacc:.4f}{' *' if improved else ''}", flush=True)
            if run is not None:
                run.log({"epoch": ep, "loss": loss, "accuracy": acc, "error": 1 - acc, "val_loss": vloss,
                         "val_accuracy": vacc, "val_error": 1 - vacc, "best_val_loss": best})
            if wait >= args.patience:
                print(f"Early stopping at epoch {ep}; best epoch = {int(np.argmin(hist['val_loss'])) + 1}", flush=True)
                break
        head.load_weights(str(ckpt))  # restore the parameters with the lowest validation loss
        (out / f"{name}_history.json").write_text(json.dumps(hist))
        plot_history(hist, name, out / f"{name}_curves.png")

        res = {"best_epoch": int(np.argmin(hist["val_loss"])) + 1, "epochs_run": len(hist["loss"])}
        for split, loader in (("train", tr_eval), ("val", va_eval), ("test", te_eval)):
            prob, y = predict_proba(base, head, loader)
            res[split] = compute_metrics(y, prob, n_classes)
            np.save(out / f"{name}_{split}_prob.npy", prob)
            np.save(out / f"{name}_{split}_y.npy", y)
        all_metrics[name] = res
        (out / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
        print(json.dumps(res, indent=2))

        if run is not None:
            import wandb
            flat = {f"final/{s}/{k}": v for s in ("train", "val", "test") for k, v in res[s].items()}
            run.summary.update({**flat, "best_epoch": res["best_epoch"]})
            run.log({"curves": wandb.Image(str(out / f"{name}_curves.png"))})
            run.finish()
        del model, head, base
        torch.cuda.empty_cache()

    rows = []
    for name, r in all_metrics.items():
        for s in ("train", "val", "test"):
            rows.append({"model": name, "split": s, **r[s]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_table.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
