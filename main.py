import numpy as np
import torch
import scipy.io
from scipy.ndimage import maximum_filter
import h5py
import os
import argparse
import json, random, tempfile, platform
from pathlib import Path
import datetime
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

from model import BCGFormer
from evaluation import count_model_parameters, calculate_gflops

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════


def _load_mat(file_path):
    """Load a .mat file with fallback between scipy and h5py."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if h5py.is_hdf5(file_path):
        with h5py.File(file_path, "r") as f:
            keys = [
                k for k in f if isinstance(f[k], h5py.Dataset) and not k.startswith("#")
            ]
        return file_path, keys, "h5py"
    mat = scipy.io.loadmat(file_path)
    return mat, [k for k in mat if not k.startswith("__")], "scipy"


def _get_array(obj, key, fmt):
    if fmt == "scipy":
        return np.asarray(obj[key])
    with h5py.File(obj, "r") as f:
        d = f[key]
        return d[()].T if "MATLAB_class" in d.attrs else d[()]


def pick(keys, candidates):
    matches = [k for k in keys if k in candidates]
    if len(keys) == 1:
        return keys[0]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous MAT variables {keys}. Supply one array per file.")
    return matches[0]


def mask_array(a):
    if (
        a.ndim != 2
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a > np.iinfo(np.int32).max).any()
        or (a != np.floor(a)).any()
        or not a.any()
    ):
        raise ValueError("Expected nonempty 2D mask with nonnegative integer class IDs")
    return a.astype(np.int32)


def load_dataset(image_file, gt_file):
    """Return (H x W x C image, H x W ground_truth)."""
    _POSSIBLE_IMG = [
        "ori_data",
        "houston",
        "Houston",
        "Houston13",
        "data",
        "image",
        "HSI",
        "paviaU",
        "PaviaU",
        "pavia",
        "Pavia",
        "salinas",
        "Salinas",
        "salinas_corrected",
        "Salinas_corrected",
        "indian_pines",
        "Indian_pines",
        "indiana_pines",
        "Indiana_pines",
        "WHU_Hi_HongHu",
        "WHU_Hi_HanChuan",
        "WHU_Hi_LongKou",
    ]
    _POSSIBLE_GT = [
        "map",
        "houston_gt",
        "Houston_gt",
        "Houston13_7gt",
        "gt",
        "ground_truth",
        "label",
        "paviaU_gt",
        "PaviaU_gt",
        "pavia_gt",
        "Pavia_gt",
        "salinas_gt",
        "Salinas_gt",
        "indian_pines_gt",
        "Indian_pines_gt",
        "indiana_pines_gt",
        "Indiana_pines_gt",
        "WHU_Hi_HongHu_gt",
        "WHU_Hi_HanChuan_gt",
        "WHU_Hi_LongKou_gt",
    ]

    img_mat, img_keys, img_fmt = _load_mat(image_file)
    gt_mat, gt_keys, gt_fmt = _load_mat(gt_file)

    img_key = pick(img_keys, _POSSIBLE_IMG)
    gt_key = pick(gt_keys, _POSSIBLE_GT)
    image = _get_array(img_mat, img_key, img_fmt)
    gt = _get_array(gt_mat, gt_key, gt_fmt)

    gt = mask_array(gt)
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim == 3 and image.shape[:2] != gt.shape and image.shape[1:] == gt.shape:
        image = image.transpose(1, 2, 0)
    image = image.astype(np.float32, copy=False)
    if image.ndim != 3 or image.shape[:2] != gt.shape or not np.isfinite(image).all():
        raise ValueError(f"Invalid image {image.shape} for mask {gt.shape}")
    return image, gt


# ══════════════════════════════════════════════════════════════════════════════
# HOUSTON 2013 — OFFICIAL FIXED SPLIT
# ══════════════════════════════════════════════════════════════════════════════


def load_houston_official_split(gt_train_file, gt_test_file):
    """
    Houston 2013 GRSS Data Fusion Contest official split.
    Requires two separate ground-truth files:
      Houston13_7gt.mat        → training labels  (2832 labeled pixels)
      Houston13_7gt_test.mat   → test labels      (12197 labeled pixels)
    Both files cover the same 349×1905 spatial extent; unlabeled pixels = 0.
    """

    def load_gt(path):
        mat, keys, fmt = _load_mat(path)
        _GT = [
            "map",
            "houston_gt",
            "Houston_gt",
            "Houston13_7gt",
            "Houston13_7gt_test",
            "gt",
            "ground_truth",
            "label",
        ]
        return mask_array(_get_array(mat, pick(keys, _GT), fmt))

    gt_tr = load_gt(gt_train_file)
    gt_te = load_gt(gt_test_file)

    if gt_tr.shape != gt_te.shape or np.any((gt_tr != 0) & (gt_te != 0)):
        raise ValueError("Houston masks must have matching shapes and disjoint centers")
    train_coords = np.argwhere(gt_tr != 0)
    test_coords = np.argwhere(gt_te != 0)

    label_encoder = LabelEncoder()
    train_y = label_encoder.fit_transform(gt_tr[train_coords[:, 0], train_coords[:, 1]])
    test_y = label_encoder.transform(gt_te[test_coords[:, 0], test_coords[:, 1]])

    print(
        f"[Houston official split] "
        f"Train: {len(train_coords)} | Test: {len(test_coords)} | "
        f"Classes: {len(label_encoder.classes_)}"
    )
    return train_coords, train_y, test_coords, test_y, label_encoder


# ══════════════════════════════════════════════════════════════════════════════
# GENERIC SPATIAL-SAFE SPLIT  (Pavia / Indiana / Salinas)
# ══════════════════════════════════════════════════════════════════════════════


def spatial_safe_split(
    ground_truth, train_samples_per_class=200, window_size=5, random_state=0
):
    """
    Choose up to N spaced training centers per class. Remaining centers
    are test candidates. Patch footprints may overlap.
    """
    rng = np.random.default_rng(random_state)
    half = window_size // 2

    labeled = np.argwhere(ground_truth != 0)
    labels = ground_truth[labeled[:, 0], labeled[:, 1]]
    le = LabelEncoder()
    y = le.fit_transform(labels)

    train_coords, train_y_list = [], []
    test_coords, test_y_list = [], []

    for cls in np.unique(y):
        mask = y == cls
        coords = labeled[mask]
        ys_cls = y[mask]
        order = rng.permutation(len(coords))
        coords = coords[order]
        ys_cls = ys_cls[order]

        chosen = []
        for i in range(len(coords)):
            if len(chosen) >= train_samples_per_class:
                break
            cr, cc = coords[i]
            too_close = any(
                abs(cr - coords[j][0]) <= half and abs(cc - coords[j][1]) <= half
                for j in chosen
            )
            if not too_close:
                chosen.append(i)

        chosen_set = set(chosen)
        train_coords.extend(coords[list(chosen_set)].tolist())
        train_y_list.extend(ys_cls[list(chosen_set)].tolist())
        rest = [i for i in range(len(coords)) if i not in chosen_set]
        test_coords.extend(coords[rest].tolist())
        test_y_list.extend(ys_cls[rest].tolist())

    train_arr = np.array(train_coords)
    test_arr = np.array(test_coords)
    train_y = np.array(train_y_list)
    test_y = np.array(test_y_list)

    print(
        f"[split seed={random_state}] "
        f"Classes: {len(np.unique(y))} | "
        f"Train: {len(train_arr)} (~{len(train_arr)//len(np.unique(y))}/cls) | "
        f"Test: {len(test_arr)}"
    )

    if len(test_arr) == 0:
        raise ValueError(
            "Zero test samples. Reduce train_samples_per_class or window_size."
        )

    return train_arr, train_y, test_arr, test_y, le


# ══════════════════════════════════════════════════════════════════════════════
# PATCH EXTRACTION & NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════


def extract_patches(image_data, coords, window_size=5):
    """Extract H×W×C patches centred on (row, col) coordinates."""
    half = window_size // 2
    padded = np.pad(image_data, ((half, half), (half, half), (0, 0)), mode="reflect")
    patches = np.stack(
        [padded[r : r + window_size, c : c + window_size, :] for r, c in coords]
    )  # N × H × W × C
    return patches


def normalize(train_patches, test_patches):
    """Min-max normalisation using train statistics only."""
    mn = train_patches.min()
    mx = train_patches.max()
    train_patches = (train_patches - mn) / (mx - mn + 1e-8)
    test_patches = (test_patches - mn) / (mx - mn + 1e-8)
    return train_patches, test_patches


# ══════════════════════════════════════════════════════════════════════════════
# DATASET & COLLATOR
# ══════════════════════════════════════════════════════════════════════════════


class HyperspectralDataset(Dataset):
    def __init__(self, patches, labels):
        # patches: N × H × W × C  →  store as N × C × H × W
        self.patches = torch.tensor(patches.transpose(0, 3, 1, 2), dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"x": self.patches[idx], "labels": self.labels[idx]}


class PatchStream(Dataset):
    """Read test patches on demand to bound host memory."""

    def __init__(self, image, coords, labels, bounds, size):
        h = size // 2
        self.image = np.pad(image, ((h, h), (h, h), (0, 0)), mode="reflect")
        self.coords, self.labels, self.bounds, self.size = coords, labels, bounds, size

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        r, c = self.coords[index]
        lo, hi = self.bounds
        patch = self.image[r : r + self.size, c : c + self.size]
        return {
            "x": torch.from_numpy(((patch - lo) / (hi - lo + 1e-8)).transpose(2, 0, 1)),
            "labels": int(self.labels[index]),
        }


def filter_test(shape, train, test, labels, size, strict):
    centers = np.zeros(shape, dtype=bool)
    centers[tuple(train.T)] = True
    nearby = maximum_filter(centers, size=2 * size - 1, mode="constant")
    shared = nearby[tuple(test.T)]
    keep = ~shared if strict else np.ones(len(test), dtype=bool)
    if not keep.any() or len(np.unique(labels[keep])) != len(np.unique(labels)):
        raise ValueError(
            "Buffer removes a test class. Reduce training density or use a spatial block split."
        )
    return test[keep], labels[keep], float(shared[keep].mean()), int((~keep).sum())


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  (pure PyTorch — no HuggingFace Trainer)
# ══════════════════════════════════════════════════════════════════════════════


def train_model(
    model, train_dataset, device, epochs=50, batch_size=32, lr=3e-4, weight_decay=1e-2
):
    """
    Training loop with:
    - AdamW optimiser
    - Cosine LR schedule with 10% linear warmup
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.device(device).type == "cuda",
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(epochs):
        # ── Train ──────────────────────────────────────────────
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            out = model(x, labels)
            loss = out["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    return model


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════


def evaluate(model, test_dataset, device, batch_size=64, output=None):
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.device(device).type == "cuda",
    )
    model.eval()
    all_preds, all_true = [], []

    # Latency measurement on first batch
    latency_ms = None
    with torch.no_grad():
        for i, batch in enumerate(loader):
            x = batch["x"].to(device)
            labels = batch["labels"]
            if i == 0:
                # Warm-up (50 iterations to stabilize GPU)
                for _ in range(50):
                    _ = model(x)
                    if x.is_cuda:
                        torch.cuda.synchronize(x.device)

                # Measure multiple times and take median
                times = []
                for _ in range(100):
                    t0 = time.perf_counter()
                    _ = model(x)
                    if x.is_cuda:
                        torch.cuda.synchronize(x.device)
                    times.append((time.perf_counter() - t0) * 1000)

                latency_ms = np.median(times) / x.size(0)

            out = model(x)
            preds = out["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(labels.numpy())

    all_true = np.array(all_true)
    all_preds = np.array(all_preds)

    if output is not None:
        np.savez_compressed(output, truth=all_true, prediction=all_preds)
    oa = accuracy_score(all_true, all_preds)
    aa = np.mean(
        [
            accuracy_score(all_true[all_true == c], all_preds[all_true == c])
            for c in np.unique(all_true)
        ]
    )
    k = cohen_kappa_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds, average="weighted", zero_division=0)
    pr = precision_score(all_true, all_preds, average="weighted", zero_division=0)
    rc = recall_score(all_true, all_preds, average="weighted", zero_division=0)
    thr = 1000.0 / latency_ms if latency_ms else 0.0

    return dict(
        oa=oa,
        aa=aa,
        kappa=k,
        f1=f1,
        precision=pr,
        recall=rc,
        latency=latency_ms,
        throughput=thr,
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION MAP
# ══════════════════════════════════════════════════════════════════════════════


def generate_classification_map(
    model,
    image_data,
    ground_truth,
    device,
    bounds,
    classes,
    window_size=5,
    batch_size=256,
    save_path="./visualizations",
    dataset_name="dataset",
    run=0,
):
    H, W, _ = image_data.shape
    half = window_size // 2
    padded = np.pad(image_data, ((half, half), (half, half), (0, 0)), mode="reflect")

    all_coords = np.argwhere(ground_truth != 0)
    mn, mx = bounds

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(all_coords), batch_size):
            patches = np.stack(
                [
                    padded[r : r + window_size, c : c + window_size]
                    for r, c in all_coords[i : i + batch_size]
                ]
            )
            x = torch.from_numpy(
                ((patches - mn) / (mx - mn + 1e-8)).transpose(0, 3, 1, 2)
            ).to(device)
            out = model(x)
            pred = out["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(pred)
    all_preds = np.array(all_preds)

    pred_map = np.zeros((H, W), dtype=np.int32)
    gt_map = np.zeros((H, W), dtype=np.int32)
    for idx, (r, c) in enumerate(all_coords):
        pred_map[r, c] = all_preds[idx] + 1
        gt_map[r, c] = np.searchsorted(classes, ground_truth[r, c]) + 1

    num_classes = len(classes)

    base_colors = [
        "#000000",
        "#e6194b",
        "#3cb44b",
        "#ffe119",
        "#4363d8",
        "#f58231",
        "#911eb4",
        "#42d4f4",
        "#f032e6",
        "#bfef45",
        "#fabed4",
        "#469990",
        "#dcbeff",
        "#9A6324",
        "#fffac8",
        "#800000",
        "#aaffc3",
        "#808000",
        "#ffd8b1",
        "#000075",
        "#a9a9a9",
    ]
    while len(base_colors) <= num_classes:
        np.random.seed(len(base_colors))
        base_colors.append("#%06x" % np.random.randint(0, 0xFFFFFF))

    cmap = mcolors.ListedColormap(base_colors[: num_classes + 1])
    bounds = np.arange(-0.5, num_classes + 1.5, 1)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].imshow(gt_map, cmap=cmap, norm=norm, interpolation="nearest")
    axes[0].set_title("Ground Truth", fontsize=13, fontweight="bold", pad=8)
    axes[0].axis("off")
    im1 = axes[1].imshow(pred_map, cmap=cmap, norm=norm, interpolation="nearest")
    axes[1].set_title("BCGFormer Prediction", fontsize=13, fontweight="bold", pad=8)
    axes[1].axis("off")

    cbar = fig.colorbar(
        im1,
        ax=axes,
        orientation="vertical",
        fraction=0.02,
        pad=0.02,
        ticks=np.arange(0, num_classes + 1),
    )
    cbar.ax.set_yticklabels(
        ["Background"] + [f"Class {i}" for i in classes], fontsize=8
    )

    plt.suptitle(
        f"{dataset_name.upper()} — Test Centers (Run {run + 1})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    os.makedirs(save_path, exist_ok=True)
    out_path = os.path.join(
        save_path, f"classmap_bcgformer_{dataset_name}_run{run + 1}.png"
    )
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[classmap] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL BUILDER
# ══════════════════════════════════════════════════════════════════════════════


def build_model(
    num_channels, num_classes, window_size, *, depth=3, label_smoothing=0.1
):
    return BCGFormer(
        image_size=window_size,
        num_channels=num_channels,
        num_classes=num_classes,
        embed_dim=64,
        depth=depth,
        label_smoothing=label_smoothing,
        num_heads=4,
        mlp_ratio=2.0,
    )


def model_from_checkpoint(state):
    """Restore final.pt, including earlier two-block checkpoints without metadata."""
    weights = state["state_dict"]
    depth = len({k.split(".")[1] for k in weights if k.startswith("blocks.")})
    model = build_model(
        state["channels"],
        len(state["classes"]),
        state["window_size"],
        depth=state.get("depth", depth),
        label_smoothing=state.get("label_smoothing", 0.0),
    )
    model.load_state_dict(weights, strict=True)
    return model.eval()


# ══════════════════════════════════════════════════════════════════════════════
# RESULT SAVING
# ══════════════════════════════════════════════════════════════════════════════


def save_results(
    model_name,
    data_name,
    agg,
    model_params,
    gflops,
    avg_train_time,
    save_path,
    runs,
    split,
    epochs,
):
    os.makedirs(save_path, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_path, f"results_{model_name}_{data_name}.txt")
    with open(path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Dataset: {data_name}\n")
        f.write(f"Timestamp: {ts}\n")
        f.write(f"Parameters: {model_params:.2f} M\n")
        f.write(f"Estimated GFLOPs (THOP): {gflops:.4f}\n")
        f.write(f"Avg Training Time: {avg_train_time:.2f} seconds\n")
        f.write(
            f"Protocol: {runs} runs, {split}, final epoch {epochs}, train-stats normalisation\n\n"
        )
        f.write(f"=== RESULTS (mean ± std over {runs} runs) ===\n")
        for key, label in [
            ("oa", "Overall Accuracy"),
            ("aa", "Average Accuracy"),
            ("kappa", "Kappa"),
            ("f1", "F1"),
            ("precision", "Precision"),
            ("recall", "Recall"),
        ]:
            m, s = agg[key]
            f.write(f"{label}: {m:.4f} ± {s:.4f}\n")
        f.write(
            f"Mean fraction of test patches sharing training pixels: {agg['overlap'][0]:.4f}\n"
        )
        f.write(f"Latency per sample (batched): {agg['latency'][0]:.4f} ms\n")
        f.write(f"Throughput: {agg['throughput'][0]:.2f} samples/sec\n")
    print(f"[saved] {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="houston",
        choices=[
            "pavia",
            "houston",
            "houston18",
            "houston18_20class",
            "salinas",
            "indiana",
            "honghu",
            "hanchuan",
            "longkou",
        ],
    )
    parser.add_argument("--train_samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--save_path", type=str, default="./results_avg")
    # Houston fixed split files (both required)
    parser.add_argument(
        "--houston_train_gt",
        type=str,
        default="./dataset/Houston13_7gt.mat",
        help="Houston 2013 official TRAIN ground truth",
    )
    parser.add_argument(
        "--houston_test_gt",
        type=str,
        default="./dataset/Houston13_7gt_test.mat",
        help="Houston 2013 official TEST ground truth",
    )
    parser.add_argument(
        "--save_maps",
        action="store_true",
        help="Save classification maps after the last run",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--disjoint",
        action="store_true",
        help="Remove overlapping test patches for a separate sensitivity analysis",
    )
    parser.add_argument("--image", help="Override image MAT path")
    parser.add_argument(
        "--gt", help="Override label MAT path (training mask for Houston)"
    )
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if (
        not np.isfinite(args.lr)
        or args.lr <= 0
        or not 0 <= args.seed <= 2**32 - args.num_runs
    ):
        parser.error("Invalid learning rate or seed range")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if min(args.epochs, args.num_runs, args.batch_size, args.train_samples) < 1:
        parser.error("Epochs, runs, batch size and train samples must be positive")

    # ── Dataset paths ──────────────────────────────────────────────────────────
    dataset_files = {
        "pavia": ("./dataset/PaviaU.mat", "./dataset/PaviaU_gt.mat"),
        "houston": ("./dataset/Houston13.mat", args.houston_train_gt),
        "houston18": ("./dataset/Houston18.mat", "./dataset/Houston18_gt.mat"),
        "houston18_20class": (
            "./dataset/Houston18/Houston_data.mat",
            "./dataset/Houston18/Houston_gt.mat",
        ),
        "salinas": ("./dataset/Salinas.mat", "./dataset/Salinas_gt.mat"),
        "indiana": ("./dataset/Indian_pines.mat", "./dataset/Indian_pines_gt.mat"),
        "honghu": (
            "./dataset/WHU/WHU-Hi-HongHu/WHU_Hi_HongHu.mat",
            "./dataset/WHU/WHU-Hi-HongHu/WHU_Hi_HongHu_gt.mat",
        ),
        "hanchuan": (
            "./dataset/WHU/WHU-Hi-HanChuan/WHU_Hi_HanChuan.mat",
            "./dataset/WHU/WHU-Hi-HanChuan/WHU_Hi_HanChuan_gt.mat",
        ),
        "longkou": (
            "./dataset/WHU/WHU-Hi-LongKou/WHU_Hi_LongKou.mat",
            "./dataset/WHU/WHU-Hi-LongKou/WHU_Hi_LongKou_gt.mat",
        ),
    }

    window_size = 5

    image_file, gt_file = dataset_files[args.dataset]
    image_file, gt_file = args.image or image_file, args.gt or gt_file
    image_data, ground_truth = load_dataset(image_file, gt_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | Image: {image_data.shape} | "
        f"GT unique: {np.unique(ground_truth[ground_truth!=0])}"
    )

    # ── Determine split strategy ───────────────────────────────────────────────
    use_official_houston = args.dataset == "houston"
    if use_official_houston and not os.path.isfile(args.houston_test_gt):
        parser.error("Houston requires a separate --houston_test_gt mask")
    split = "Houston fixed" if use_official_houston else "random per class"
    if args.disjoint:
        split += " with buffered test subset"
    print(split)
    # ── Build a temporary model for param/FLOP counting ───────────────────────
    # Use first split to get num_channels / num_classes
    if use_official_houston:
        tr_c, tr_y, te_c, te_y, le = load_houston_official_split(
            gt_file, args.houston_test_gt
        )
        if len(np.unique(te_y)) != len(le.classes_):
            raise ValueError("Houston test mask is missing a training class")
    else:
        tr_c, tr_y, te_c, te_y, le = spatial_safe_split(
            ground_truth, args.train_samples, window_size, random_state=args.seed
        )

    num_classes = len(np.unique(tr_y))
    if num_classes < 2:
        raise ValueError("At least two classes are required for kappa")
    num_channels = image_data.shape[-1]

    tmp_model = build_model(num_channels, num_classes, window_size).to(device)
    model_params = count_model_parameters(tmp_model)
    gflops = float("nan")
    try:
        tr_p = extract_patches(image_data, tr_c[:64], window_size)
        tr_p, _ = normalize(tr_p, tr_p)
        tmp_ds = HyperspectralDataset(tr_p, tr_y[:64])
        gflops = calculate_gflops(tmp_model, tmp_ds, device)
    except Exception as e:
        print(f"[GFLOPs] Failed: {e}")

    print(
        f"\nModel: BCGFormer | Params: {model_params:.2f}M | Estimated GFLOPs (THOP): {gflops:.4f}"
    )
    print(f"Channels: {num_channels} | Classes: {num_classes}\n")

    # ══════════════════════════════════════════════════════════════════════════
    # TRAINING RUNS
    # ══════════════════════════════════════════════════════════════════════════
    all_results = []
    total_tr_time = 0.0
    NUM_RUNS = args.num_runs
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.dataset + "_", dir=args.save_path))
    print("Results", out)
    config = dict(
        vars(args),
        protocol=split,
        depth=len(tmp_model.blocks),
        label_smoothing=tmp_model.label_smoothing,
        image_file=image_file,
        gt_file=gt_file,
        window_size=window_size,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        python=platform.python_version(),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    )
    del tmp_model
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for run in range(NUM_RUNS):
        seed = args.seed + run
        print(f"Run {run+1}/{NUM_RUNS}, seed {seed}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        folder = out / f"seed_{seed}"
        folder.mkdir()
        if use_official_houston:
            # Official split — same every run, seed only affects model init
            train_coords, train_y, test_coords, test_y, _ = (tr_c, tr_y, te_c, te_y, le)
        else:
            train_coords, train_y, test_coords, test_y, _ = spatial_safe_split(
                ground_truth, args.train_samples, window_size, random_state=seed
            )

        test_coords, test_y, overlap, excluded = filter_test(
            ground_truth.shape,
            train_coords,
            test_coords,
            test_y,
            window_size,
            args.disjoint,
        )
        print(f"Shared test patches {overlap:.2%}, excluded {excluded}")
        if len(np.unique(test_y)) != num_classes:
            raise ValueError("Missing test class. Reduce --train_samples.")
        train_patches = extract_patches(image_data, train_coords, window_size)
        bounds = (train_patches.min(), train_patches.max())
        train_ds = HyperspectralDataset(
            (train_patches - bounds[0]) / (bounds[1] - bounds[0] + 1e-8), train_y
        )
        test_ds = PatchStream(image_data, test_coords, test_y, bounds, window_size)
        np.savez_compressed(
            folder / "split.npz",
            train=train_coords,
            test=test_coords,
            train_y=train_y,
            test_y=test_y,
            classes=le.classes_,
            bounds=bounds,
        )
        model = build_model(num_channels, num_classes, window_size).to(device)

        t0 = time.perf_counter()
        model = train_model(
            model,
            train_ds,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=1e-2,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tr_time = time.perf_counter() - t0
        total_tr_time += tr_time

        torch.save(
            dict(
                state_dict=model.state_dict(),
                depth=len(model.blocks),
                label_smoothing=model.label_smoothing,
                channels=int(num_channels),
                classes=le.classes_.tolist(),
                bounds=list(map(float, bounds)),
                window_size=window_size,
                epoch=args.epochs,
                seed=seed,
            ),
            folder / "final.pt",
        )
        results = evaluate(model, test_ds, device, output=folder / "predictions.npz")
        results.update(
            seed=seed,
            excluded=excluded,
            train_count=len(train_y),
            test_count=len(test_y),
            train_seconds=tr_time,
            timing_batch=min(len(test_y), 64),
            test_per_class=np.bincount(test_y).tolist(),
        )
        del test_ds
        results["overlap"] = overlap
        (folder / "metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )
        all_results.append(results)

        print(
            f"Test OA: {results['oa']:.4f} | "
            f"Kappa: {results['kappa']:.4f} | "
            f"Time: {tr_time:.1f}s"
        )

        if args.save_maps and run == NUM_RUNS - 1:
            map_gt = np.zeros_like(ground_truth)
            map_gt[tuple(test_coords.T)] = le.inverse_transform(test_y)
            generate_classification_map(
                model=model,
                image_data=image_data,
                ground_truth=map_gt,
                device=device,
                bounds=bounds,
                classes=le.classes_,
                window_size=window_size,
                batch_size=256,
                save_path=out,
                dataset_name=args.dataset,
                run=run,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # AGGREGATION & REPORTING
    # ══════════════════════════════════════════════════════════════════════════
    metrics = [
        "overlap",
        "oa",
        "aa",
        "kappa",
        "f1",
        "precision",
        "recall",
        "latency",
        "throughput",
    ]
    agg = {}
    for m in metrics:
        vals = np.array([r[m] for r in all_results])
        agg[m] = (float(vals.mean()), float(vals.std()))

    print(f"\n{'═'*50}")
    print(f"Model: BCGFormer | Dataset: {args.dataset} | Runs: {NUM_RUNS}")
    print(f"{'Metric':<14} {'Mean':>8} {'Std':>8}")
    print("─" * 32)
    for m in ["oa", "aa", "kappa", "f1", "precision", "recall"]:
        print(f"{m.upper():<14} {agg[m][0]:>8.4f} {agg[m][1]:>8.4f}")
    print(f"{'ms/sample':<14} {agg['latency'][0]:>8.4f}")
    print(f"{'THROUGHPUT':<14} {agg['throughput'][0]:>8.1f} samples/sec")
    print(f"{'═'*50}\n")

    save_results(
        "BCGFormer",
        args.dataset,
        agg,
        model_params,
        gflops,
        total_tr_time / NUM_RUNS,
        out,
        NUM_RUNS,
        split,
        args.epochs,
    )


if __name__ == "__main__":
    main()
