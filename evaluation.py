import numpy as np
import torch
import time
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    precision_score,
    recall_score,
    f1_score,
)


def calculate_latency_per_image(model, data_loader, device):
    model.eval()
    elapsed = 0
    count = 0
    with torch.no_grad():
        for batch in data_loader:
            x = batch["x"].to(device)
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            start = time.perf_counter()
            model(x)
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            elapsed += time.perf_counter() - start
            count += len(x)
    if not count:
        raise ValueError("Empty loader")
    return elapsed * 1000 / count


def calculate_throughput(model, data_loader, device):
    return 1000 / calculate_latency_per_image(model, data_loader, device)


def overall_accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


def average_accuracy(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    class_accuracies = (
        cm.diagonal()[cm.sum(axis=1) > 0] / cm.sum(axis=1)[cm.sum(axis=1) > 0]
    )
    return np.nanmean(class_accuracies)


def kappa_coefficient(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred)


def calculate_f1_precision_recall(y_true, y_pred):
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    return f1, precision, recall


def count_model_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000


def calculate_gflops(model, dataset, device):
    from thop import profile
    from copy import deepcopy

    sample = dataset[0]["x"].unsqueeze(0).to(device)
    macs, _ = profile(
        deepcopy(model).to(device).eval(), inputs=(sample,), verbose=False
    )
    return 2 * macs / 1e9


def evaluate_model(model, test_dataset, test_indices, y, device):
    model.to(device).eval()
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=32, shuffle=False
    )
    with torch.no_grad():
        y_pred = torch.cat(
            [
                model(batch["x"].to(device))["logits"].argmax(-1).cpu()
                for batch in test_loader
            ]
        ).numpy()
    y_true = np.asarray(y)[test_indices]
    # Calculate metrics
    oa = overall_accuracy(y_true, y_pred)
    aa = average_accuracy(y_true, y_pred)
    kappa = kappa_coefficient(y_true, y_pred)
    f1, precision, recall = calculate_f1_precision_recall(y_true, y_pred)

    # Performance metrics
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=32, shuffle=False
    )
    latency = calculate_latency_per_image(model, test_loader, device)
    throughput = 1000 / latency
    params = count_model_parameters(model)

    try:
        gflops = calculate_gflops(model, test_dataset, device)
    except (ImportError, RuntimeError, TypeError, AttributeError):
        gflops = None

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    results = {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "latency": latency,
        "throughput": throughput,
        "params": params,
        "gflops": gflops,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }

    return results


def print_results(results):
    """Print evaluation results"""
    print("\n" + "=" * 50)
    print("Classification Metrics")
    print("=" * 50)
    print(f"Overall Accuracy (OA):     {results['oa']:.4f}")
    print(f"Average Accuracy (AA):      {results['aa']:.4f}")
    print(f"Kappa Coefficient:          {results['kappa']:.4f}")
    print(f"F1 Score (weighted):         {results['f1']:.4f}")
    print(f"Precision (weighted):        {results['precision']:.4f}")
    print(f"Recall (weighted):           {results['recall']:.4f}")
    print("=" * 50)

    print("\n" + "=" * 50)
    print("Performance Metrics")
    print("=" * 50)
    print(f"Latency per image:          {results['latency']:.4f} ms")
    print(f"Throughput:                  {results['throughput']:.2f} samples/sec")
    print(f"Model Parameters:            {results['params']:.2f} M")
    if results["gflops"] is not None:
        print(f"Estimated GFLOPs (THOP) {results['gflops']:.6f}")
    print(
        classification_report(
            results["y_true"], results["y_pred"], digits=4, zero_division=0
        )
    )
