#!/usr/bin/env python3
"""Benchmark pruned MLP weights in dense and sparse representations.

The input bundle is a torch file containing either:
  {"weights": {name: [out, in] tensor}, "biases": {name: tensor},
   "x": [examples, in], "y": [examples]} 
or a tuple ``(weights, biases, x, y)``.  ``y`` may be omitted when measuring
correctness and latency only.  The script never overwrites project results;
its output defaults to ``/tmp/weight_format_benchmark.csv``.

Example:
    python scripts/benchmark_weight_formats.py --bundle mlp_bundle.pt \
        --output reports/weight_format_benchmark.csv

Use ``--smoke`` to validate the harness without a dataset or checkpoint.
"""

import argparse
import csv
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.conversion.weight_pruning import (global_magnitude_masks,
    random_masks, topk_per_neuron_masks)
from src.measurement.cost_model import (coo_bytes, csr_bytes, dense_bytes,
    dense_mask_bytes)


FORMATS = ("dense", "dense_mask", "coo", "csr", "adjacency_list")
METHODS = ("magnitude", "topk_per_neuron", "random")


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _load_bundle(path: Path):
    bundle = torch.load(str(path), map_location="cpu")
    if isinstance(bundle, dict) and "weights" in bundle:
        weights = bundle["weights"]
        biases = bundle.get("biases", {})
        x = bundle["x"]
        y = bundle.get("y")
    elif isinstance(bundle, (tuple, list)) and len(bundle) >= 3:
        weights, biases, x = bundle[:3]
        y = bundle[3] if len(bundle) > 3 else None
    else:
        raise ValueError("bundle must contain weights, biases, x, and optional y")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must be a non-empty dictionary")
    names = list(weights.keys())
    arrays = [np.asarray(_as_numpy(weights[name]), dtype=np.float64) for name in names]
    bias_arrays = [np.asarray(_as_numpy(biases.get(name, np.zeros(a.shape[0]))), dtype=np.float64)
                   for name, a in zip(names, arrays)]
    inputs = np.asarray(_as_numpy(x), dtype=np.float64)
    labels = None if y is None else np.asarray(_as_numpy(y)).reshape(-1)
    return names, arrays, bias_arrays, inputs, labels


def _make_smoke_bundle(seed: int = 0):
    rng = np.random.RandomState(seed)
    names = ["fc1", "fc2", "fc3"]
    weights = [rng.randn(12, 16), rng.randn(8, 12), rng.randn(4, 8)]
    biases = [rng.randn(12), rng.randn(8), rng.randn(4)]
    inputs = rng.randn(32, 16)
    return names, weights, biases, inputs, None


def _masks(weights, method, sparsity, seed):
    if method == "magnitude":
        return global_magnitude_masks(weights, sparsity)
    if method == "topk_per_neuron":
        return topk_per_neuron_masks(weights, sparsity)
    return random_masks(weights, sparsity, seed=seed)


def _dense_forward(weights, biases, x):
    value = np.asarray(x, dtype=np.float64)
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        value = value.dot(weight.T) + bias
        if index < len(weights) - 1:
            value = np.maximum(value, 0.0)
    return value


def _coo_matrix(weight):
    rows, cols = np.nonzero(weight)
    return rows.astype(np.int64), cols.astype(np.int64), weight[rows, cols].astype(np.float64)


def _coo_matmul(rep, x):
    rows, cols, values, shape = rep
    out = np.zeros((shape[0], x.shape[1]), dtype=np.float64)
    np.add.at(out, rows, values[:, None] * x[cols])
    return out


def _csr_matrix(weight):
    rows, cols = np.nonzero(weight)
    values = weight[rows, cols].astype(np.float64)
    row_ptr = np.zeros(weight.shape[0] + 1, dtype=np.int64)
    np.add.at(row_ptr, rows + 1, 1)
    row_ptr = np.cumsum(row_ptr)
    return row_ptr, cols.astype(np.int64), values, weight.shape


def _csr_matmul(rep, x):
    row_ptr, cols, values, shape = rep
    out = np.zeros((shape[0], x.shape[1]), dtype=np.float64)
    for row in range(shape[0]):
        start, end = row_ptr[row], row_ptr[row + 1]
        if start != end:
            out[row] = (values[start:end, None] * x[cols[start:end]]).sum(axis=0)
    return out


def _list_matrix(weight):
    rows, cols = np.nonzero(weight)
    adjacency = {i: [] for i in range(weight.shape[0])}
    for row, col in zip(rows.tolist(), cols.tolist()):
        adjacency[row].append((weight[row, col], col))
    return adjacency, weight.shape


def _list_matmul(rep, x):
    adjacency, shape = rep
    out = np.zeros((shape[0], x.shape[1]), dtype=np.float64)
    for row in range(shape[0]):
        for value, col in adjacency[row]:
            out[row] += value * x[col]
    return out


def _build_representations(weights, masks):
    masked = [np.where(mask, weight, 0.0) for weight, mask in zip(weights, masks)]
    reps = {"dense": masked,
            "dense_mask": list(zip(weights, masks)),
            "coo": [_coo_matrix(weight) + (weight.shape,) for weight in masked],
            "csr": [_csr_matrix(weight) for weight in masked],
            "adjacency_list": [_list_matrix(weight) for weight in masked]}
    return masked, reps


def _forward_format(reps, fmt, biases, x):
    value = np.asarray(x, dtype=np.float64)
    for index, bias in enumerate(biases):
        if fmt == "dense":
            value = value.dot(reps[index].T)
        elif fmt == "dense_mask":
            weight, mask = reps[index]
            value = value.dot((weight * mask).T)
        else:
            # Sparse representations are stored as (out, in); transpose the
            # batch to (in, batch) for their row-wise matvec kernels.
            matmul = {"coo": _coo_matmul, "csr": _csr_matmul,
                      "adjacency_list": _list_matmul}[fmt]
            value = matmul(reps[index], value.T).T
        value = value + bias
        if index < len(biases) - 1:
            value = np.maximum(value, 0.0)
    return value


def _measure(callable_fn, warmups, repeats):
    for _ in range(warmups):
        callable_fn()
    times = []
    tracemalloc.start()
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            callable_fn()
            times.append((time.perf_counter() - start) * 1000.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return float(np.median(times)), float(np.percentile(times, 95)), int(peak)


def _parse_csv_values(value, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def run(args):
    if args.smoke:
        names, weights, biases, inputs, labels = _make_smoke_bundle(args.seed)
    else:
        names, weights, biases, inputs, labels = _load_bundle(Path(args.bundle))
    if inputs.ndim != 2 or inputs.shape[1] != weights[0].shape[1]:
        raise ValueError("x must have shape (examples, first_layer_input_size)")
    methods = _parse_csv_values(args.methods, str)
    sparsities = _parse_csv_values(args.sparsities, float)
    formats = _parse_csv_values(args.formats, str)
    batch_sizes = _parse_csv_values(args.batch_sizes, int)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "dataset", "method", "sparsity", "format", "batch_size",
                  "accuracy", "max_output_error", "prediction_match_rate",
                  "median_latency_ms", "p95_latency_ms", "structural_bytes",
                  "peak_python_allocated_bytes", "energy_joules", "conversion_time_ms",
                  "seed", "device"]
    all_rows = []
    for method in methods:
        for sparsity in sparsities:
            start_conversion = time.perf_counter()
            masks = _masks(weights, method, sparsity, args.seed)
            masked, representations = _build_representations(weights, masks)
            conversion_ms = (time.perf_counter() - start_conversion) * 1000.0
            total_weights = sum(weight.size for weight in weights)
            nnz = sum(int(mask.sum()) for mask in masks)
            row_pointers = sum(weight.shape[0] + 1 for weight in weights)
            dense_storage = dense_bytes(total_weights, 1, 4)
            structural = {"dense": dense_storage,
                          "dense_mask": dense_mask_bytes(total_weights, 1, 4, 1),
                          "coo": coo_bytes(nnz, 4, 8),
                          "csr": int(nnz * (8 + 4) + row_pointers * 8),
                          "adjacency_list": coo_bytes(nnz, 4, 8)}
            reference = _dense_forward(masked, biases, inputs)
            reference_predictions = np.argmax(reference, axis=1)
            for batch_size in batch_sizes:
                batches = [inputs[start:start + batch_size]
                           for start in range(0, len(inputs), batch_size)]
                for fmt in formats:
                    def forward_all():
                        return np.concatenate([_forward_format(representations[fmt], fmt,
                                                               biases, batch) for batch in batches], axis=0)
                    predictions = forward_all()
                    median, p95, peak = _measure(forward_all, args.warmups, args.repeats)
                    predicted_classes = np.argmax(predictions, axis=1)
                    accuracy = float(np.mean(predicted_classes == labels)) if labels is not None else float("nan")
                    all_rows.append({"model": args.model, "dataset": args.dataset,
                        "method": method, "sparsity": sparsity, "format": fmt,
                        "batch_size": batch_size, "accuracy": accuracy,
                        "max_output_error": float(np.max(np.abs(predictions - reference))),
                        "prediction_match_rate": float(np.mean(predicted_classes == reference_predictions)),
                        "median_latency_ms": median, "p95_latency_ms": p95,
                        "structural_bytes": structural[fmt],
                        "peak_python_allocated_bytes": peak,
                        # Energy requires platform instrumentation and is
                        # intentionally left blank rather than estimated.
                        "energy_joules": float("nan"),
                        "conversion_time_ms": conversion_ms, "seed": args.seed,
                        "device": "cpu"})
                    print("{} {}% {} batch={} median={:.3f} ms error={:.2e}".format(
                        method, int(sparsity * 100), fmt, batch_size, median,
                        all_rows[-1]["max_output_error"]))
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print("wrote {} ({} rows)".format(output_path, len(all_rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="torch bundle containing weights, biases, x, and y")
    parser.add_argument("--output", default="/tmp/weight_format_benchmark.csv")
    parser.add_argument("--model", default="LeNet-300-100")
    parser.add_argument("--dataset", default="Fashion-MNIST")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--sparsities", default="0.5,0.8,0.9,0.95,0.99")
    parser.add_argument("--formats", default=",".join(FORMATS))
    parser.add_argument("--batch-sizes", default="1,8,128")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not args.bundle:
        parser.error("--bundle is required unless --smoke is used")
    run(args)


if __name__ == "__main__":
    main()
