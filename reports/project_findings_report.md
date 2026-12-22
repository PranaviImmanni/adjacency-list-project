# Memory-Efficient Machine Learning Using Adjacency Lists

## Project Findings Report

**Student:** Pranavi Immanni  
**Course:** CS 180 Individual Studies  
**University:** San Jose State University  
**Professor:** William Andreopoulos  
**Date:** December 2026

## 1. Project Overview

This project investigates whether adjacency-list representations can replace dense matrices in machine-learning workloads while reducing memory usage and preserving model behavior.

The project includes:

- Matrix-to-adjacency-list conversion and round-trip correctness checks.
- Dense, COO, and CSR graph representations for graph convolutional networks (GCNs).
- Memory and runtime benchmarks across different graph sizes and sparsity levels.
- Neural-network weight pruning experiments using dense, masked, COO, CSR, and adjacency-list formats.
- Low-rank and threshold-based adjacency representations.

## 2. Main Research Question

Can sparse adjacency-list representations reduce memory usage without significantly changing model predictions, and what tradeoffs do they create in runtime and accuracy?

## 3. Summary of Main Findings

| Finding | Result |
|---|---|
| High sparsity | Adjacency lists can provide substantial memory savings. |
| Moderate sparsity | The list representation can use more memory than a dense matrix because of index/storage overhead. |
| Prediction preservation | Several graph conversions and sparse formats produced identical or nearly identical outputs to the dense version. |
| Runtime | The adjacency-list implementation was slower than dense computation in the CPU benchmark. |
| Pruned MLP | At 50% weight sparsity, accuracy was 88.05% and the prediction match rate was 100%. |
| Accuracy tradeoff | More aggressive pruning or thresholding reduced memory but also reduced accuracy. |

## 4. Memory Benchmark Results

The memory benchmark compared a dense matrix with an adjacency-list representation for graphs with different numbers of nodes and sparsity levels.

| Nodes | Sparsity | Edges | Dense memory (KB) | List memory (KB) | Memory saved |
|---:|---:|---:|---:|---:|---:|
| 50 | 50% | 1,233 | 9.77 | 14.45 | -47.96% |
| 50 | 80% | 475 | 9.77 | 5.57 | 43.00% |
| 50 | 95% | 117 | 9.77 | 1.37 | 85.96% |
| 100 | 50% | 5,008 | 39.06 | 58.69 | -50.24% |
| 100 | 80% | 2,049 | 39.06 | 24.01 | 38.53% |
| 100 | 95% | 496 | 39.06 | 5.81 | 85.12% |
| 250 | 50% | 31,300 | 244.14 | 366.80 | -50.24% |

### Interpretation

The adjacency list is most effective when the graph is highly sparse. At 95% sparsity, the benchmark saved approximately 85% of memory. At 50% sparsity, the adjacency list used more memory than the dense matrix, showing that sparse representations have indexing overhead.

![Memory curve](memory_curve.png)

## 5. Neural-Network Weight-Pruning Results

The MLP experiment used a pruned neural network and compared a pruned dense representation with an adjacency-list representation.

| Pruning method | Sparsity | Format | Batch size | Accuracy | Prediction match | Median latency (ms) |
|---|---:|---|---:|---:|---:|---:|
| Magnitude | 50% | Pruned dense | 1 | 88.05% | 100% | 105.03 |
| Magnitude | 50% | Adjacency list | 1 | 88.05% | 100% | 682.35 |
| Magnitude | 50% | Pruned dense | 32 | 88.05% | 100% | 9.74 |
| Magnitude | 50% | Adjacency list | 32 | 88.05% | 100% | 185.48 |
| Magnitude | 50% | Pruned dense | 256 | 88.05% | 100% | 4.18 |
| Magnitude | 50% | Adjacency list | 256 | 88.05% | 100% | 84.79 |
| Magnitude | 80% | Pruned dense | 1 | 78.52% | 100% | 120.60 |

### Interpretation

At 50% sparsity, the adjacency-list version produced the same accuracy and predictions as the pruned dense version. However, it was substantially slower in this CPU implementation. This demonstrates the central tradeoff of the project: lower storage requirements do not automatically produce faster computation.

## 6. Statistical Graph-Conversion Results

The statistical graph-conversion experiment converted neural-network weights into a graph representation using thresholds based on layer statistics.

| Threshold parameter | Accuracy | Dense accuracy | Accuracy change | Prediction match | Overall sparsity | Nonzero values |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 84.93% | 88.87% | -3.94 percentage points | 89.20% | 61.16% | 103,396 |
| 0.5 | 66.00% | 88.87% | -22.87 percentage points | 67.43% | 76.15% | 63,476 |
| 1.0 | 45.42% | 88.87% | -43.45 percentage points | 45.04% | 85.81% | 37,773 |
| 1.5 | 36.43% | 88.87% | -52.44 percentage points | 36.21% | 91.75% | 21,962 |
| 2.0 | 17.09% | 88.87% | -71.78 percentage points | 16.92% | 95.25% | 12,634 |

### Interpretation

Increasing the threshold increased sparsity, but it also caused a major decline in accuracy and prediction agreement. This indicates that aggressive removal of small-weight connections can damage model quality even when it produces a much smaller representation.

The graph computation itself matched the thresholded dense computation exactly or to floating-point precision, confirming that the conversion and graph operation were implemented consistently.

## 7. Low-Rank Adjacency Results

The low-rank experiment approximated the model using different factorization ranks.

| Rank | Edge rule | Accuracy | Dense accuracy | Accuracy change | Prediction match | Storage ratio to dense |
|---:|---|---:|---:|---:|---:|---:|
| 4 | All | 10.31% | 88.87% | -78.56 points | 9.53% | 7.51% |
| 8 | All | 26.20% | 88.87% | -62.67 points | 27.28% | 14.70% |
| 16 | All | 63.19% | 88.87% | -25.68 points | 65.16% | 28.34% |
| 32 | All | 85.60% | 88.87% | -3.27 points | 90.11% | 55.13% |
| 4 | Thresholded | 7.12% | 88.87% | -81.75 points | 6.54% | 3.26% |
| 8 | Thresholded | 22.06% | 88.87% | -66.81 points | 23.13% | 6.20% |
| 16 | Thresholded | 52.58% | 88.87% | -36.29 points | 53.98% | 11.63% |

### Interpretation

Higher factorization rank preserved more of the original model behavior but required more storage. Rank 32 came closest to the dense model’s accuracy while using about 55% of the dense storage in this experiment. Lower ranks achieved stronger compression but caused larger accuracy losses.

## 8. Correctness and Equivalence

The project included tests for:

- Matrix-to-list and list-to-matrix round trips.
- Equivalence of dense, COO, and CSR graph operations.
- MLP export and sparse-weight formats.
- Prediction matching after pruning and conversion.

The results show that representation changes can preserve numerical behavior when the same nonzero values and operations are used. Accuracy changes occurred primarily when weights or edges were intentionally removed or approximated.

## 9. Overall Conclusion

Adjacency lists are effective for memory reduction when the underlying data is sufficiently sparse. In the strongest memory example, they reduced storage by approximately 85%. They can also preserve predictions when they represent the same nonzero structure as the dense model.

However, adjacency lists are not universally better. At lower sparsity, index overhead can make them larger than dense storage, and the current CPU implementation was slower. Aggressive pruning, thresholding, and low-rank approximation reduced storage further but introduced accuracy loss.

The best representation therefore depends on three factors:

1. How sparse the graph or weight matrix is.
2. Whether memory or runtime is the primary objective.
3. How much accuracy loss is acceptable.

## 10. Reproducibility and Source Files

The complete raw results are available in the project repository:

- `reports/memory_benchmark.csv`
- `reports/adjacency_list_mlp_benchmark.csv`
- `reports/statistical_graph_conversion.csv`
- `reports/low_rank_adjacency.csv`
- `reports/low_rank_adjacency_k1.csv`
- `reports/memory_curve.png`

The project README contains setup instructions and commands for rerunning the experiments.

### Publication reproducibility note

The runnable Colab entry point is [`notebooks/publication_reproduction.ipynb`](../notebooks/publication_reproduction.ipynb). It downloads Cora, PubMed, and Fashion-MNIST into a mounted Google Drive folder, writes a SHA-256 manifest and ZIP archive, and verifies the versioned GPU result artifacts.

The recorded GPU environment was a lab NVIDIA server with an NVIDIA GeForce RTX 3090 at `cuda:1`, Linux x86-64, PyTorch `2.14.1+cu130`, and CUDA `13.0`. The historical working directory recorded in the result artifacts was `/data/adjli/adjacency-list-project`. The hostname was not recorded, so the server name should be reported as “lab NVIDIA server (hostname not recorded)” unless the lab administrator supplies the hostname.

## 11. Short Explanation for an Interested Reader

We studied whether adjacency lists could make machine-learning models more memory-efficient than dense matrices. Our experiments showed that adjacency lists work especially well when the data is highly sparse: at 95% sparsity, we observed about 85% memory savings. They preserved predictions when no information was removed, but the CPU implementation was slower. When we applied pruning, thresholding, or low-rank compression, storage decreased further, but accuracy also declined. The main conclusion is that adjacency lists are valuable for sparse workloads, but the choice of representation requires balancing memory, speed, and accuracy.

---

# Complete Research Process and Branch Experiments

The sections below document the full research progression, including experiments developed on the project branches after the initial CPU adjacency-list work. The branch history was reviewed from the following research lines: `pranavi`, `mlp-weight-pruning`, `mlp-followup-experiments`, `mlp-gpu-comparison`, `dai-hypergraph-experiments`, and the integrated `main`/GPU-results branches.

## 12. Research Timeline

| Phase | Research activity | Purpose and outcome |
|---|---|---|
| 1. Project foundation | Created the repository, synthetic graph generator, matrix-to-list conversion, list operations, and memory benchmarks. | Established the basic data structures and a reproducible test harness. |
| 2. Mathematical formalization | Defined matrix/list conversion, adjacency-list multiplication, storage accounting, and correctness requirements. | Made the representation and equivalence claims precise. |
| 3. Algorithm validation | Added float64 reference tests and round-trip tests. | Checked that list operations matched trusted dense calculations. |
| 4. Initial memory study | Varied graph size and sparsity using synthetic matrices. | Found that memory savings appear only after the graph becomes sufficiently sparse. |
| 5. GCN implementation | Built a two-layer GCN supporting dense, COO, and CSR normalized adjacency. | Tested sparse formats on real graph datasets. |
| 6. Cora and PubMed experiments | Trained/froze GCN checkpoints and compared formats on an NVIDIA RTX 3090. | Demonstrated prediction equivalence and large memory reductions on real datasets. |
| 7. Synthetic GCN sweeps | Varied node count and graph density while holding the graph and model fixed across formats. | Estimated where sparse formats become faster or smaller than dense storage. |
| 8. Edge-pruning study | Removed edges randomly or by feature similarity and analyzed accuracy, memory, latency, and prediction margins. | Measured the accuracy cost of intentionally changing the graph. |
| 9. MLP weight-pruning study | Trained Fashion-MNIST MLPs and stored pruned weights as dense, masked, COO, CSR, and adjacency lists. | Extended the sparse-representation question from graph edges to neural-network weights. |
| 10. Follow-up compression study | Tested statistical pruning, matched magnitude pruning, fine-tuning, protected output layers, LoRA recovery, and INT8. | Investigated whether accuracy could be recovered after aggressive compression. |
| 11. Low-rank study | Replaced weights with truncated-SVD factor products and tested dense and factor adjacency-list execution. | Measured the storage/accuracy tradeoff of low-rank graph factors. |
| 12. GPU comparison and energy study | Re-ran adjacency-list and low-rank experiments on the RTX 3090 using the same harness as CSR/COO. | Made runtime, memory, and energy comparisons fair across all formats. |
| 13. Hypergraph extension | Tested incidence-based propagation with dense, COO, CSR, membership, and explicit sparse/dense operators. | Extended the project from ordinary graphs to hypergraph-style group propagation. |
| 14. Paper and reproducibility | Added formal plans, experiment specifications, reporting scripts, tests, raw outputs, and a paper draft. | Made the study auditable and repeatable. |

## 13. Phase 1: Foundation and Formalization

The first implementation focused on the core representation rather than a particular machine-learning model. A dense matrix was converted to a list of nonzero entries, and the list could be converted back to a matrix. The project then implemented list-based multiplication and compared it with dense matrix multiplication.

The formalization phase defined:

- What counts as a stored nonzero edge or weight.
- How values and indices contribute to memory.
- How list multiplication corresponds to matrix multiplication.
- How numerical equivalence is checked using exact prediction agreement and floating-point tolerances.
- Why storage overhead can make a list larger than a dense matrix when sparsity is insufficient.

Correctness was tested with round trips and float64 reference calculations. This phase established that later accuracy differences came from pruning or approximation, rather than from incorrect conversion.

## 14. Phase 2: Real-Graph GCN Experiments

### Cora

The Cora GCN was trained with COO adjacency and evaluated using dense, COO, and CSR formats on `cuda:1`.

| Format | Test accuracy | Prediction agreement | Adjacency storage | Median latency |
|---|---:|---:|---:|---:|
| Dense | 82.10% | 100% | 29.3 MB | 0.245 ms |
| COO | 82.10% | 100% | 265.3 KB | 0.458 ms |
| CSR | 82.10% | 100% | 180.8 KB | 0.288 ms |

All formats were numerically equivalent under the project tolerance. CSR reduced adjacency storage to approximately 0.62% of dense storage.

### PubMed

| Format | Test accuracy | Prediction agreement | Adjacency storage | Median latency |
|---|---:|---:|---:|---:|
| Dense | 79.70% | 100% | 1.6 GB | 4.987 ms |
| COO | 79.70% | 100% | 2.2 MB | 0.451 ms |
| CSR | 79.70% | 100% | 1.5 MB | 0.281 ms |

PubMed showed the strongest practical benefit. The graph was too large for dense adjacency to be competitive in memory, while CSR preserved predictions and was faster in the measured GPU run.

## 15. Phase 3: Synthetic GCN Size and Density Sweeps

Synthetic experiments controlled graph size, edge count, density, seeds, and model weights. Every format used the same graph, and all outputs were checked against a COO reference.

### Size sweep

| Nodes | Dense adjacency | COO adjacency | CSR adjacency | Fastest format |
|---:|---:|---:|---:|---|
| 1,000 | 4.0 MB | 180 KB | 116 KB | Dense |
| 5,000 | 100.0 MB | 900 KB | 580 KB | CSR |
| 10,000 | 400.0 MB | 1.8 MB | 1.2 MB | CSR |
| 20,000 | 1.6 GB | 3.6 MB | 2.3 MB | CSR |
| 40,000 | 6.4 GB | 7.2 MB | 4.6 MB | CSR |

All 135 size-sweep runs were equivalent to the COO reference. CSR became faster than dense at approximately 1,600 nodes in the tested configuration and remained much smaller in memory throughout the sweep.

### Density sweep

For 5,000-node graphs, CSR was fastest at low density and dense multiplication became faster at higher density.

| Density | Dense latency | COO latency | CSR latency | Smallest adjacency |
|---:|---:|---:|---:|---|
| 0.1% | 0.449 ms | 0.448 ms | 0.276 ms | CSR |
| 1% | 0.449 ms | 0.453 ms | 0.277 ms | CSR |
| 5% | 0.449 ms | 1.069 ms | 0.426 ms | CSR |
| 10% | 0.449 ms | 1.889 ms | 0.711 ms | CSR |
| 20% | 0.449 ms | 3.510 ms | 1.280 ms | CSR |
| 30% | 0.449 ms | 5.138 ms | 1.848 ms | CSR |
| 35% | 0.449 ms | 5.528 ms | 2.129 ms | Dense |
| 40% | 0.449 ms | 6.294 ms | 2.416 ms | Dense |

The estimated CSR latency crossover was approximately 5.4% density. The CSR storage crossover was approximately 33% density, and the peak-GPU-memory crossover was approximately 32% density.

## 16. Phase 4: Edge Pruning and Error Analysis

Edge pruning used one frozen checkpoint per dataset. Edges were removed either randomly or in increasing order of feature similarity. The study separated three effects:

1. Numerical differences caused only by changing storage format.
2. Prediction changes caused by actually removing edges.
3. Memory and latency changes caused by the smaller graph.

### Cora random-pruning results

| Edges removed | Mean test accuracy | Accuracy loss | Test disagreement | CSR adjacency |
|---:|---:|---:|---:|---:|
| 0% | 82.1% | 0.0 pp | 0.0% | 180.8 KB |
| 10% | 81.2% | 0.9 pp | 3.0% | 168.2 KB |
| 25% | 80.2% | 1.9 pp | 6.5% | 149.2 KB |
| 50% | 77.8% | 4.3 pp | 10.8% | 117.5 KB |
| 75% | 74.6% | 7.5 pp | 16.1% | 85.8 KB |

The format-error checks showed that dense, COO, and CSR were equivalent on the same graph. Therefore, the observed disagreements in the pruning experiment were caused by graph changes, not by the sparse storage format itself.

## 17. Phase 5: MLP Weight-Pruning Study

The MLP was a 784-300-100-10 Fashion-MNIST network. Three model seeds (42, 43, and 44) were trained. The study compared global magnitude pruning, top-K per-neuron pruning, and random pruning at 50%, 80%, 90%, 95%, and 99% sparsity.

The same retained weights were evaluated using pruned dense, dense+mask, COO, CSR, and adjacency-list storage. This made it possible to separate the effect of pruning from the effect of the storage format.

### Accuracy by pruning method

| Method | 50% sparsity | 80% sparsity | 90% sparsity | 95% sparsity | 99% sparsity |
|---|---:|---:|---:|---:|---:|
| Global magnitude | 88.25% | 75.95% | 56.86% | 40.64% | 12.51% |
| Top-K per neuron | 86.24% | 66.13% | 35.74% | 23.40% | 9.10% |
| Global random | 66.32% | 21.94% | 12.69% | 10.81% | 10.00% |

Global magnitude pruning was the strongest of the three methods in these experiments. Random pruning became especially damaging as sparsity increased.

### GPU format comparison for pruned weights

On the RTX 3090, all five formats preserved the same predictions for the same pruned model. At 80% sparsity, for example, every format had 75.95% test accuracy.

| Format at 80% sparsity | Stored bytes | Batch-1 latency | Batch-256 latency |
|---|---:|---:|---:|
| Pruned dense | 1,064,800 | 0.120 ms | 0.134 ms |
| Dense+mask | 1,331,000 | 0.162 ms | 0.176 ms |
| COO | 1,064,800 | 0.518 ms | 0.517 ms |
| CSR | 642,184 | 0.263 ms | 0.275 ms |
| Adjacency list | 642,184 | 0.366 ms | 0.407 ms |

CSR and adjacency lists used the same storage accounting in the GPU comparison. CSR was faster than the adjacency-list kernel, while both used substantially less storage than the dense formats.

## 18. Phase 6: MLP Follow-Up Experiments

The follow-up branch tested whether model quality could be recovered after aggressive pruning and whether other compression methods offered better tradeoffs.

### Statistical pruning

Weights were kept when their absolute value exceeded `k` standard deviations from the layer mean. Matched global-magnitude pruning kept the same number of weights for comparison.

| Rule | Approx. sparsity | Test accuracy | Matched magnitude accuracy |
|---|---:|---:|---:|
| Statistical, k = 0.5 | 44.7% | 88.38% | 88.48% |
| Statistical, k = 1 | 73.2% | 75.64% | 81.19% |
| Statistical, k = 1.5 | 87.8% | 43.75% | 63.81% |
| Statistical, k = 2 | 94.6% | 24.04% | 41.29% |

The statistical rule did not outperform matched magnitude pruning in the tested settings, especially at high sparsity.

### Fine-tuning after pruning

| Sparsity | Pruning only | After fine-tuning | Change from original |
|---:|---:|---:|---:|
| 80% | 75.95% | 89.36% | +0.36 percentage points |
| 90% | 56.86% | 88.81% | -0.19 percentage points |

Fine-tuning recovered nearly all of the original accuracy at both 80% and 90% sparsity while keeping the pruning mask fixed.

### Protecting the output layer

Keeping the final layer dense and pruning the earlier layers improved the recovery experiment after fine-tuning: 89.51% at the 80% storage target and 88.95% at the 90% storage target. Without fine-tuning, protecting the final layer alone was not sufficient to preserve accuracy.

### LoRA recovery

Rank-4 LoRA adapters were added to the pruned layers while the pruned weights remained frozen.

| Sparsity | Pruning only | LoRA | Fine-tuning |
|---:|---:|---:|---:|
| 80% | 75.95% | 89.21% | 89.36% |
| 90% | 56.86% | 88.68% | 88.81% |

LoRA recovered most of the lost accuracy with only 25,504 adapter bytes, although it increased latency because the adapter product was evaluated in addition to the sparse weights.

### INT8 without pruning

| Format | Test accuracy | Stored bytes | Batch-1 latency |
|---|---:|---:|---:|
| FP32 dense | 88.99% | 1,064,800 | 0.118 ms |
| INT8 weight-only | 88.99% | 267,840 | 0.268 ms |
| INT8 W8A8 | 89.00% | 273,312 | 0.934 ms |

Both INT8 methods preserved accuracy in the experiment. Weight-only INT8 reduced stored weight bytes to about one quarter of FP32, while W8A8 also reduced peak memory but was slower in this implementation.

## 19. Phase 7: Low-Rank Factor Adjacency Lists

Each weight matrix was approximated as `W ≈ B A` using truncated SVD. The study tested ranks 4, 8, 16, 32, and 64, with both unthresholded factors and thresholded factor entries.

| Factor model | Test accuracy | Factor-list storage as % of original |
|---|---:|---:|
| Rank 4, all entries | 11.28% | 7.5% |
| Rank 8, all entries | 30.98% | 14.7% |
| Rank 16, all entries | 66.66% | 28.3% |
| Rank 32, all entries | 85.89% | 55.1% |
| Rank 64, all entries | 88.30% | 108.7% |
| Rank 32, thresholded k = 0 | 67.02% | 22.5% |
| Rank 32, thresholded k = 1 | 30.75% | 8.5% |

Rank 64 was close to the dense accuracy but exceeded the original storage budget. Rank 32 provided a meaningful compression/accuracy compromise. Thresholding the factors saved more storage but caused much larger accuracy losses.

The GPU comparison reproduced the CPU low-rank results: the tested low-rank models had matching edges, matching storage, and matching test accuracies across CPU and GPU implementations.

## 20. Phase 8: GPU Runtime, Memory, and Energy Study

The GPU-comparison branch reran all formats in the same harness on an NVIDIA RTX 3090. The study used three model seeds, batch sizes 1, 32, and 256, 20 warm-ups, 50 synchronized timing passes, and three repetitions. It recorded latency, stored bytes, resident memory, peak memory, and NVML energy.

The full comparison contained 123 evaluations and 2,862 benchmark runs, with zero failed runs. The adjacency-list GPU kernel used packed offsets, neighbor indices, and values, followed by gather, multiply, and segmented reduction. This avoided measuring Python-loop overhead.

The energy protocol included a 1.5-second idle window, a warm-up period, and a synchronized active window of at least three seconds. Gross energy was reported separately from net energy after subtracting measured idle power. The report also documented that another process was present on the GPU, so whole-card energy was treated as a system-level measurement rather than energy attributable only to this process.

The main GPU conclusions were:

- Dense storage was fastest for small or relatively dense workloads.
- CSR generally offered the best sparse storage and was faster than the adjacency-list kernel.
- The adjacency-list kernel preserved predictions but had higher latency and peak memory than CSR in this implementation.
- Low-rank factor adjacency lists reduced storage, but dense-factor execution was faster than edge-wise factor-list execution.
- Energy results followed the same general tradeoff as latency: the generic adjacency-list kernel was more expensive per example than optimized dense or CSR kernels.

## 21. Phase 9: Hypergraph Propagation Extension

The hypergraph branch generalized the representation from pairwise edges to incidence memberships. A hypergraph was represented by node-to-hyperedge memberships rather than an explicit node-by-node adjacency matrix.

The experiment compared six methods:

- Dense incidence propagation.
- COO incidence propagation.
- CSR incidence propagation.
- Direct membership propagation using index operations.
- Explicit dense pairwise operator.
- Explicit sparse pairwise operator.

The implementation generated synthetic hypergraphs without allocating a full dense incidence matrix, validated all methods against an independent FP64 reference, measured representation storage, and recorded GPU timing and memory.

All tested methods passed the numerical equivalence checks. In representative GPU tests, direct membership propagation used less representation storage than COO/CSR incidence matrices, while explicit dense operators required much more storage. The extension showed that adjacency-list ideas can apply to higher-order relationships, but the best representation depends on whether the computation uses the incidence structure directly or first materializes a pairwise operator.

## 22. Experimental Controls and Reproducibility

The research process used the following controls:

| Control | Implementation |
|---|---|
| Same model comparison | Formats were evaluated using the same checkpoint and weights. |
| Same graph comparison | Dense, COO, and CSR used the same graph and normalization. |
| Prediction equivalence | Compared class predictions, accuracy, and floating-point outputs. |
| Reference calculation | Used COO or independent FP64 calculations depending on the experiment. |
| GPU timing | Synchronized CUDA operations, warm-ups, repeated measurements, and median reporting. |
| Memory accounting | Counted values, indices, offsets, masks, scales, and relevant workspaces according to the experiment specification. |
| Seed control | Used model seeds 42–44, graph seeds 42–44, and pruning seeds 101–103 where applicable. |
| Hardware control | GPU experiments used an NVIDIA RTX 3090 with FP32 and TF32 disabled. |
| Failure handling | Runs failed if equivalence checks or GPU support checks failed; the GPU comparison completed with zero failed runs. |

## 23. Final Research Conclusions

The complete set of experiments supports five conclusions:

1. Sparse graph formats preserve model behavior when they encode the same graph. Dense, COO, and CSR GCN implementations were equivalent on Cora, PubMed, and synthetic graphs.
2. CSR and adjacency-list storage provide the greatest memory benefit for highly sparse data. PubMed adjacency storage fell from 1.6 GB dense to 1.5 MB in CSR.
3. Sparse storage does not guarantee faster execution. Optimized CSR kernels were generally faster than the adjacency-list implementation, and dense kernels remained fastest for some small or dense workloads.
4. Removing edges or weights is a separate source of error from changing the storage format. Pruning and thresholding reduce storage but can reduce accuracy; fine-tuning or LoRA can recover much of that loss.
5. The appropriate representation depends on the workload. A practical system should choose among dense, CSR, COO, adjacency list, low-rank factors, or quantization based on sparsity, graph size, hardware, latency requirements, memory budget, and acceptable accuracy loss.

## 24. Complete Artifact Map

The research artifacts are organized as follows:

| Artifact group | Location |
|---|---|
| Formal specifications | `docs/memory_eval_spec.md`, `docs/gcn_inference_plan.md`, `docs/pruning_and_error_analysis.md` |
| MLP pruning plan | `docs/mlp_weight_pruning_plan.md` |
| MLP follow-up plan | `docs/mlp_followup_plan.md` on `mlp-followup-experiments` |
| GPU comparison plan | `docs/mlp_gpu_comparison_plan.md` on `mlp-gpu-comparison` |
| Core source code | `src/conversion/`, `src/operations/`, `src/gcn/`, `src/mlp/`, `src/measurement/` |
| Experiment scripts | `scripts/` |
| Unit and equivalence tests | `tests/` |
| CPU report tables | `reports/` |
| GCN reports | `results/summary/`, `results/summary_gpu/`, `results/synthetic/summary/` |
| GCN pruning reports | `results/pruning/summary/` |
| MLP reports | `results/mlp/summary_cuda1/` |
| MLP follow-up reports | `results/mlp_followup/summary_cuda1/` on `mlp-followup-experiments` |
| GPU format/energy reports | `results/mlp_gpu/summary_cuda1/` on `mlp-gpu-comparison` |
| Hypergraph reports | `results/gpu_initial/` and `results/gpu_full/` on `dai-hypergraph-experiments` |
| Paper draft | `paper/main.tex` and `paper/references.bib` |

This report summarizes the findings while the raw JSON, CSV, plots, source code, and branch history preserve the complete run-level record.


---

# Full Results Appendix

This appendix contains the complete summary tables and raw CSV tables available from the checked-out project and the available Git branches. The main report contains interpreted findings; this appendix preserves the detailed result records in document form.

## A. Current CPU report tables

### adjacency_list_mlp_benchmark.csv

```csv
model_seed,method,pruning_seed,sparsity,format,batch_size,accuracy,prediction_match_rate,max_output_error,median_latency_ms,p95_latency_ms,nnz,conversion_time_ms,energy_joules
42,magnitude,,0.5,pruned_dense_cpu,1,0.8805,1.0,0.0,105.03358400000008,120.6390080000002,133100,51.04304100000001,
42,magnitude,,0.5,adjacency_list_cpu,1,0.8805,1.0,4.263256414560601e-14,682.3471249999998,686.7314835999998,133100,51.04304100000001,
42,magnitude,,0.5,pruned_dense_cpu,32,0.8805,1.0,0.0,9.744582999999807,16.46894160000123,133100,51.04304100000001,
42,magnitude,,0.5,adjacency_list_cpu,32,0.8805,1.0,4.263256414560601e-14,185.48137500000018,210.57909179999967,133100,51.04304100000001,
42,magnitude,,0.5,pruned_dense_cpu,256,0.8805,1.0,0.0,4.184084000000254,4.976733799999522,133100,51.04304100000001,
42,magnitude,,0.5,adjacency_list_cpu,256,0.8805,1.0,4.263256414560601e-14,84.79087499999949,89.87139199999987,133100,51.04304100000001,
42,magnitude,,0.8,pruned_dense_cpu,1,0.7852,1.0,0.0,120.59708399999991,134.06680899999975,53240,28.267708000001335,
42,magnitude,,0.8,adjacency_list_cpu,1,0.7852,1.0,2.842170943040401e-14,589.0412090000012,598.255050000001,53240,28.267708000001335,
42,magnitude,,0.8,pruned_dense_cpu,32,0.7852,1.0,0.0,14.09691600000329,19.848774600001207,53240,28.267708000001335,
42,magnitude,,0.8,adjacency_list_cpu,32,0.7852,1.0,2.842170943040401e-14,49.04554199999822,49.836833000001945,53240,28.267708000001335,
42,magnitude,,0.8,pruned_dense_cpu,256,0.7852,1.0,0.0,6.334708000000688,6.610857799999081,53240,28.267708000001335,
42,magnitude,,0.8,adjacency_list_cpu,256,0.7852,1.0,2.842170943040401e-14,59.51516699999715,65.44450820000023,53240,28.267708000001335,
42,magnitude,,0.9,pruned_dense_cpu,1,0.551,1.0,0.0,109.1187920000003,110.73859980000051,26620,13.575333000002132,
42,magnitude,,0.9,adjacency_list_cpu,1,0.551,1.0,1.0658141036401503e-14,547.9324579999982,802.3414502000007,26620,13.575333000002132,
42,magnitude,,0.9,pruned_dense_cpu,32,0.551,1.0,0.0,13.002792000001762,19.069666400000074,26620,13.575333000002132,
42,magnitude,,0.9,adjacency_list_cpu,32,0.551,1.0,1.0658141036401503e-14,35.68870799999857,41.04265800000064,26620,13.575333000002132,
42,magnitude,,0.9,pruned_dense_cpu,256,0.551,1.0,0.0,5.946749999999668,6.704165999998679,26620,13.575333000002132,
42,magnitude,,0.9,adjacency_list_cpu,256,0.551,1.0,1.0658141036401503e-14,24.293166999999727,31.741991999997765,26620,13.575333000002132,
42,magnitude,,0.95,pruned_dense_cpu,1,0.3718,1.0,0.0,87.0197079999997,151.40654139999867,13310,10.70633400000176,
42,magnitude,,0.95,adjacency_list_cpu,1,0.3718,1.0,3.552713678800501e-15,536.0017910000004,703.1336912,13310,10.70633400000176,
42,magnitude,,0.95,pruned_dense_cpu,32,0.3718,1.0,0.0,13.734958000000574,29.224291200002025,13310,10.70633400000176,
42,magnitude,,0.95,adjacency_list_cpu,32,0.3718,1.0,3.552713678800501e-15,26.12212500000055,26.612291400005006,13310,10.70633400000176,
42,magnitude,,0.95,pruned_dense_cpu,256,0.3718,1.0,0.0,6.266082999999867,6.634908399998096,13310,10.70633400000176,
42,magnitude,,0.95,adjacency_list_cpu,256,0.3718,1.0,3.552713678800501e-15,13.655124999999657,15.573016800000516,13310,10.70633400000176,
42,magnitude,,0.99,pruned_dense_cpu,1,0.122,1.0,0.0,101.87854199999435,106.63854140000097,2662,5.251749999999333,
42,magnitude,,0.99,adjacency_list_cpu,1,0.122,1.0,1.7763568394002505e-15,492.92216700000324,525.7574172000019,2662,5.251749999999333,
42,magnitude,,0.99,pruned_dense_cpu,32,0.122,1.0,0.0,12.028542000003029,12.296808400003556,2662,5.251749999999333,
42,magnitude,,0.99,adjacency_list_cpu,32,0.122,1.0,1.7763568394002505e-15,18.514374999995198,18.530375200001004,2662,5.251749999999333,
42,magnitude,,0.99,pruned_dense_cpu,256,0.122,1.0,0.0,6.022375000000579,6.549124999999378,2662,5.251749999999333,
42,magnitude,,0.99,adjacency_list_cpu,256,0.122,1.0,1.7763568394002505e-15,4.124375000003511,4.127558400001874,2662,5.251749999999333,
42,topk_per_neuron,,0.5,pruned_dense_cpu,1,0.872,1.0,0.0,101.57974999999908,107.43742519999842,133100,50.42345800000447,
42,topk_per_neuron,,0.5,adjacency_list_cpu,1,0.872,1.0,4.263256414560601e-14,715.455458000001,750.7744083999953,133100,50.42345800000447,
42,topk_per_neuron,,0.5,pruned_dense_cpu,32,0.872,1.0,0.0,12.933041999993122,18.494133399998702,133100,50.42345800000447,
42,topk_per_neuron,,0.5,adjacency_list_cpu,32,0.872,1.0,4.263256414560601e-14,170.95166600000056,185.5629078000021,133100,50.42345800000447,
42,topk_per_neuron,,0.5,pruned_dense_cpu,256,0.872,1.0,0.0,6.305958000005774,6.563208599999371,133100,50.42345800000447,
42,topk_per_neuron,,0.5,adjacency_list_cpu,256,0.872,1.0,4.263256414560601e-14,93.3113329999955,96.8949914000035,133100,50.42345800000447,
42,topk_per_neuron,,0.8,pruned_dense_cpu,1,0.6616,1.0,0.0,98.23808299999826,112.7246583999991,53300,22.977165999996885,
42,topk_per_neuron,,0.8,adjacency_list_cpu,1,0.6616,1.0,1.4210854715202004e-14,615.2587079999989,758.8567831999995,53300,22.977165999996885,
42,topk_per_neuron,,0.8,pruned_dense_cpu,32,0.6616,1.0,0.0,12.259166999996296,15.349200199995039,53300,22.977165999996885,
42,topk_per_neuron,,0.8,adjacency_list_cpu,32,0.6616,1.0,1.4210854715202004e-14,50.172082999999645,50.607008000001485,53300,22.977165999996885,
42,topk_per_neuron,,0.8,pruned_dense_cpu,256,0.6616,1.0,0.0,5.893125000000055,6.395857800001181,53300,22.977165999996885,
42,topk_per_neuron,,0.8,adjacency_list_cpu,256,0.6616,1.0,1.4210854715202004e-14,87.69933300000332,93.9681909999976,53300,22.977165999996885,
42,topk_per_neuron,,0.9,pruned_dense_cpu,1,0.3416,1.0,0.0,77.78083399999502,92.28707500000155,26800,13.930750000000103,
42,topk_per_neuron,,0.9,adjacency_list_cpu,1,0.3416,1.0,7.105427357601002e-15,592.2442500000002,688.4977412000027,26800,13.930750000000103,
42,topk_per_neuron,,0.9,pruned_dense_cpu,32,0.3416,1.0,0.0,16.74566700000213,42.90467460000399,26800,13.930750000000103,
42,topk_per_neuron,,0.9,adjacency_list_cpu,32,0.3416,1.0,7.105427357601002e-15,42.22125000000432,52.90472499999481,26800,13.930750000000103,
42,topk_per_neuron,,0.9,pruned_dense_cpu,256,0.3416,1.0,0.0,5.966624999999226,6.567466800002819,26800,13.930750000000103,
42,topk_per_neuron,,0.9,adjacency_list_cpu,256,0.3416,1.0,7.105427357601002e-15,25.657916999996644,34.79395059999888,26800,13.930750000000103,
42,topk_per_neuron,,0.95,pruned_dense_cpu,1,0.1877,1.0,0.0,85.3095419999974,86.43457499999272,13550,9.339790999995046,
42,topk_per_neuron,,0.95,adjacency_list_cpu,1,0.1877,1.0,1.7763568394002505e-15,541.0969590000008,607.8748835999988,13550,9.339790999995046,
42,topk_per_neuron,,0.95,pruned_dense_cpu,32,0.1877,1.0,0.0,12.043500000004315,12.53000859999247,13550,9.339790999995046,
42,topk_per_neuron,,0.95,adjacency_list_cpu,32,0.1877,1.0,1.7763568394002505e-15,26.164958999999044,26.42616679999037,13550,9.339790999995046,
42,topk_per_neuron,,0.95,pruned_dense_cpu,256,0.1877,1.0,0.0,10.75816700000587,12.254808000005823,13550,9.339790999995046,
42,topk_per_neuron,,0.95,adjacency_list_cpu,256,0.1877,1.0,1.7763568394002505e-15,16.777208000007704,17.629199800003903,13550,9.339790999995046,
42,topk_per_neuron,,0.99,pruned_dense_cpu,1,0.0865,1.0,0.0,77.3565829999967,111.77125879999608,2710,5.291958000000818,
42,topk_per_neuron,,0.99,adjacency_list_cpu,1,0.0865,1.0,4.440892098500626e-16,535.9570829999996,539.7664249999934,2710,5.291958000000818,
42,topk_per_neuron,,0.99,pruned_dense_cpu,32,0.0865,1.0,0.0,17.18754099999842,19.0955085999974,2710,5.291958000000818,
42,topk_per_neuron,,0.99,adjacency_list_cpu,32,0.0865,1.0,4.440892098500626e-16,19.81687500000362,20.35457480000673,2710,5.291958000000818,
42,topk_per_neuron,,0.99,pruned_dense_cpu,256,0.0865,1.0,0.0,6.460499999988656,6.683466799998428,2710,5.291958000000818,
42,topk_per_neuron,,0.99,adjacency_list_cpu,256,0.0865,1.0,4.440892098500626e-16,4.3562089999937825,4.386642199992252,2710,5.291958000000818,
42,random,101,0.5,pruned_dense_cpu,1,0.6543,1.0,0.0,118.12708299999031,122.0743581999983,133100,50.56774999999902,
42,random,101,0.5,adjacency_list_cpu,1,0.6543,1.0,1.0658141036401503e-14,686.1015409999993,690.2345501999946,133100,50.56774999999902,
42,random,101,0.5,pruned_dense_cpu,32,0.6543,1.0,0.0,12.026042000002235,14.04187540000521,133100,50.56774999999902,
42,random,101,0.5,adjacency_list_cpu,32,0.6543,1.0,1.0658141036401503e-14,204.1200829999923,243.5803838000055,133100,50.56774999999902,
42,random,101,0.5,pruned_dense_cpu,256,0.6543,1.0,0.0,5.302459000006365,6.938067200005094,133100,50.56774999999902,
42,random,101,0.5,adjacency_list_cpu,256,0.6543,1.0,1.0658141036401503e-14,88.23225000000434,113.42099999999675,133100,50.56774999999902,
42,random,101,0.8,pruned_dense_cpu,1,0.1593,1.0,0.0,77.03195800000628,86.94374180000182,53240,22.991791999999123,
42,random,101,0.8,adjacency_list_cpu,1,0.1593,1.0,1.3322676295501878e-15,667.039250000002,1239.9359244000009,53240,22.991791999999123,
42,random,101,0.8,pruned_dense_cpu,32,0.1593,1.0,0.0,12.347500000004175,14.759650199994212,53240,22.991791999999123,
42,random,101,0.8,adjacency_list_cpu,32,0.1593,1.0,1.3322676295501878e-15,57.259165999994366,135.02470859999957,53240,22.991791999999123,
42,random,101,0.8,pruned_dense_cpu,256,0.1593,1.0,0.0,8.076458000005005,15.4555337999966,53240,22.991791999999123,
42,random,101,0.8,adjacency_list_cpu,256,0.1593,1.0,1.3322676295501878e-15,50.30608299999528,75.78938319999224,53240,22.991791999999123,
42,random,101,0.9,pruned_dense_cpu,1,0.1052,1.0,0.0,89.80120799999725,99.26057560000743,26620,15.038375000003157,
42,random,101,0.9,adjacency_list_cpu,1,0.1052,1.0,4.440892098500626e-16,611.3905410000058,732.9379328000073,26620,15.038375000003157,
42,random,101,0.9,pruned_dense_cpu,32,0.1052,1.0,0.0,12.198417000007566,19.484566400001313,26620,15.038375000003157,
42,random,101,0.9,adjacency_list_cpu,32,0.1052,1.0,4.440892098500626e-16,35.65295800000001,35.664717000003066,26620,15.038375000003157,
42,random,101,0.9,pruned_dense_cpu,256,0.1052,1.0,0.0,5.917916000001355,7.885975199999962,26620,15.038375000003157,
42,random,101,0.9,adjacency_list_cpu,256,0.1052,1.0,4.440892098500626e-16,28.95491599998934,33.471625000004224,26620,15.038375000003157,
42,random,101,0.95,pruned_dense_cpu,1,0.0938,1.0,0.0,113.11462499999436,446.9503666000008,13310,9.320791000007489,
42,random,101,0.95,adjacency_list_cpu,1,0.0938,1.0,1.6653345369377348e-16,552.2804170000057,556.3662082000008,13310,9.320791000007489,
42,random,101,0.95,pruned_dense_cpu,32,0.0938,1.0,0.0,11.898166999998239,14.567241400001762,13310,9.320791000007489,
42,random,101,0.95,adjacency_list_cpu,32,0.0938,1.0,1.6653345369377348e-16,27.454917000000023,27.480225199988695,13310,9.320791000007489,
42,random,101,0.95,pruned_dense_cpu,256,0.0938,1.0,0.0,6.606832999992207,7.1726004000055354,13310,9.320791000007489,
42,random,101,0.95,adjacency_list_cpu,256,0.0938,1.0,1.6653345369377348e-16,19.541916999997966,22.138883800002418,13310,9.320791000007489,
42,random,101,0.99,pruned_dense_cpu,1,0.1,1.0,0.0,105.82483299999978,116.08389960000238,2662,5.30554099999847,
42,random,101,0.99,adjacency_list_cpu,1,0.1,1.0,2.7755575615628914e-17,527.6414169999981,534.5018663999952,2662,5.30554099999847,
42,random,101,0.99,pruned_dense_cpu,32,0.1,1.0,0.0,12.505791999998905,13.393907799996896,2662,5.30554099999847,
42,random,101,0.99,adjacency_list_cpu,32,0.1,1.0,2.7755575615628914e-17,19.560792000007154,19.74663360000477,2662,5.30554099999847,
42,random,101,0.99,pruned_dense_cpu,256,0.1,1.0,0.0,6.5202920000047015,8.695500199991102,2662,5.30554099999847,
42,random,101,0.99,adjacency_list_cpu,256,0.1,1.0,2.7755575615628914e-17,4.332250000004478,4.36710859999323,2662,5.30554099999847,
```

### low_rank_adjacency.csv

```csv
model_seed,rank,factor_edge_rule,threshold_r,accuracy,dense_accuracy,accuracy_delta_pp,prediction_match_to_dense,max_logit_error_vs_dense,mean_weight_reconstruction_mse,factor_edges,factor_sparsity,factor_adjacency_bytes,dense_weight_bytes,storage_ratio_to_dense,threshold_min,threshold_max,conversion_time_ms,cpu_median_ms,cpu_p95_ms
42,4,all,,0.1031,0.8887,-78.56,0.0953,96.87765650947561,0.011081431997185151,6376,0.0,79936,1064800,0.07507137490608565,,,2.219666000000009,28.934875000000027,34.18851249999996
42,4,abs_std,0.0,0.0712,0.8887,-81.75,0.0654,101.38756021523052,0.011081431997185151,2604,0.5915934755332497,34672,1064800,0.032561983471074384,0.02738744476350035,0.5263719636255799,2.668541999999996,21.366416,22.309391899999987
42,8,all,,0.262,0.8887,-62.67,0.2728,81.73433017950666,0.006414286062849252,12752,0.0,156544,1064800,0.14701728024042074,,,2.3227910000001017,34.57716600000005,37.743066299999946
42,8,abs_std,0.0,0.2206,0.8887,-66.81,0.2313,96.16583066687762,0.006414286062849252,5206,0.591750313676286,65992,1064800,0.06197595792637115,0.027346294784165098,0.44620084632165813,2.580958000000022,25.244416000000047,26.076617199999966
42,16,all,,0.6319,0.8887,-25.680000000000003,0.6516,55.17770820131227,0.003972569923901037,24844,0.0,301792,1064800,0.28342599549211117,,,3.1713749999999763,47.44308400000019,48.623583400000086
42,16,abs_std,0.0,0.5258,0.8887,-36.29,0.5398,84.69248340686622,0.003972569923901037,10018,0.5967638061503784,123880,1064800,0.11634109691960931,0.02732016192310508,0.4143106637303127,2.601292000000033,32.07295900000018,34.37362090000007
42,32,all,,0.856,0.8887,-3.2700000000000062,0.9011,29.424906875149976,0.002477836198805684,48588,0.0,586976,1064800,0.5512546957175056,,,2.8221250000002307,79.39799999999941,81.93116249999949
42,32,abs_std,0.0,0.6156,0.8887,-27.310000000000002,0.6348,68.64939010032194,0.002477836198805684,19527,0.5981106446036057,238244,1064800,0.22374530428249437,0.027324138461534864,0.4143106637303127,2.8479580000002613,45.48362500000014,52.95396249999946
42,64,all,,0.8833,0.8887,-0.5400000000000071,0.9572,13.747762970606328,0.0010566031256232032,96076,0.0,1157344,1064800,1.0869120961682945,,,7.218625000000145,124.41487500000115,143.85941190000028
42,64,abs_std,0.0,0.6142,0.8887,-27.450000000000006,0.6411,57.22964551098583,0.0010566031256232032,38349,0.6008472459303051,464620,1064800,0.43634485349361385,0.027404279936776795,0.4143106637303127,4.1509580000003155,65.55308299999929,80.1823958000007
43,4,all,,0.1,0.8915,-79.14999999999999,0.1007,71.56299359756625,0.011159125330898377,6376,0.0,79936,1064800,0.07507137490608565,,,2.38987500000043,27.083417000000054,27.597804799999537
43,4,abs_std,0.0,0.0773,0.8915,-81.41999999999999,0.0768,73.07846476843238,0.011159125330898377,2630,0.5875156838143036,34984,1064800,0.03285499624342599,0.027422801909904374,0.5348926197173405,2.4776659999989903,20.4420410000008,20.646979099999818
43,8,all,,0.3355,0.8915,-55.599999999999994,0.3432,71.0384782411561,0.006294705758395116,12752,0.0,156544,1064800,0.14701728024042074,,,2.2505000000005992,32.59208299999905,37.358408299998835
43,8,abs_std,0.0,0.3521,0.8915,-53.93999999999999,0.3501,69.83710603542326,0.006294705758395116,5272,0.5865746549560853,66784,1064800,0.0627197595792637,0.02740871746402608,0.4805135160571991,2.577207999999942,26.157458000000133,26.52297139999984
43,16,all,,0.6899,0.8915,-20.16,0.7151,47.76839869010526,0.003761931790558209,24844,0.0,301792,1064800,0.28342599549211117,,,2.3959580000010305,49.43179099999995,49.89679129999942
43,16,abs_std,0.0,0.6407,0.8915,-25.07999999999999,0.6486,65.78875209064496,0.003761931790558209,10154,0.5912896473997746,125512,1064800,0.11787377911344854,0.027345460720386433,0.44631856403946374,2.56541699999957,30.848415999999546,31.952417200000482
43,32,all,,0.8533,0.8915,-3.820000000000001,0.8991,25.878499734177126,0.0023353382166468426,48588,0.0,586976,1064800,0.5512546957175056,,,2.6843339999995663,70.3634589999993,72.0393336999999
43,32,abs_std,0.0,0.7279,0.8915,-16.359999999999996,0.7453,46.624166125959064,0.0023353382166468426,19649,0.5955997365604676,239708,1064800,0.22512021036814425,0.0273969936781281,0.44631856403946374,2.9142919999998185,42.26787499999851,43.116050300000985
43,64,all,,0.8815,0.8915,-1.0000000000000009,0.9507,15.402663525371281,0.0009938661324987478,96076,0.0,1157344,1064800,1.0869120961682945,,,3.440292000000511,130.1310409999985,177.69334190000166
43,64,abs_std,0.0,0.7496,0.8915,-14.18999999999999,0.7649,49.67372824305458,0.0009938661324987478,38480,0.5994837420375536,466192,1064800,0.43782118707738543,0.027536785766689605,0.44631856403946374,3.3533329999997363,64.61579200000145,65.28362890000032
44,4,all,,0.1353,0.8896,-75.42999999999999,0.1297,54.39093387394485,0.005925288560389558,6376,0.0,79936,1064800,0.07507137490608565,,,2.3330839999999853,26.52725000000089,29.473699699999045
44,4,abs_std,0.0,0.1486,0.8896,-74.1,0.1417,48.677432497117145,0.005925288560389558,2513,0.6058657465495609,33580,1064800,0.031536438767843726,0.026016727012992853,0.4136131022454692,2.3495410000009542,20.88383399999927,21.408795900000754
44,8,all,,0.3318,0.8896,-55.779999999999994,0.3409,41.22488028441436,0.003176845946713413,12752,0.0,156544,1064800,0.14701728024042074,,,2.218249999998534,33.07479199999719,33.16419169999847
44,8,abs_std,0.0,0.4226,0.8896,-46.699999999999996,0.4325,40.041330848536425,0.003176845946713413,5099,0.6001411543287327,64708,1064800,0.06077009767092412,0.026735068411894932,0.3606228831909879,2.4096250000020802,25.754833000000588,27.695120500000314
44,16,all,,0.678,0.8896,-21.15999999999999,0.7043,26.334173244820448,0.0018434419035853785,24844,0.0,301792,1064800,0.28342599549211117,,,2.5797499999988815,48.5834159999996,49.90142909999733
44,16,abs_std,0.0,0.5296,0.8896,-36.0,0.54,38.32212229310886,0.0018434419035853785,9969,0.598736113347287,123292,1064800,0.11578888054094666,0.026977480622468252,0.33224945892049923,2.563084000001936,31.207499999997168,31.797525600000753
44,32,all,,0.8674,0.8896,-2.2199999999999998,0.9333,16.14028512564777,0.0011074917813468216,48588,0.0,586976,1064800,0.5512546957175056,,,2.652000000001209,67.28995799999993,68.54103360000039
44,32,abs_std,0.0,0.6672,0.8896,-22.239999999999995,0.6839,28.677805437483737,0.0011074917813468216,19356,0.601630032106693,236192,1064800,0.22181818181818183,0.02726805781826943,0.33224945892049923,2.8783339999982616,42.021292000001154,141.59279109999972
44,64,all,,0.8841,0.8896,-0.5499999999999949,0.9664,5.662636072624043,0.00046951872318938244,96076,0.0,1157344,1064800,1.0869120961682945,,,3.3397919999984538,127.98974999999757,130.007025299998
44,64,abs_std,0.0,0.7128,0.8896,-17.679999999999996,0.7351,26.777610866347466,0.00046951872318938244,37964,0.6048544901952622,460000,1064800,0.4320060105184072,0.027452537046396854,0.33224945892049923,3.412083000000621,65.3480420000001,69.08930420000274
```

### low_rank_adjacency_k1.csv

```csv
model_seed,rank,factor_edge_rule,threshold_r,accuracy,dense_accuracy,accuracy_delta_pp,prediction_match_to_dense,max_logit_error_vs_dense,mean_weight_reconstruction_mse,factor_edges,factor_sparsity,factor_adjacency_bytes,dense_weight_bytes,storage_ratio_to_dense,threshold_min,threshold_max,conversion_time_ms,cpu_median_ms,cpu_p95_ms
42,4,abs_std,1.0,0.0952,0.8887,-79.35000000000001,0.096,100.9334341188086,0.011081431997185151,932,0.8538268506900878,14608,1064800,0.01371900826446281,0.050309880790411834,1.0316470474999546,2.776374999999831,13.029041999999436,13.25906669999899
42,8,abs_std,1.0,0.0799,0.8887,-80.88000000000001,0.0783,96.44891448536163,0.006414286062849252,1887,0.8520232120451694,26164,1064800,0.0245717505634861,0.050317806829722256,0.8909879536369243,2.5389169999989747,19.334082999998614,19.612182999999916
42,16,abs_std,1.0,0.2176,0.8887,-67.11,0.2234,92.68732177700879,0.003972569923901037,3680,0.8518757043954275,47824,1064800,0.04491359879789632,0.05032274779028427,0.8353527719042788,3.069166999999595,23.21162500000007,23.23986250000072
42,32,abs_std,1.0,0.2633,0.8887,-62.540000000000006,0.267,91.09358557150586,0.002477836198805684,7164,0.8525561867127686,89888,1064800,0.08441773102930128,0.05032200056688072,0.8353527719042788,2.8654590000005697,27.73754200000056,27.93801609999953
42,64,abs_std,1.0,0.2609,0.8887,-62.78,0.2708,85.68245548227354,0.0010566031256232032,14092,0.8533244514759148,173536,1064800,0.16297520661157025,0.05030658648499166,0.8353527719042788,3.4447499999998854,34.8162090000006,35.00445840000008
43,4,abs_std,1.0,0.1307,0.8915,-76.08,0.1299,82.45573434512987,0.011159125330898377,914,0.8566499372647428,14392,1064800,0.013516153268219384,0.05030292733551724,0.9688817640203822,2.6361670000003556,12.212500000000404,12.254386900000114
43,8,abs_std,1.0,0.1043,0.8915,-78.71999999999998,0.0997,78.3338553186852,0.006294705758395116,1854,0.8546110414052698,25768,1064800,0.02419984973703982,0.05030571314159968,0.8601231949614145,2.5884999999998826,18.409207999999566,18.452371100000953
43,16,abs_std,1.0,0.1811,0.8915,-71.03999999999999,0.1761,76.80948196121427,0.003761931790558209,3698,0.8511511833843182,48040,1064800,0.04511645379413975,0.05031796563542422,0.8160558669355713,2.5825839999988887,22.836665999999894,22.895203800000807
43,32,abs_std,1.0,0.2625,0.8915,-62.9,0.2599,77.01331489873529,0.0023353382166468426,7221,0.8513830575450728,90572,1064800,0.08506010518407213,0.05030801594869126,0.8160558669355713,2.8215829999993502,27.628166999999593,27.79830479999852
43,64,abs_std,1.0,0.2439,0.8915,-64.75999999999999,0.2404,77.78263157113516,0.0009938661324987478,14176,0.8524501436362879,174544,1064800,0.16392186326070624,0.05027960075782634,0.8160558669355713,3.2442910000014535,35.4552080000019,36.91395859999922
44,4,abs_std,1.0,0.0999,0.8896,-78.97,0.0982,51.59993402273955,0.005925288560389558,899,0.8590025094102886,14212,1064800,0.01334710743801653,0.050483850252414364,0.8165197972442829,2.597125000001199,11.741332999999798,11.871496399997383
44,8,abs_std,1.0,0.1019,0.8896,-78.77,0.0948,49.14607691087616,0.003176845946713413,1878,0.8527289836888331,26056,1064800,0.024470323065364386,0.05041515120509753,0.6964792580098643,2.4462919999983512,18.2624589999989,18.283608099999782
44,16,abs_std,1.0,0.3744,0.8896,-51.51999999999999,0.3755,44.83232113340093,0.0018434419035853785,3672,0.8521977137336982,47728,1064800,0.04482344102178813,0.05038102187899569,0.650876213043752,2.723959000000775,22.931083999999657,23.107295900002356
44,32,abs_std,1.0,0.3968,0.8896,-49.279999999999994,0.4048,45.552466420661936,0.0011074917813468216,7153,0.8527825800609203,89756,1064800,0.08429376408715251,0.050332385835819546,0.650876213043752,2.789749999998037,27.74675000000215,27.86982499999837
44,64,abs_std,1.0,0.3735,0.8896,-51.61,0.3769,46.140253134042126,0.00046951872318938244,13944,0.8548648986219243,171760,1064800,0.16130728775356876,0.050296976496684104,0.650876213043752,3.4874999999985334,35.49599999999842,35.659687500000814
```

### memory_benchmark.csv

```csv
nodes,sparsity,edges,dense_kb,list_kb,saved_pct
50,0.5,1233,9.77,14.45,-47.96
50,0.8,475,9.77,5.57,43.0
50,0.95,117,9.77,1.37,85.96
100,0.5,5008,39.06,58.69,-50.24
100,0.8,2049,39.06,24.01,38.53
100,0.95,496,39.06,5.81,85.12
250,0.5,31300,244.14,366.8,-50.24
250,0.8,12561,244.14,147.2,39.71
250,0.95,3247,244.14,38.05,84.41
500,0.5,125049,976.56,1465.42,-50.06
500,0.8,50067,976.56,586.72,39.92
500,0.95,12600,976.56,147.66,84.88
1000,0.5,499383,3906.25,5852.14,-49.81
1000,0.8,199390,3906.25,2336.6,40.18
1000,0.95,49683,3906.25,582.22,85.1
2000,0.5,1998727,15625.0,23422.58,-49.9
2000,0.8,798823,15625.0,9361.21,40.09
2000,0.95,199126,15625.0,2333.51,85.07
```

### statistical_edge_type_ablation.csv

```csv
model_seed,edge_policy,r,threshold_rule,accuracy,dense_accuracy,accuracy_delta_pp,prediction_match_to_dense,graph_vs_threshold_dense_match,max_output_error_vs_threshold_dense,overall_sparsity,nnz,positive_edges,negative_edges,threshold_fc1,threshold_fc2,threshold_fc3,dense_cpu_median_ms,dense_cpu_p95_ms,graph_cpu_median_ms,graph_cpu_p95_ms,conversion_time_ms,dense_peak_python_bytes,graph_peak_python_bytes,energy_joules
42,both_signs,0.0,layer statistics with signed edge policy,0.8493,0.8887,-3.939999999999999,0.892,1.0,3.552713678800501e-14,0.6115852742299024,103396,50525,52871,0.07887584910474542,0.08901424184579329,0.139083909552719,9.40437499999991,11.752158599999873,160.53929200000016,163.58360000000002,41.132749999999994,261176,271964,
42,both_signs,0.5,layer statistics with signed edge policy,0.66,0.8887,-22.87,0.6743,1.0,2.1316282072803006e-14,0.7615477084898572,63476,30028,33448,0.11406730939047455,0.12689784519012567,0.20143101132408062,9.381874999999873,11.386441799999858,85.95441599999987,86.53705840000008,27.10687499999942,261176,271940,
42,both_signs,1.0,layer statistics with signed edge policy,0.4542,0.8887,-43.45,0.4504,1.0,1.4210854715202004e-14,0.8581029301277235,37773,17424,20349,0.1492587696762037,0.16478144853445806,0.26377811309544225,10.26854200000038,11.428658200000186,71.34762499999958,71.83786659999996,18.250541999999648,261176,271940,
42,both_signs,1.5,layer statistics with signed edge policy,0.3643,0.8887,-52.44,0.3621,1.0,7.105427357601002e-15,0.9174981217129977,21962,9801,12161,0.18445022996193283,0.20266505187879044,0.3261252148668039,10.801209000000256,11.445108400000947,62.72700000000064,63.44124139999998,12.765915999999322,261176,271940,
42,both_signs,2.0,layer statistics with signed edge policy,0.1709,0.8887,-71.78,0.1692,1.0,2.6645352591003757e-15,0.9525394440270474,12634,5467,7167,0.21964169024766195,0.24054865522312283,0.3884723166381655,9.526582999999533,10.28866720000039,56.82487499999844,57.07922479999894,9.516790999999358,261176,271940,
42,positive_only,0.0,layer statistics with signed edge policy,0.1218,0.8887,-76.69,0.1225,1.0,4.547473508864641e-13,0.8008715251690458,53008,53008,0,0.07599981415633034,0.08327527514921108,0.09497034259379254,9.477874999999969,10.34670839999876,79.86379199999938,80.85678340000051,23.415584000000322,261176,271940,
42,positive_only,0.5,layer statistics with signed edge policy,0.1011,0.8887,-78.76,0.1008,1.0,2.2737367544323206e-13,0.8781930879038317,32425,32425,0,0.10945984828863164,0.11805845378581085,0.12969904627613177,9.757792000000265,13.258374999999845,68.63712500000041,69.23855840000002,16.40462499999984,261176,271940,
42,positive_only,1.0,layer statistics with signed edge policy,0.1022,0.8887,-78.65,0.1023,1.0,1.1368683772161603e-13,0.9270736288504884,19413,19413,0,0.14291988242093295,0.1528416324224106,0.16442774995847098,6.532625000001957,6.951141600001165,61.4709160000011,71.39371640000007,11.888583000001063,261176,271940,
42,positive_only,1.5,layer statistics with signed edge policy,0.0937,0.8887,-79.5,0.0938,1.0,5.684341886080802e-14,0.9573854244928625,11344,11344,0,0.1763799165532343,0.1876248110590104,0.1991564536408102,11.374499999998733,13.389800400001661,56.47975000000116,56.567408000000086,9.088792000000012,261176,271940,
42,positive_only,2.0,layer statistics with signed edge policy,0.093,0.8887,-79.57000000000001,0.093,1.0,1.4210854715202004e-14,0.9753343350864012,6566,6566,0,0.2098399506855356,0.22240798969561015,0.2338851573231494,8.692541999998582,9.397383400000336,52.32487500000005,52.53619140000012,7.371249999998497,261176,271940,
42,negative_only,0.0,layer statistics with signed edge policy,0.0948,0.8887,-79.39,0.0947,1.0,1.887379141862766e-15,0.8096619083395943,50668,0,50668,0.08197213892141005,0.09410623897013876,0.17836082833845499,9.895166999999816,10.70636619999803,76.72216699999979,78.87001620000262,22.445125000000843,261176,271940,
42,negative_only,0.5,layer statistics with signed edge policy,0.095,0.8887,-79.37,0.0955,1.0,7.216449660063518e-16,0.8830090157776108,31143,0,31143,0.11887449486623686,0.1343713482617886,0.25222186919812367,10.497999999998342,11.027041399997728,68.34045800000155,69.13043280000082,15.752166999998707,261176,271940,
42,negative_only,1.0,layer statistics with signed edge policy,0.0961,0.8887,-79.26,0.0971,1.0,5.551115123125783e-16,0.9308339594290007,18412,0,18412,0.15577685081106368,0.17463645755343843,0.32608291005779233,9.242959000001605,13.264024999999435,60.52724999999981,60.81952539999946,11.426584000002293,261176,271940,
42,negative_only,1.5,layer statistics with signed edge policy,0.1,0.8887,-78.87,0.1021,1.0,1.6653345369377348e-16,0.960022539444027,10642,0,10642,0.19267920675589048,0.21490156684508824,0.39994395091746104,9.463332999999352,10.721599999999398,55.67620899999781,55.93114180000214,8.719417000001783,261176,271940,
42,negative_only,2.0,layer statistics with signed edge policy,0.1,0.8887,-78.87,0.1021,1.0,1.3877787807814457e-16,0.9770210368144252,6117,0,6117,0.22958156270071728,0.25516667613673805,0.47380499177712965,11.61174999999659,16.65873299999845,52.39529199999993,52.53663279999898,7.083874999999296,261176,271940,
43,both_signs,0.0,layer statistics with signed edge policy,0.805,0.8915,-8.649999999999991,0.8415,1.0,3.552713678800501e-14,0.611190833959429,103501,50455,53046,0.0766435199766873,0.08769012614691707,0.1389717725968949,9.394458999999244,14.378533400001459,165.72179099999929,171.51219959999793,41.00937500000157,261176,271940,
43,both_signs,0.5,layer statistics with signed edge policy,0.7206,0.8915,-17.089999999999993,0.7446,1.0,2.1316282072803006e-14,0.7627873779113449,63146,29760,33386,0.11075598348159127,0.1249456445250145,0.19871589322225566,10.222834000000347,11.400491399999169,85.80758400000121,87.8934832000013,27.495124999997955,261176,271940,
43,both_signs,1.0,layer statistics with signed edge policy,0.4993,0.8915,-39.21999999999999,0.5125,1.0,1.4210854715202004e-14,0.8577272727272727,37873,17386,20487,0.14486844698649523,0.16220116290311193,0.2584600138476164,9.583457999994494,10.350324400002364,71.50204199999877,72.5174495999994,18.212041999998263,261176,271940,
43,both_signs,1.5,layer statistics with signed edge policy,0.3249,0.8915,-56.66,0.3297,1.0,7.105427357601002e-15,0.9166491359879789,22188,9944,12244,0.1789809104913992,0.19945668128120936,0.31820413447297724,15.953750000001321,16.42969939999972,63.16758299999492,63.742174999998724,12.796874999999375,261176,271940,
43,both_signs,2.0,layer statistics with signed edge policy,0.2735,0.8915,-61.79999999999999,0.2754,1.0,3.552713678800501e-15,0.9522126220886551,12721,5558,7163,0.21309337399630318,0.2367121996593068,0.37794825509833796,10.48650000000606,11.731033400000968,57.29220799999979,59.21184179999983,9.68741599999845,261176,271940,
43,positive_only,0.0,layer statistics with signed edge policy,0.1963,0.8915,-69.52,0.1942,1.0,4.547473508864641e-13,0.80045830202855,53118,53118,0,0.07385838122371556,0.08119280257895874,0.0918196328818746,9.415082999993274,11.419533200003684,78.07524999999771,79.83060840000178,23.301417000006097,261176,271940,
43,positive_only,0.5,layer statistics with signed edge policy,0.1832,0.8915,-70.83,0.1812,1.0,1.7053025658242404e-13,0.8787265214124719,32283,32283,0,0.10625292309680678,0.11498418971043176,0.12318815789032123,10.857500000000186,11.663217199998144,68.51537500000404,69.21839220000265,16.291500000001236,261176,271940,
43,positive_only,1.0,layer statistics with signed edge policy,0.1832,0.8915,-70.83,0.1812,1.0,8.526512829121202e-14,0.9268294515401954,19478,19478,0,0.138647464969898,0.14877557684190476,0.15455668289876787,9.689874999999404,11.448949999999058,61.498082999996484,61.82429140000352,11.930833000000973,261176,271940,
43,positive_only,1.5,layer statistics with signed edge policy,0.1893,0.8915,-70.22,0.188,1.0,1.4210854715202004e-14,0.9567881292261458,11503,11503,0,0.17104200684298923,0.1825669639733778,0.1859252079072145,9.449207999999487,10.836833400001922,56.238167000003614,56.60169179999883,9.058542000005332,261176,271940,
43,positive_only,2.0,layer statistics with signed edge policy,0.1476,0.8915,-74.39,0.1469,1.0,7.105427357601002e-15,0.9748685199098422,6690,6690,0,0.20343654871608047,0.2163583511048508,0.21729373291566112,9.642041999995854,10.601267200003406,52.638708000003476,53.11490059999784,7.423500000001582,261176,271940,
43,negative_only,0.0,layer statistics with signed edge policy,0.1,0.8915,-79.14999999999999,0.0986,1.0,2.1094237467877974e-15,0.8093651389932381,50747,0,50747,0.07964655185362685,0.09358360462833575,0.18078593423096948,9.859709000004102,11.728200400000333,75.59566700000175,78.92765019999928,22.481582999994032,261176,271940,
43,negative_only,0.5,layer statistics with signed edge policy,0.1,0.8915,-79.14999999999999,0.0986,1.0,7.771561172376096e-16,0.8833283245679939,31058,0,31058,0.1154586591875851,0.1334955055235285,0.2510144090997857,9.69062499999751,10.824233399996785,68.35658300000347,68.61490819999858,15.753084000003525,261176,271940,
43,negative_only,1.0,layer statistics with signed edge policy,0.1,0.8915,-79.14999999999999,0.0986,1.0,3.608224830031759e-16,0.9306611570247934,18458,0,18458,0.15127076652154337,0.1734074064187213,0.3212428839686019,10.393207999996434,11.053558399996177,60.9647080000002,61.34546700000243,11.455292000000838,261176,271940,
43,negative_only,1.5,layer statistics with signed edge policy,0.1,0.8915,-79.14999999999999,0.0986,1.0,1.6653345369377348e-16,0.9600676183320811,10630,0,10630,0.1870828738555016,0.21331930731391407,0.39147135883741807,10.565583000001766,13.929641599997922,55.54974999999729,55.82798339999897,8.787666999999999,261176,271940,
43,negative_only,2.0,layer statistics with signed edge policy,0.1,0.8915,-79.14999999999999,0.0986,1.0,6.938893903907228e-17,0.9770623591284748,6106,0,6106,0.22289498118945986,0.25323120820910683,0.46169983370623424,10.38025000000431,12.888508399998955,51.4547080000014,51.627633399998274,7.21975000000441,261176,271940,
44,both_signs,0.0,layer statistics with signed edge policy,0.8485,0.8896,-4.109999999999991,0.89,1.0,2.1316282072803006e-14,0.6102329075882795,103756,50570,53186,0.056119840352892914,0.06606979756017771,0.11104163848016105,11.985082999999008,38.511791400001975,171.08099999999382,174.93660019999737,40.70775000000282,261176,271940,
44,both_signs,0.5,layer statistics with signed edge policy,0.6878,0.8896,-20.18,0.7043,1.0,1.7763568394002505e-14,0.7653193087903831,62472,29425,33047,0.08112915885176528,0.09356556672280313,0.15810814903503873,9.91641599999582,10.288824799998508,88.9450829999987,101.97845019999932,28.90516699999779,261176,271940,
44,both_signs,1.0,layer statistics with signed edge policy,0.5452,0.8896,-34.43999999999999,0.5477,1.0,7.105427357601002e-15,0.8613561232156274,36907,16918,19989,0.10613847735063764,0.12106133588542856,0.2051746595899164,10.385083000002737,11.200632800000676,71.53179200000181,72.80481640000005,17.97000000000537,261176,271940,
44,both_signs,1.5,layer statistics with signed edge policy,0.3245,0.8896,-56.50999999999999,0.3243,1.0,3.552713678800501e-15,0.9189105935386928,21586,9659,11927,0.13114779584951003,0.14855710504805397,0.2522411701447941,11.411707999997134,15.05927540000016,64.22562499999884,64.26297499999691,12.57770899999855,261176,271940,
44,both_signs,2.0,layer statistics with signed edge policy,0.2717,0.8896,-61.78999999999999,0.2725,1.0,2.6645352591003757e-15,0.9529526671675432,12524,5418,7106,0.15615711434838236,0.1760528742106794,0.29930768069967173,10.348874999998259,10.750691200000517,57.226083000003314,59.9204499999999,9.46262500000472,261176,271940,
44,positive_only,0.0,layer statistics with signed edge policy,0.1942,0.8896,-69.53999999999999,0.1907,1.0,2.2737367544323206e-13,0.8009429000751315,52989,52989,0,0.05420447222855245,0.06221131372653519,0.07516372165853297,6.669624999993573,6.736933199998418,82.79616700000503,87.36111699999896,23.341124999994634,261176,271940,
44,positive_only,0.5,layer statistics with signed edge policy,0.1905,0.8896,-69.91,0.1861,1.0,8.526512829121202e-14,0.8806724267468069,31765,31765,0,0.07796331807812255,0.08753327153320192,0.10029373057388385,12.070917000002623,13.945949999995833,69.34800000000507,90.1398250000085,16.539916999995796,261176,271940,
44,positive_only,1.0,layer statistics with signed edge policy,0.1511,0.8896,-73.85,0.1482,1.0,4.263256414560601e-14,0.9291472577009767,18861,18861,0,0.10172216392769265,0.11285522933986866,0.12542373948923474,33.14183300000195,34.95806680000726,61.70420900001261,62.482074799999054,11.803874999998243,261176,271940,
44,positive_only,1.5,layer statistics with signed edge policy,0.1373,0.8896,-75.22999999999999,0.1355,1.0,1.4210854715202004e-14,0.9581855747558227,11131,11131,0,0.12548100977726276,0.1381771871465354,0.15055374840458566,9.742041999999174,10.343400199997177,56.60274999999615,57.38294999999596,9.290915999997651,261176,271940,
44,positive_only,2.0,layer statistics with signed edge policy,0.1191,0.8896,-77.05,0.118,1.0,3.552713678800501e-15,0.9758602554470323,6426,6426,0,0.14923985562683284,0.16349914495320214,0.17568375731993655,11.442375000001448,22.773408600005496,54.48924999998894,97.38538319999462,7.590625000005957,261176,271940,
44,negative_only,0.0,layer statistics with signed edge policy,0.1397,0.8896,-74.99,0.1376,1.0,9.43689570931383e-16,0.8081179564237415,51079,0,51079,0.05812106716556341,0.06973174739397774,0.14087419202781518,9.849500000001399,11.560200600001735,83.654750000008,247.5848669999891,27.70220799999379,261176,271940,
44,negative_only,0.5,layer statistics with signed edge policy,0.1219,0.8896,-76.77,0.119,1.0,2.7755575615628914e-16,0.8840683696468821,30861,0,30861,0.08433601360464736,0.0990250918442449,0.19602907005111386,8.977209000008202,12.703675399998815,133.73450000000275,158.25645020000536,16.29729100000077,261176,271940,
44,negative_only,1.0,layer statistics with signed edge policy,0.1111,0.8896,-77.85,0.1078,1.0,1.6653345369377348e-16,0.9319947407963937,18103,0,18103,0.11055096004373133,0.1283184362945121,0.2511839480744126,7.320750000005205,7.396200199991654,60.55366700000775,61.26479139999219,11.33995899999718,261176,271940,
44,negative_only,1.5,layer statistics with signed edge policy,0.1548,0.8896,-73.47999999999999,0.1517,1.0,8.326672684688674e-17,0.9605597295266717,10499,0,10499,0.13676590648281528,0.15761178074477927,0.30633882609771124,15.672917000003395,49.25318280000112,56.020875000001524,58.41761639999277,8.811957999995457,261176,271940,
44,negative_only,2.0,layer statistics with signed edge policy,0.1553,0.8896,-73.42999999999999,0.1536,1.0,8.326672684688674e-17,0.9771187077385425,6091,0,6091,0.16298085292189923,0.18690512519504643,0.36149370412100995,13.627959000004353,45.41826680000156,56.05216699999005,81.60852439999644,8.002167000000782,261176,271940,
```

### statistical_graph_conversion.csv

```csv
model_seed,edge_policy,r,threshold_rule,accuracy,dense_accuracy,accuracy_delta_pp,prediction_match_to_dense,graph_vs_threshold_dense_match,max_output_error_vs_threshold_dense,overall_sparsity,nnz,positive_edges,negative_edges,threshold_fc1,threshold_fc2,threshold_fc3,dense_cpu_median_ms,dense_cpu_p95_ms,graph_cpu_median_ms,graph_cpu_p95_ms,conversion_time_ms,dense_peak_python_bytes,graph_peak_python_bytes,energy_joules
42,both_signs,0.0,layer statistics with signed edge policy,0.8493,0.8887,-3.939999999999999,0.892,1.0,3.552713678800501e-14,0.6115852742299024,103396,50525,52871,0.07887584910474542,0.08901424184579329,0.139083909552719,15.16966700000033,15.787974999999932,213.0221669999992,219.5443082,39.58925000000002,261176,271964,
42,both_signs,0.5,layer statistics with signed edge policy,0.66,0.8887,-22.87,0.6743,1.0,2.1316282072803006e-14,0.7615477084898572,63476,30028,33448,0.11406730939047455,0.12689784519012567,0.20143101132408062,8.564459000000468,8.785791599999726,88.49787499999984,94.5769416000001,25.53666599999982,261176,271940,
42,both_signs,1.0,layer statistics with signed edge policy,0.4542,0.8887,-43.45,0.4504,1.0,1.4210854715202004e-14,0.8581029301277235,37773,17424,20349,0.1492587696762037,0.16478144853445806,0.26377811309544225,8.192708000001048,11.636183400000633,77.66033300000075,100.03352480000096,16.246457999999464,261176,271940,
42,both_signs,1.5,layer statistics with signed edge policy,0.3643,0.8887,-52.44,0.3621,1.0,7.105427357601002e-15,0.9174981217129977,21962,9801,12161,0.18445022996193283,0.20266505187879044,0.3261252148668039,9.17595800000015,9.636608399998892,63.2223329999988,64.26274179999929,11.213833000001117,261176,271940,
42,both_signs,2.0,layer statistics with signed edge policy,0.1709,0.8887,-71.78,0.1692,1.0,2.6645352591003757e-15,0.9525394440270474,12634,5467,7167,0.21964169024766195,0.24054865522312283,0.3884723166381655,9.98020799999999,11.325533599999105,73.16587500000082,114.62493319999894,7.661750000000467,261176,271940,
43,both_signs,0.0,layer statistics with signed edge policy,0.805,0.8915,-8.649999999999991,0.8415,1.0,3.552713678800501e-14,0.611190833959429,103501,50455,53046,0.0766435199766873,0.08769012614691707,0.1389717725968949,9.271957999999358,9.871567199999731,175.81554100000218,352.4270088000001,39.727291000000164,261176,271940,
43,both_signs,0.5,layer statistics with signed edge policy,0.7206,0.8915,-17.089999999999993,0.7446,1.0,2.1316282072803006e-14,0.7627873779113449,63146,29760,33386,0.11075598348159127,0.1249456445250145,0.19871589322225566,27.42500000000092,91.2655421999993,86.79050000000288,99.15474139999745,25.26620900000154,261176,271940,
43,both_signs,1.0,layer statistics with signed edge policy,0.4993,0.8915,-39.21999999999999,0.5125,1.0,1.4210854715202004e-14,0.8577272727272727,37873,17386,20487,0.14486844698649523,0.16220116290311193,0.2584600138476164,8.354584000002774,9.317857799999274,71.85924999999926,72.45435840000098,16.719333000001058,261176,271940,
43,both_signs,1.5,layer statistics with signed edge policy,0.3249,0.8915,-56.66,0.3297,1.0,7.105427357601002e-15,0.9166491359879789,22188,9944,12244,0.1789809104913992,0.19945668128120936,0.31820413447297724,9.640999999998456,10.0424665999995,63.214416000000995,65.82167479999868,10.977541999999119,261176,271940,
43,both_signs,2.0,layer statistics with signed edge policy,0.2735,0.8915,-61.79999999999999,0.2754,1.0,3.552713678800501e-15,0.9522126220886551,12721,5558,7163,0.21309337399630318,0.2367121996593068,0.37794825509833796,18.325042000000735,21.595475000000164,56.513208999998454,56.97415039999996,7.7341659999987655,261176,271940,
44,both_signs,0.0,layer statistics with signed edge policy,0.8485,0.8896,-4.109999999999991,0.89,1.0,2.1316282072803006e-14,0.6102329075882795,103756,50570,53186,0.056119840352892914,0.06606979756017771,0.11104163848016105,8.211374999998355,8.865558200000834,183.89183300000056,355.89266639999903,39.971957999998864,261176,271940,
44,both_signs,0.5,layer statistics with signed edge policy,0.6878,0.8896,-20.18,0.7043,1.0,1.7763568394002505e-14,0.7653193087903831,62472,29425,33047,0.08112915885176528,0.09356556672280313,0.15810814903503873,10.064999999997326,10.566092000000538,87.86587500000564,90.87561660000176,27.523625000000607,261176,271940,
44,both_signs,1.0,layer statistics with signed edge policy,0.5452,0.8896,-34.43999999999999,0.5477,1.0,7.105427357601002e-15,0.8613561232156274,36907,16918,19989,0.10613847735063764,0.12106133588542856,0.2051746595899164,8.263624999997887,11.682191800001362,72.8065409999985,73.75536680000323,16.453874999996287,261176,271940,
44,both_signs,1.5,layer statistics with signed edge policy,0.3245,0.8896,-56.50999999999999,0.3243,1.0,3.552713678800501e-15,0.9189105935386928,21586,9659,11927,0.13114779584951003,0.14855710504805397,0.2522411701447941,6.937708999998904,7.057283599996822,63.323957999998015,159.92813319999752,10.799792000000252,261176,271940,
44,both_signs,2.0,layer statistics with signed edge policy,0.2717,0.8896,-61.78999999999999,0.2725,1.0,2.6645352591003757e-15,0.9529526671675432,12524,5418,7106,0.15615711434838236,0.1760528742106794,0.29930768069967173,8.594875000000002,39.23589160000346,57.07729199999534,60.02315039999928,7.618874999998582,261176,271940,
```

## B. Cora and PubMed GCN summary

Source: `origin/main:results/summary_gpu/summary.md`

# GCN results summary

Generated by `scripts/summarize_gcn_results.py` from `results/gpu`. Latency measured on CPU (or any non-CUDA device) is for debugging only and is not a GPU result.

## cora

### Training (checkpoint)

| Best epoch | Val acc | Test acc | Seed | Hidden | Dropout | Trained with |
|:---|---:|---:|---:|---:|---:|---:|
| 45 | 81.00% | 82.10% | 42 | 64 | 0.5 | COO |

### Prediction equivalence · cuda:1

| Format | Test acc | Acc diff (pp) | Agree (all) | Agree (test) | Mean \|Δlogit\| | Max \|Δlogit\| | allclose | Equivalent |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 82.10% | +0.00 | 100.00% | 100.00% | 2.2e-08 | 9.5e-07 | yes | yes |
| coo | 82.10% | +0.00 | 100.00% | 100.00% | 0.0e+00 | 0.0e+00 | yes | yes |
| csr | 82.10% | +0.00 | 100.00% | 100.00% | 3.0e-08 | 7.2e-07 | yes | yes |

All formats equivalent: yes (reference: COO; allclose atol=1e-5, rtol=1e-4)

### Adjacency memory

![Adjacency memory](cora_adjacency_memory.png)

| Format | Bytes | Size | % of dense | Components (bytes) |
|:---|---:|---:|---:|---:|
| dense | 29,333,056 | 29.3 MB | 100.00% | values 29,333,056 |
| coo | 265,280 | 265.3 KB | 0.90% | values 53,056 + indices 212,224 |
| csr | 180,840 | 180.8 KB | 0.62% | values 53,056 + col_indices 106,112 + crow_indices 21,672 |

### Inference latency · cuda:1

![Inference latency · cuda:1](cora_latency_cuda1.png)

| Format | Reps | Median (ms) | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Peak CUDA alloc | Peak CUDA reserved | Matches COO |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 3 | 0.245 | 0.246 | 0.003 | 0.243 | 0.256 | 55.2 MB | 69.2 MB | yes |
| coo | 3 | 0.458 | 0.459 | 0.007 | 0.448 | 0.486 | 27.6 MB | 41.9 MB | yes |
| csr | 3 | 0.288 | 0.291 | 0.006 | 0.283 | 0.308 | 26.8 MB | 41.9 MB | yes |

## pubmed

### Prediction equivalence · cuda:1

| Format | Test acc | Acc diff (pp) | Agree (all) | Agree (test) | Mean \|Δlogit\| | Max \|Δlogit\| | allclose | Equivalent |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 79.70% | +0.00 | 100.00% | 100.00% | 2.9e-08 | 4.8e-07 | yes | yes |
| coo | 79.70% | +0.00 | 100.00% | 100.00% | 0.0e+00 | 0.0e+00 | yes | yes |
| csr | 79.70% | +0.00 | 100.00% | 100.00% | 3.5e-08 | 9.5e-07 | yes | yes |

All formats equivalent: yes (reference: COO; allclose atol=1e-5, rtol=1e-4)

### Adjacency memory

![Adjacency memory](pubmed_adjacency_memory.png)

| Format | Bytes | Size | % of dense | Components (bytes) |
|:---|---:|---:|---:|---:|
| dense | 1,555,040,356 | 1.6 GB | 100.00% | values 1,555,040,356 |
| coo | 2,167,300 | 2.2 MB | 0.14% | values 433,460 + indices 1,733,840 |
| csr | 1,458,124 | 1.5 MB | 0.09% | values 433,460 + col_indices 866,920 + crow_indices 157,744 |

### Inference latency · cuda:1

![Inference latency · cuda:1](pubmed_latency_cuda1.png)

| Format | Reps | Median (ms) | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Peak CUDA alloc | Peak CUDA reserved | Matches COO |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 3 | 4.987 | 4.994 | 0.012 | 4.977 | 5.019 | 1.6 GB | 1.6 GB | yes |
| coo | 3 | 0.451 | 0.460 | 0.047 | 0.441 | 0.810 | 72.2 MB | 86.0 MB | yes |
| csr | 3 | 0.281 | 0.284 | 0.006 | 0.274 | 0.304 | 65.4 MB | 86.0 MB | yes |


## C. Synthetic size and density sweep summary

Source: `origin/main:results/synthetic/summary/summary.md`

# Synthetic sweep results

Generated by `scripts/summarize_synthetic_results.py` from `results/synthetic`. Uniform random G(n, m) graphs, untrained two-layer GCN with fixed random weights, logits checked against COO on CPU. Latency and peak memory: median over graph seeds of the per-seed median, range = spread over seeds. Crossover estimates interpolate between neighboring sweep points.

## pilot_cuda1

Device: cuda:1. 9 runs.

### Graphs

| Nodes | Edges (m) | Avg degree | Density | nnz(Â) | Graph seeds | Same graph in every format |
|:---|---:|---:|---:|---:|---:|---:|
| 1,000 | 4,000 | 8.00 | 0.801% | 9,000 | 42 | yes |

### Latency (ms)

| Graph | dense | coo | csr | Fastest |
|:---|---:|---:|---:|---:|
| 1,000 | 0.207 | 0.447 | 0.276 | dense |

### Adjacency memory

| Graph | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 1,000 | 4.0 MB | 180.0 KB | 116.0 KB | csr |

### Peak GPU memory

| Graph | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 1,000 | 13.3 MB | 10.1 MB | 9.7 MB | csr |

### Equivalence

| Graph | Max \|Δlogit\| dense | Max \|Δlogit\| coo | Max \|Δlogit\| csr | Runs | All equivalent |
|:---|---:|---:|---:|---:|---:|
| 1,000 | 3.3e-07 | 3.3e-07 | 3.3e-07 | 9 | yes |

All runs equivalent to the CPU COO reference: yes (allclose atol=1e-5, rtol=1e-4, 100% argmax agreement)

## size_cuda1

Device: cuda:1. 135 runs.

### Graphs

| Nodes | Edges (m) | Avg degree | Density | nnz(Â) | Graph seeds | Same graph in every format |
|:---|---:|---:|---:|---:|---:|---:|
| 1,000 | 4,000 | 8.00 | 0.801% | 9,000 | 42, 43, 44 | yes |
| 5,000 | 20,000 | 8.00 | 0.16% | 45,000 | 42, 43, 44 | yes |
| 10,000 | 40,000 | 8.00 | 0.08% | 90,000 | 42, 43, 44 | yes |
| 20,000 | 80,000 | 8.00 | 0.04% | 180,000 | 42, 43, 44 | yes |
| 40,000 | 160,000 | 8.00 | 0.02% | 360,000 | 42, 43, 44 | yes |

### Latency (ms)

![Latency (ms)](size_cuda1_latency.png)

| Nodes | dense | coo | csr | Fastest |
|:---|---:|---:|---:|---:|
| 1,000 | 0.207 (0.204–0.209) | 0.446 (0.445–0.447) | 0.276 (0.275–0.278) | dense |
| 5,000 | 0.449 (0.449–0.449) | 0.447 (0.446–0.449) | 0.275 (0.274–0.275) | csr |
| 10,000 | 1.438 (1.431–1.438) | 0.448 (0.446–0.448) | 0.274 (0.273–0.277) | csr |
| 20,000 | 5.006 (5.000–5.019) | 0.452 (0.452–0.456) | 0.278 (0.275–0.278) | csr |
| 40,000 | 20.820 (20.818–20.878) | 0.609 (0.607–0.609) | 0.363 (0.363–0.363) | csr |

### Adjacency memory

![Adjacency memory](size_cuda1_adjacency_memory.png)

| Nodes | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 1,000 | 4.0 MB | 180.0 KB | 116.0 KB | csr |
| 5,000 | 100.0 MB | 900.0 KB | 580.0 KB | csr |
| 10,000 | 400.0 MB | 1.8 MB | 1.2 MB | csr |
| 20,000 | 1.6 GB | 3.6 MB | 2.3 MB | csr |
| 40,000 | 6.4 GB | 7.2 MB | 4.6 MB | csr |

### Peak GPU memory

![Peak GPU memory](size_cuda1_peak_memory.png)

| Nodes | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 1,000 | 13.3 MB | 10.1 MB | 9.7 MB | csr |
| 5,000 | 113.2 MB | 16.2 MB | 14.4 MB | csr |
| 10,000 | 417.1 MB | 24.6 MB | 20.3 MB | csr |
| 20,000 | 1.6 GB | 39.1 MB | 32.7 MB | csr |
| 40,000 | 6.4 GB | 70.9 MB | 55.9 MB | csr |

### Equivalence

| Nodes | Max \|Δlogit\| dense | Max \|Δlogit\| coo | Max \|Δlogit\| csr | Runs | All equivalent |
|:---|---:|---:|---:|---:|---:|
| 1,000 | 3.3e-07 | 3.3e-07 | 3.3e-07 | 27 | yes |
| 5,000 | 2.4e-07 | 2.4e-07 | 2.4e-07 | 27 | yes |
| 10,000 | 4.8e-07 | 4.8e-07 | 4.8e-07 | 27 | yes |
| 20,000 | 6.0e-07 | 6.0e-07 | 6.0e-07 | 27 | yes |
| 40,000 | 4.8e-07 | 4.8e-07 | 4.8e-07 | 27 | yes |

All runs equivalent to the CPU COO reference: yes (allclose atol=1e-5, rtol=1e-4, 100% argmax agreement)

### Crossovers with dense

| Metric | Format | Crosses dense | Estimate | Better than dense |
|:---|---:|---:|---:|---:|
| Latency | coo | between 1,000 and 10,000 | tied at 5,000 | above the crossover |
| Latency | csr | between 1,000 and 5,000 | ≈ 1,600 | above the crossover |
| Adjacency bytes | coo | not in this range | - | at every point |
| Adjacency bytes | csr | not in this range | - | at every point |
| Peak GPU memory | coo | not in this range | - | at every point |
| Peak GPU memory | csr | not in this range | - | at every point |

Estimates interpolate between the two neighboring sweep points in log(nodes). Differences under 2% of dense count as ties.

## density_cuda1

Device: cuda:1. 216 runs.

### Graphs

| Nodes | Edges (m) | Avg degree | Density | nnz(Â) | Graph seeds | Same graph in every format |
|:---|---:|---:|---:|---:|---:|---:|
| 5,000 | 12,498 | 5.00 | 0.1% | 29,996 | 42, 43, 44 | yes |
| 5,000 | 124,975 | 49.99 | 1% | 254,950 | 42, 43, 44 | yes |
| 5,000 | 624,875 | 249.95 | 5% | 1,254,750 | 42, 43, 44 | yes |
| 5,000 | 1,249,750 | 499.90 | 10% | 2,504,500 | 42, 43, 44 | yes |
| 5,000 | 2,499,500 | 999.80 | 20% | 5,004,000 | 42, 43, 44 | yes |
| 5,000 | 3,749,250 | 1499.70 | 30% | 7,503,500 | 42, 43, 44 | yes |
| 5,000 | 4,374,125 | 1749.65 | 35% | 8,753,250 | 42, 43, 44 | yes |
| 5,000 | 4,999,000 | 1999.60 | 40% | 10,003,000 | 42, 43, 44 | yes |

### Latency (ms)

![Latency (ms)](density_cuda1_latency.png)

| Density | dense | coo | csr | Fastest |
|:---|---:|---:|---:|---:|
| 0.1% | 0.449 (0.449–0.449) | 0.448 (0.448–0.449) | 0.276 (0.272–0.278) | csr |
| 1% | 0.449 (0.449–0.449) | 0.453 (0.453–0.456) | 0.277 (0.277–0.277) | csr |
| 5% | 0.449 (0.448–0.449) | 1.069 (1.068–1.070) | 0.426 (0.426–0.426) | csr |
| 10% | 0.449 (0.449–0.449) | 1.889 (1.888–1.889) | 0.711 (0.710–0.712) | dense |
| 20% | 0.449 (0.449–0.449) | 3.510 (3.290–3.511) | 1.280 (1.280–1.280) | dense |
| 30% | 0.449 (0.449–0.449) | 5.138 (4.783–5.138) | 1.848 (1.848–1.849) | dense |
| 35% | 0.449 (0.448–0.450) | 5.528 (5.528–5.529) | 2.129 (2.128–2.129) | dense |
| 40% | 0.449 (0.449–0.450) | 6.294 (6.293–6.295) | 2.416 (2.416–2.417) | dense |

### Adjacency memory

![Adjacency memory](density_cuda1_adjacency_memory.png)

| Density | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 0.1% | 100.0 MB | 599.9 KB | 400.0 KB | csr |
| 1% | 100.0 MB | 5.1 MB | 3.1 MB | csr |
| 5% | 100.0 MB | 25.1 MB | 15.1 MB | csr |
| 10% | 100.0 MB | 50.1 MB | 30.1 MB | csr |
| 20% | 100.0 MB | 100.1 MB | 60.1 MB | csr |
| 30% | 100.0 MB | 150.1 MB | 90.1 MB | csr |
| 35% | 100.0 MB | 175.1 MB | 105.1 MB | dense |
| 40% | 100.0 MB | 200.1 MB | 120.1 MB | dense |

### Peak GPU memory

![Peak GPU memory](density_cuda1_peak_memory.png)

| Density | dense | coo | csr | Smallest |
|:---|---:|---:|---:|---:|
| 0.1% | 113.2 MB | 15.8 MB | 14.2 MB | csr |
| 1% | 113.2 MB | 21.2 MB | 17.0 MB | csr |
| 5% | 113.2 MB | 47.2 MB | 30.1 MB | csr |
| 10% | 113.2 MB | 75.8 MB | 45.7 MB | csr |
| 20% | 113.2 MB | 137.6 MB | 77.1 MB | csr |
| 30% | 113.2 MB | 195.9 MB | 107.3 MB | csr |
| 35% | 113.2 MB | 227.0 MB | 122.4 MB | dense |
| 40% | 113.2 MB | 256.8 MB | 138.3 MB | dense |

### Equivalence

| Density | Max \|Δlogit\| dense | Max \|Δlogit\| coo | Max \|Δlogit\| csr | Runs | All equivalent |
|:---|---:|---:|---:|---:|---:|
| 0.1% | 4.8e-07 | 4.8e-07 | 4.8e-07 | 27 | yes |
| 1% | 8.9e-08 | 8.9e-08 | 8.9e-08 | 27 | yes |
| 5% | 8.2e-08 | 7.5e-08 | 8.2e-08 | 27 | yes |
| 10% | 7.1e-08 | 6.7e-08 | 6.3e-08 | 27 | yes |
| 20% | 8.2e-08 | 7.5e-08 | 7.8e-08 | 27 | yes |
| 30% | 6.3e-08 | 7.1e-08 | 6.3e-08 | 27 | yes |
| 35% | 7.1e-08 | 7.8e-08 | 6.9e-08 | 27 | yes |
| 40% | 7.5e-08 | 8.0e-08 | 8.2e-08 | 27 | yes |

All runs equivalent to the CPU COO reference: yes (allclose atol=1e-5, rtol=1e-4, 100% argmax agreement)

### Crossovers with dense

| Metric | Format | Crosses dense | Estimate | Better than dense |
|:---|---:|---:|---:|---:|
| Latency | coo | not in this range | - | at no point (tied at 0.1%, 1%) |
| Latency | csr | between 5% and 10% | ≈ 5.4% | below the crossover |
| Adjacency bytes | coo | between 10% and 30% | tied at 20% | below the crossover |
| Adjacency bytes | csr | between 30% and 35% | ≈ 33% | below the crossover |
| Peak GPU memory | coo | between 10% and 20% | ≈ 16% | below the crossover |
| Peak GPU memory | csr | between 30% and 35% | ≈ 32% | below the crossover |

Estimates interpolate between the two neighboring sweep points. Differences under 2% of dense count as ties.


## D. GCN pruning and error-analysis summary

Source: `origin/main:results/pruning/summary/summary.md`

# Pruning and error-analysis results

Generated by `scripts/summarize_pruning_results.py`. One frozen checkpoint per dataset, no retraining. Pruning runs use CSR. Format error compares storage formats on the same graph; pruning effects compare a pruned graph with the original graph. Accuracy differences are in percentage points (pp); logit differences are raw logit units. Ranges are observed min–max spreads, not confidence intervals. Method and settings: `docs/pruning_and_error_analysis.md`.

## cora

Device cuda:1 (NVIDIA GeForce RTX 3090). Checkpoint `checkpoints/cora_seed42_gpu.pt` (sha256 347fe63a0d2c4e81, model seed 42, best epoch 45, val acc 81.0%). 51 pruning runs, none failed.

### 1. Unpruned format comparison (dense / COO / CSR)

| Format | Test acc | Acc diff (pp) | Agree (all) | Agree (test) | Mean \|Δlogit\| | ε_logit (max) | allclose | Adjacency | Peak alloc | Peak reserved | Latency ms [rep range] |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 82.1% | +0.00 | 100.00% | 100.00% | 2.2e-08 | 9.5e-07 | yes | 29.3 MB | 55.2 MB | 69.2 MB | 0.245 [0.245–0.245] |
| coo | 82.1% | +0.00 | 100.00% | 100.00% | 0.0e+00 | 0.0e+00 | yes | 265.3 KB | 27.6 MB | 41.9 MB | 0.458 [0.456–0.459] |
| csr | 82.1% | +0.00 | 100.00% | 100.00% | 3.0e-08 | 7.2e-07 | yes | 180.8 KB | 26.8 MB | 41.9 MB | 0.288 [0.288–0.289] |

Reference: COO on cuda:1. allclose(atol=1e-5, rtol=1e-4). Latency and peak memory from scripts/benchmark_gcn.py (peak counters reset before warm-up, as in the Cora baseline).

### 2. Pruning results (CSR)

| Method | Seed | Removed | Test acc | Loss test (pp) | Loss val (pp) | Disagree (all) | Disagree (test) | Adjacency | Peak alloc | Latency ms [rep range] |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | - | 0.0% | 82.1% | +0.0 | +0.0 | 0.0% | 0.0% | 180.8 KB | 26.8 MB | 0.288 [0.288–0.290] |
| random | 101 | 10.0% | 80.8% | +1.3 | -0.2 | 2.4% | 2.9% | 168.2 KB | 26.7 MB | 0.289 [0.287–0.291] |
| random | 102 | 10.0% | 81.7% | +0.4 | +0.4 | 2.9% | 3.1% | 168.2 KB | 26.7 MB | 0.289 [0.284–0.289] |
| random | 103 | 10.0% | 81.2% | +0.9 | +0.4 | 3.0% | 2.9% | 168.2 KB | 26.7 MB | 0.288 [0.286–0.289] |
| random | 101 | 25.0% | 80.1% | +2.0 | +0.2 | 5.9% | 6.6% | 149.2 KB | 26.7 MB | 0.287 [0.286–0.288] |
| random | 102 | 25.0% | 80.2% | +1.9 | +1.8 | 6.0% | 6.4% | 149.2 KB | 26.7 MB | 0.288 [0.287–0.290] |
| random | 103 | 25.0% | 80.3% | +1.8 | +2.4 | 5.8% | 6.6% | 149.2 KB | 26.7 MB | 0.287 [0.286–0.288] |
| random | 101 | 50.0% | 78.1% | +4.0 | +3.4 | 10.0% | 10.3% | 117.5 KB | 26.7 MB | 0.287 [0.287–0.289] |
| random | 102 | 50.0% | 78.3% | +3.8 | +2.8 | 10.7% | 11.3% | 117.5 KB | 26.7 MB | 0.291 [0.288–0.292] |
| random | 103 | 50.0% | 77.1% | +5.0 | +6.4 | 10.3% | 10.7% | 117.5 KB | 26.7 MB | 0.289 [0.284–0.292] |
| random | 101 | 75.0% | 74.8% | +7.3 | +7.8 | 16.0% | 15.2% | 85.8 KB | 26.7 MB | 0.288 [0.288–0.290] |
| random | 102 | 75.0% | 74.9% | +7.2 | +7.8 | 15.8% | 16.1% | 85.8 KB | 26.7 MB | 0.290 [0.283–0.306] |
| random | 103 | 75.0% | 74.2% | +7.9 | +8.6 | 16.7% | 17.0% | 85.8 KB | 26.7 MB | 0.288 [0.282–0.288] |
| feature similarity | - | 10.0% | 80.8% | +1.3 | +2.2 | 3.9% | 2.9% | 168.2 KB | 26.7 MB | 0.285 [0.283–0.290] |
| feature similarity | - | 25.0% | 78.1% | +4.0 | +3.6 | 7.7% | 7.6% | 149.2 KB | 26.7 MB | 0.290 [0.289–0.291] |
| feature similarity | - | 50.0% | 77.2% | +4.9 | +7.0 | 13.1% | 12.9% | 117.5 KB | 26.7 MB | 0.285 [0.285–0.287] |
| feature similarity | - | 75.0% | 74.1% | +8.0 | +7.8 | 16.9% | 17.5% | 85.8 KB | 26.7 MB | 0.288 [0.287–0.292] |

Loss = original − pruned accuracy, in pp; negative means pruning improved accuracy. Disagreement is against the original graph's predictions with the same checkpoint.

### Random pruning across pruning seeds

| Removed | Seeds | Test acc mean [min–max] | Loss test pp mean [min–max] | Disagree test mean [min–max] |
|:---|---:|---:|---:|---:|
| 10.0% | 3 | 81.2% [80.8%–81.7%] | +0.9 [+0.4–+1.3] | 3.0% [2.9%–3.1%] |
| 25.0% | 3 | 80.2% [80.1%–80.3%] | +1.9 [+1.8–+2.0] | 6.5% [6.4%–6.6%] |
| 50.0% | 3 | 77.8% [77.1%–78.3%] | +4.3 [+3.8–+5.0] | 10.8% [10.3%–11.3%] |
| 75.0% | 3 | 74.6% [74.2%–74.9%] | +7.5 [+7.2–+7.9] | 16.1% [15.2%–17.0%] |

### 3. Accuracy vs edges removed

![3. Accuracy vs edges removed](cora_accuracy_vs_removed.png)

### 4. Peak memory vs edges removed

![4. Peak memory vs edges removed](cora_peak_memory_vs_removed.png)

### 5. Inference latency vs edges removed

![5. Inference latency vs edges removed](cora_latency_vs_removed.png)

### 6. Accuracy vs peak memory

![6. Accuracy vs peak memory](cora_accuracy_vs_peak_memory.png)

### Pruned graphs, preparation time and latency repetitions

| Condition | Removed / original edges | Retained | nnz (normalized) | Density | Isolated before self-loops | Order ms | Select+normalize+convert ms | Transfer ms | Rep medians (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | 0 / 5,278 | 5,278 | 13,264 | 0.1440% | 0 | 0.0 | 3.9 | 143.8 | 0.288, 0.288, 0.290 |
| random s101 10% | 527 / 5,278 | 4,751 | 12,210 | 0.1296% | 53 | 0.2 | 3.8 | 147.2 | 0.287, 0.289, 0.291 |
| random s102 10% | 527 / 5,278 | 4,751 | 12,210 | 0.1296% | 58 | 0.2 | 3.8 | 144.1 | 0.289, 0.289, 0.284 |
| random s103 10% | 527 / 5,278 | 4,751 | 12,210 | 0.1296% | 76 | 0.2 | 3.8 | 144.4 | 0.286, 0.288, 0.289 |
| random s101 25% | 1,319 / 5,278 | 3,959 | 10,626 | 0.1080% | 178 | 0.2 | 3.5 | 145.0 | 0.287, 0.288, 0.286 |
| random s102 25% | 1,319 / 5,278 | 3,959 | 10,626 | 0.1080% | 176 | 0.2 | 3.5 | 144.1 | 0.290, 0.288, 0.287 |
| random s103 25% | 1,319 / 5,278 | 3,959 | 10,626 | 0.1080% | 188 | 0.2 | 3.5 | 143.7 | 0.288, 0.287, 0.286 |
| random s101 50% | 2,639 / 5,278 | 2,639 | 7,986 | 0.0720% | 486 | 0.2 | 3.0 | 142.9 | 0.287, 0.287, 0.289 |
| random s102 50% | 2,639 / 5,278 | 2,639 | 7,986 | 0.0720% | 477 | 0.2 | 2.9 | 148.1 | 0.291, 0.292, 0.288 |
| random s103 50% | 2,639 / 5,278 | 2,639 | 7,986 | 0.0720% | 521 | 0.2 | 3.0 | 148.8 | 0.284, 0.292, 0.289 |
| random s101 75% | 3,958 / 5,278 | 1,320 | 5,348 | 0.0360% | 1,108 | 0.2 | 2.5 | 143.4 | 0.288, 0.290, 0.288 |
| random s102 75% | 3,958 / 5,278 | 1,320 | 5,348 | 0.0360% | 1,131 | 0.2 | 2.5 | 146.3 | 0.290, 0.306, 0.283 |
| random s103 75% | 3,958 / 5,278 | 1,320 | 5,348 | 0.0360% | 1,178 | 0.2 | 2.5 | 143.5 | 0.288, 0.282, 0.288 |
| feature similarity 10% | 527 / 5,278 | 4,751 | 12,210 | 0.1296% | 74 | 52.7 | 4.3 | 148.2 | 0.290, 0.283, 0.285 |
| feature similarity 25% | 1,319 / 5,278 | 3,959 | 10,626 | 0.1080% | 175 | 53.9 | 3.9 | 146.2 | 0.291, 0.289, 0.290 |
| feature similarity 50% | 2,639 / 5,278 | 2,639 | 7,986 | 0.0720% | 527 | 52.7 | 3.1 | 147.5 | 0.285, 0.287, 0.285 |
| feature similarity 75% | 3,958 / 5,278 | 1,320 | 5,348 | 0.0360% | 1,202 | 54.7 | 2.5 | 140.7 | 0.288, 0.287, 0.292 |

Order ms = scoring/ordering the edges (0 for the original graph). None of these are included in inference latency.

### 7a. Format error: same graph, different format (reference COO on the same device)

| Graph | Format vs COO | Mean \|Δlogit\| | ε_logit | allclose | Acc diff test (pp) | \|Acc diff\| (pp) | Disagree all / test | margin > 2ε all / test | Disagreements with margin > 2ε |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | dense | 2.2e-08 | 4.8e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| original graph | csr | 3.0e-08 | 7.2e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| random s101 50% | dense | 1.3e-08 | 4.8e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| random s101 50% | csr | 2.4e-08 | 7.2e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| feature similarity 50% | dense | 1.4e-08 | 4.8e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| feature similarity 50% | csr | 2.4e-08 | 4.8e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |

All formats equivalent on every verified graph: yes.

### 7b. Pruning effects: pruned vs original graph (CSR, same checkpoint)

| Pruned graph vs original (CSR) | Mean \|Δlogit\| | ε_logit | Loss test (pp) | Disagree all / test | margin > 2ε all / test | Disagreements with margin > 2ε | \|loss\| ≤ disagreement |
|:---|---:|---:|---:|---:|---:|---:|---:|
| random s101 10% | 0.053 | 4.064 | +1.3 | 2.4% / 2.9% | 88.5% / 87.6% | 0 | yes |
| random s102 10% | 0.055 | 3.283 | +0.4 | 2.9% / 3.1% | 87.2% / 86.4% | 0 | yes |
| random s103 10% | 0.057 | 4.049 | +0.9 | 3.0% / 2.9% | 87.3% / 86.2% | 0 | yes |
| random s101 25% | 0.114 | 4.064 | +2.0 | 5.9% / 6.6% | 74.8% / 72.1% | 0 | yes |
| random s102 25% | 0.113 | 3.283 | +1.9 | 6.0% / 6.4% | 74.4% / 73.8% | 0 | yes |
| random s103 25% | 0.115 | 4.049 | +1.8 | 5.8% / 6.6% | 75.0% / 71.8% | 0 | yes |
| random s101 50% | 0.203 | 4.064 | +4.0 | 10.0% / 10.3% | 57.8% / 54.7% | 0 | yes |
| random s102 50% | 0.203 | 3.283 | +3.8 | 10.7% / 11.3% | 58.4% / 56.4% | 0 | yes |
| random s103 50% | 0.209 | 4.049 | +5.0 | 10.3% / 10.7% | 57.3% / 53.9% | 0 | yes |
| random s101 75% | 0.310 | 4.064 | +7.3 | 16.0% / 15.2% | 40.0% / 36.7% | 0 | yes |
| random s102 75% | 0.317 | 4.064 | +7.2 | 15.8% / 16.1% | 38.8% / 36.5% | 0 | yes |
| random s103 75% | 0.313 | 4.049 | +7.9 | 16.7% / 17.0% | 39.1% / 35.3% | 0 | yes |
| feature similarity 10% | 0.067 | 4.049 | +1.3 | 3.9% / 2.9% | 85.9% / 85.7% | 0 | yes |
| feature similarity 25% | 0.133 | 4.049 | +4.0 | 7.7% / 7.6% | 72.0% / 67.6% | 0 | yes |
| feature similarity 50% | 0.234 | 4.049 | +4.9 | 13.1% / 12.9% | 52.7% / 49.4% | 0 | yes |
| feature similarity 75% | 0.338 | 4.886 | +8.0 | 16.9% / 17.5% | 36.0% / 33.1% | 0 | yes |

margin > 2ε is sufficient for an unchanged prediction, so the 'Disagreements with margin > 2ε' column must be 0. Recomputed in float64 from the saved logits.

### Checks

- every pruning run matches COO on CPU for its own graph: yes
- accuracy and disagreement identical across repetitions: yes
- same checkpoint in every run: yes
- logits bit-identical across repetitions in 8 of 17 conditions (sparse GPU kernels are not bit-reproducible between processes)
- original-graph logits recomputed in every run: max difference between processes 2.4e-07, identical predictions: yes

## pubmed

Device cuda:1 (NVIDIA GeForce RTX 3090). Checkpoint `checkpoints/pubmed_seed42_gpu.pt` (sha256 05dae13dd0ffa1bb, model seed 42, best epoch 59, val acc 80.8%). 51 pruning runs, none failed.

### 1. Unpruned format comparison (dense / COO / CSR)

| Format | Test acc | Acc diff (pp) | Agree (all) | Agree (test) | Mean \|Δlogit\| | ε_logit (max) | allclose | Adjacency | Peak alloc | Peak reserved | Latency ms [rep range] |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 79.7% | +0.00 | 100.00% | 100.00% | 2.9e-08 | 4.8e-07 | yes | 1.6 GB | 1.6 GB | 1.6 GB | 4.987 [4.985–5.010] |
| coo | 79.7% | +0.00 | 100.00% | 100.00% | 0.0e+00 | 0.0e+00 | yes | 2.2 MB | 72.2 MB | 86.0 MB | 0.451 [0.450–0.455] |
| csr | 79.7% | +0.00 | 100.00% | 100.00% | 3.5e-08 | 9.5e-07 | yes | 1.5 MB | 65.4 MB | 86.0 MB | 0.281 [0.278–0.284] |

Reference: COO on cuda:1. allclose(atol=1e-5, rtol=1e-4). Latency and peak memory from scripts/benchmark_gcn.py (peak counters reset before warm-up, as in the Cora baseline).

### 2. Pruning results (CSR)

| Method | Seed | Removed | Test acc | Loss test (pp) | Loss val (pp) | Disagree (all) | Disagree (test) | Adjacency | Peak alloc | Latency ms [rep range] |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | - | 0.0% | 79.7% | +0.0 | +0.0 | 0.0% | 0.0% | 1.5 MB | 65.4 MB | 0.276 [0.275–0.279] |
| random | 101 | 10.0% | 79.0% | +0.7 | +1.0 | 2.5% | 1.8% | 1.4 MB | 65.3 MB | 0.280 [0.279–0.280] |
| random | 102 | 10.0% | 79.6% | +0.1 | +0.2 | 2.5% | 1.9% | 1.4 MB | 65.3 MB | 0.281 [0.278–0.282] |
| random | 103 | 10.0% | 79.1% | +0.6 | +0.8 | 2.3% | 1.8% | 1.4 MB | 65.3 MB | 0.280 [0.280–0.280] |
| random | 101 | 25.0% | 78.8% | +0.9 | +1.8 | 4.9% | 4.6% | 1.2 MB | 65.1 MB | 0.281 [0.278–0.281] |
| random | 102 | 25.0% | 79.0% | +0.7 | -0.2 | 5.2% | 3.4% | 1.2 MB | 65.1 MB | 0.282 [0.276–0.293] |
| random | 103 | 25.0% | 78.9% | +0.8 | +1.6 | 4.7% | 3.9% | 1.2 MB | 65.1 MB | 0.280 [0.277–0.281] |
| random | 101 | 50.0% | 78.0% | +1.7 | +2.4 | 8.7% | 8.5% | 926.2 KB | 64.8 MB | 0.280 [0.276–0.280] |
| random | 102 | 50.0% | 78.8% | +0.9 | +1.8 | 8.8% | 7.3% | 926.2 KB | 64.8 MB | 0.278 [0.277–0.279] |
| random | 103 | 50.0% | 77.7% | +2.0 | +3.2 | 8.8% | 9.5% | 926.2 KB | 64.8 MB | 0.278 [0.278–0.282] |
| random | 101 | 75.0% | 76.3% | +3.4 | +3.4 | 12.3% | 11.9% | 660.3 KB | 64.6 MB | 0.277 [0.276–0.280] |
| random | 102 | 75.0% | 76.6% | +3.1 | +3.6 | 12.4% | 11.8% | 660.3 KB | 64.6 MB | 0.279 [0.275–0.281] |
| random | 103 | 75.0% | 76.6% | +3.1 | +3.8 | 12.5% | 13.0% | 660.3 KB | 64.6 MB | 0.280 [0.278–0.284] |
| feature similarity | - | 10.0% | 79.0% | +0.7 | +2.6 | 3.6% | 3.0% | 1.4 MB | 65.3 MB | 0.281 [0.279–0.283] |
| feature similarity | - | 25.0% | 78.0% | +1.7 | +3.2 | 6.7% | 6.1% | 1.2 MB | 65.1 MB | 0.281 [0.280–0.282] |
| feature similarity | - | 50.0% | 77.7% | +2.0 | +3.6 | 11.0% | 10.3% | 926.2 KB | 64.8 MB | 0.279 [0.276–0.281] |
| feature similarity | - | 75.0% | 76.8% | +2.9 | +6.2 | 14.3% | 13.6% | 660.3 KB | 64.6 MB | 0.281 [0.277–0.285] |

Loss = original − pruned accuracy, in pp; negative means pruning improved accuracy. Disagreement is against the original graph's predictions with the same checkpoint.

### Random pruning across pruning seeds

| Removed | Seeds | Test acc mean [min–max] | Loss test pp mean [min–max] | Disagree test mean [min–max] |
|:---|---:|---:|---:|---:|
| 10.0% | 3 | 79.2% [79.0%–79.6%] | +0.5 [+0.1–+0.7] | 1.8% [1.8%–1.9%] |
| 25.0% | 3 | 78.9% [78.8%–79.0%] | +0.8 [+0.7–+0.9] | 4.0% [3.4%–4.6%] |
| 50.0% | 3 | 78.2% [77.7%–78.8%] | +1.5 [+0.9–+2.0] | 8.4% [7.3%–9.5%] |
| 75.0% | 3 | 76.5% [76.3%–76.6%] | +3.2 [+3.1–+3.4] | 12.2% [11.8%–13.0%] |

### 3. Accuracy vs edges removed

![3. Accuracy vs edges removed](pubmed_accuracy_vs_removed.png)

### 4. Peak memory vs edges removed

![4. Peak memory vs edges removed](pubmed_peak_memory_vs_removed.png)

### 5. Inference latency vs edges removed

![5. Inference latency vs edges removed](pubmed_latency_vs_removed.png)

### 6. Accuracy vs peak memory

![6. Accuracy vs peak memory](pubmed_accuracy_vs_peak_memory.png)

### Pruned graphs, preparation time and latency repetitions

| Condition | Removed / original edges | Retained | nnz (normalized) | Density | Isolated before self-loops | Order ms | Select+normalize+convert ms | Transfer ms | Rep medians (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | 0 / 44,324 | 44,324 | 108,365 | 0.0228% | 0 | 0.0 | 17.3 | 150.9 | 0.279, 0.276, 0.275 |
| random s101 10% | 4,432 / 44,324 | 39,892 | 99,501 | 0.0205% | 936 | 1.2 | 16.0 | 149.7 | 0.280, 0.280, 0.279 |
| random s102 10% | 4,432 / 44,324 | 39,892 | 99,501 | 0.0205% | 917 | 1.2 | 15.9 | 151.9 | 0.282, 0.278, 0.281 |
| random s103 10% | 4,432 / 44,324 | 39,892 | 99,501 | 0.0205% | 919 | 1.2 | 15.7 | 155.7 | 0.280, 0.280, 0.280 |
| random s101 25% | 11,081 / 44,324 | 33,243 | 86,203 | 0.0171% | 2,532 | 1.2 | 14.8 | 151.9 | 0.281, 0.278, 0.281 |
| random s102 25% | 11,081 / 44,324 | 33,243 | 86,203 | 0.0171% | 2,465 | 1.2 | 14.7 | 151.9 | 0.282, 0.293, 0.276 |
| random s103 25% | 11,081 / 44,324 | 33,243 | 86,203 | 0.0171% | 2,499 | 1.2 | 14.5 | 152.3 | 0.281, 0.280, 0.277 |
| random s101 50% | 22,162 / 44,324 | 22,162 | 64,041 | 0.0114% | 5,753 | 1.2 | 12.0 | 153.4 | 0.276, 0.280, 0.280 |
| random s102 50% | 22,162 / 44,324 | 22,162 | 64,041 | 0.0114% | 5,627 | 1.2 | 11.8 | 153.5 | 0.279, 0.278, 0.277 |
| random s103 50% | 22,162 / 44,324 | 22,162 | 64,041 | 0.0114% | 5,705 | 1.2 | 11.9 | 153.3 | 0.278, 0.278, 0.282 |
| random s101 75% | 33,243 / 44,324 | 11,081 | 41,879 | 0.0057% | 10,129 | 1.2 | 8.3 | 154.6 | 0.280, 0.277, 0.276 |
| random s102 75% | 33,243 / 44,324 | 11,081 | 41,879 | 0.0057% | 10,020 | 1.2 | 8.2 | 159.4 | 0.275, 0.281, 0.279 |
| random s103 75% | 33,243 / 44,324 | 11,081 | 41,879 | 0.0057% | 10,026 | 1.2 | 8.1 | 154.9 | 0.284, 0.280, 0.278 |
| feature similarity 10% | 4,432 / 44,324 | 39,892 | 99,501 | 0.0205% | 1,079 | 177.5 | 16.8 | 149.8 | 0.279, 0.281, 0.283 |
| feature similarity 25% | 11,081 / 44,324 | 33,243 | 86,203 | 0.0171% | 2,921 | 176.8 | 15.4 | 150.7 | 0.282, 0.281, 0.280 |
| feature similarity 50% | 22,162 / 44,324 | 22,162 | 64,041 | 0.0114% | 6,632 | 176.4 | 13.3 | 150.9 | 0.281, 0.279, 0.276 |
| feature similarity 75% | 33,243 / 44,324 | 11,081 | 41,879 | 0.0057% | 11,404 | 177.6 | 10.0 | 152.1 | 0.281, 0.277, 0.285 |

Order ms = scoring/ordering the edges (0 for the original graph). None of these are included in inference latency.

### 7a. Format error: same graph, different format (reference COO on the same device)

| Graph | Format vs COO | Mean \|Δlogit\| | ε_logit | allclose | Acc diff test (pp) | \|Acc diff\| (pp) | Disagree all / test | margin > 2ε all / test | Disagreements with margin > 2ε |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original graph | dense | 2.9e-08 | 4.8e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| original graph | csr | 3.5e-08 | 9.5e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| random s101 50% | dense | 2.1e-08 | 9.5e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| random s101 50% | csr | 2.6e-08 | 9.5e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| feature similarity 50% | dense | 2.0e-08 | 9.5e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |
| feature similarity 50% | csr | 2.5e-08 | 9.5e-07 | yes | +0.00 | 0.00 | 0.00% / 0.00% | 100.0% / 100.0% | 0 |

All formats equivalent on every verified graph: yes.

### 7b. Pruning effects: pruned vs original graph (CSR, same checkpoint)

| Pruned graph vs original (CSR) | Mean \|Δlogit\| | ε_logit | Loss test (pp) | Disagree all / test | margin > 2ε all / test | Disagreements with margin > 2ε | \|loss\| ≤ disagreement |
|:---|---:|---:|---:|---:|---:|---:|---:|
| random s101 10% | 0.072 | 2.850 | +0.7 | 2.5% / 1.8% | 90.6% / 92.2% | 0 | yes |
| random s102 10% | 0.073 | 2.960 | +0.1 | 2.5% / 1.9% | 90.7% / 90.4% | 0 | yes |
| random s103 10% | 0.074 | 3.705 | +0.6 | 2.3% / 1.8% | 90.7% / 91.5% | 0 | yes |
| random s101 25% | 0.160 | 3.728 | +0.9 | 4.9% / 4.6% | 79.4% / 80.2% | 0 | yes |
| random s102 25% | 0.159 | 3.779 | +0.7 | 5.2% / 3.4% | 79.8% / 82.5% | 0 | yes |
| random s103 25% | 0.160 | 3.705 | +0.8 | 4.7% / 3.9% | 79.8% / 81.1% | 0 | yes |
| random s101 50% | 0.304 | 3.728 | +1.7 | 8.7% / 8.5% | 62.0% / 62.0% | 0 | yes |
| random s102 50% | 0.300 | 3.779 | +0.9 | 8.8% / 7.3% | 62.8% / 64.0% | 0 | yes |
| random s103 50% | 0.305 | 3.929 | +2.0 | 8.8% / 9.5% | 62.1% / 62.3% | 0 | yes |
| random s101 75% | 0.458 | 3.728 | +3.4 | 12.3% / 11.9% | 44.1% / 43.4% | 0 | yes |
| random s102 75% | 0.457 | 3.785 | +3.1 | 12.4% / 11.8% | 44.3% / 42.7% | 0 | yes |
| random s103 75% | 0.459 | 3.929 | +3.1 | 12.5% / 13.0% | 43.6% / 43.7% | 0 | yes |
| feature similarity 10% | 0.098 | 3.929 | +0.7 | 3.6% / 3.0% | 87.9% / 88.7% | 0 | yes |
| feature similarity 25% | 0.206 | 3.929 | +1.7 | 6.7% / 6.1% | 74.9% / 73.8% | 0 | yes |
| feature similarity 50% | 0.364 | 3.929 | +2.0 | 11.0% / 10.3% | 55.8% / 56.4% | 0 | yes |
| feature similarity 75% | 0.502 | 3.955 | +2.9 | 14.3% / 13.6% | 39.7% / 40.6% | 0 | yes |

margin > 2ε is sufficient for an unchanged prediction, so the 'Disagreements with margin > 2ε' column must be 0. Recomputed in float64 from the saved logits.

### Checks

- every pruning run matches COO on CPU for its own graph: yes
- accuracy and disagreement identical across repetitions: yes
- same checkpoint in every run: yes
- logits bit-identical across repetitions in 4 of 17 conditions (sparse GPU kernels are not bit-reproducible between processes)
- original-graph logits recomputed in every run: max difference between processes 4.8e-07, identical predictions: yes


## E. MLP follow-up summary

Source: `origin/mlp-followup-experiments:results/mlp_followup/summary_cuda1/summary.md`

# MLP follow-up experiments: statistical pruning, recovery, protected output layer, LoRA, INT8

Results from `results/mlp_followup/cuda1`; baselines (original dense model, magnitude pruning without fine-tuning) from `results/mlp/cuda1`. Model seeds: 42, 43, 44. Values are means over model seeds, ranges in parentheses are min - max. Test accuracy is reported for the configuration selected on validation data. Every deployed format is checked against a dense implementation of the same modified model.

![accuracy_vs_memory.png](accuracy_vs_memory.png)
![latency_by_model.png](latency_by_model.png)

## Combined results

| Experiment | Model | Format | Sparsity | Test acc | vs original (pp) | Stored bytes | Resident b256 | Peak b1 | Peak b256 | Latency b1 (ms) | b32 | b256 | Matches reference |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baselines (original sweep) | Original, FP32 dense | FP32 dense | 0.0% | 88.99% (88.87% - 89.15%) | +0.00 | 1,064,800 | 1.9 MB | 9.6 MB | 11 MB | 0.1184 (0.1182 - 0.1186) | 0.1326 (0.1314 - 0.1333) | 0.1326 (0.1318 - 0.1333) | - |
| Baselines (original sweep) | Magnitude 80%, pruning only | CSR | 80.0% | 75.95% (69.79% - 79.54%) | -13.04 (-19.36 - -9.42) | 642,184 | 1.5 MB (1.4 MB - 1.5 MB) | 655 KB (654.3 KB - 655.4 KB) | 2.1 MB (2.1 MB - 2.1 MB) | 0.2625 (0.2618 - 0.2638) | 0.2699 (0.2694 - 0.2704) | 0.2743 (0.2736 - 0.2749) | yes |
| Baselines (original sweep) | Magnitude 90%, pruning only | CSR | 90.0% | 56.86% (53.55% - 61.92%) | -32.14 (-35.60 - -27.04) | 322,744 | 1.1 MB (1.1 MB - 1.1 MB) | 335.5 KB (334.8 KB - 335.9 KB) | 1.8 MB (1.8 MB - 1.8 MB) | 0.2638 (0.2631 - 0.2647) | 0.2738 (0.2736 - 0.2742) | 0.2722 (0.2708 - 0.2747) | yes |
| Statistical pruning | Statistical, k = 0.5 | CSR | 44.7% (44.2% - 45.0%) | 88.38% (88.08% - 88.77%) | -0.61 (-1.07 - -0.19) | 1,770,980 (1,761,700 - 1,785,688) | 2.6 MB (2.6 MB - 2.6 MB) | 1.8 MB (1.8 MB - 1.8 MB) | 3.4 MB (3.4 MB - 3.4 MB) | 0.2658 (0.2648 - 0.2672) | 0.2755 (0.2743 - 0.2769) | 0.4932 (0.4918 - 0.4948) | yes |
| Statistical pruning | Magnitude, count of k = 0.5 | CSR | 44.7% (44.2% - 45.0%) | 88.48% (88.29% - 88.71%) | -0.51 (-0.86 - -0.25) | 1,770,980 (1,761,700 - 1,785,688) | 2.6 MB (2.6 MB - 2.6 MB) | 1.8 MB (1.8 MB - 1.8 MB) | 3.4 MB (3.4 MB - 3.4 MB) | 0.2644 (0.2635 - 0.2654) | 0.2737 (0.2695 - 0.2764) | 0.4884 (0.4839 - 0.4923) | yes |
| Statistical pruning | Statistical, k = 1 | CSR | 73.2% (73.1% - 73.4%) | 75.64% (73.99% - 77.81%) | -13.36 (-15.16 - -11.15) | 859,136 (851,992 - 863,920) | 1.7 MB (1.7 MB - 1.7 MB) | 872.8 KB (865.3 KB - 877.6 KB) | 2.5 MB (2.5 MB - 2.5 MB) | 0.2638 (0.2628 - 0.2651) | 0.2734 (0.2728 - 0.2744) | 0.2990 (0.2965 - 0.3014) | yes |
| Statistical pruning | Magnitude, count of k = 1 | CSR | 73.2% (73.1% - 73.4%) | 81.19% (79.91% - 82.90%) | -7.80 (-9.24 - -6.06) | 859,136 (851,992 - 863,920) | 1.7 MB (1.7 MB - 1.7 MB) | 872.8 KB (865.3 KB - 877.1 KB) | 2.5 MB (2.5 MB - 2.5 MB) | 0.2636 (0.2616 - 0.2648) | 0.2727 (0.2713 - 0.2739) | 0.2971 (0.2952 - 0.2983) | yes |
| Statistical pruning | Statistical, k = 1.5 | CSR | 87.8% (87.7% - 88.0%) | 43.75% (43.40% - 44.08%) | -45.25 (-45.75 - -44.88) | 393,524 (387,484 - 397,552) | 1.2 MB (1.2 MB - 1.2 MB) | 406.9 KB (400.4 KB - 411.1 KB) | 2 MB (2 MB - 2 MB) | 0.2643 (0.2624 - 0.2657) | 0.2728 (0.2715 - 0.2746) | 0.2744 (0.2721 - 0.2763) | yes |
| Statistical pruning | Magnitude, count of k = 1.5 | CSR | 87.8% (87.7% - 88.0%) | 63.81% (58.92% - 66.97%) | -25.18 (-30.23 - -21.90) | 393,524 (387,484 - 397,552) | 1.2 MB (1.2 MB - 1.2 MB) | 407 KB (400.4 KB - 411.6 KB) | 2 MB (2 MB - 2 MB) | 0.2640 (0.2630 - 0.2646) | 0.2728 (0.2712 - 0.2758) | 0.2743 (0.2721 - 0.2764) | yes |
| Statistical pruning | Statistical, k = 2 | CSR | 94.6% (94.6% - 94.7%) | 24.04% (20.71% - 26.45%) | -64.95 (-68.16 - -62.51) | 174,272 (172,000 - 175,468) | 981.8 KB (980 KB - 983 KB) | 187.7 KB (185.9 KB - 188.9 KB) | 1.8 MB (1.8 MB - 1.8 MB) | 0.2632 (0.2617 - 0.2660) | 0.2717 (0.2705 - 0.2740) | 0.2760 (0.2753 - 0.2766) | yes |
| Statistical pruning | Magnitude, count of k = 2 | CSR | 94.6% (94.6% - 94.7%) | 41.29% (38.11% - 45.43%) | -47.70 (-50.76 - -43.53) | 174,272 (172,000 - 175,468) | 982.2 KB (979.5 KB - 983.6 KB) | 188.1 KB (185.3 KB - 189.4 KB) | 1.8 MB (1.8 MB - 1.8 MB) | 0.2653 (0.2648 - 0.2655) | 0.2718 (0.2706 - 0.2736) | 0.2723 (0.2718 - 0.2727) | yes |
| Pruning + fine-tuning | Magnitude 80% + fine-tune | CSR | 80.0% | 89.36% (89.24% - 89.48%) | +0.36 (+0.20 - +0.61) | 642,184 | 1.5 MB (1.4 MB - 1.5 MB) | 656 KB (655.4 KB - 656.4 KB) | 2.3 MB (2.3 MB - 2.3 MB) | 0.2628 (0.2616 - 0.2643) | 0.2709 (0.2703 - 0.2716) | 0.2744 (0.2734 - 0.2762) | yes |
| Pruning + fine-tuning | Magnitude 90% + fine-tune | CSR | 90.0% | 88.81% (88.73% - 88.86%) | -0.19 (-0.32 - -0.01) | 322,744 | 1.1 MB (1.1 MB - 1.1 MB) | 336.6 KB (335.9 KB - 336.9 KB) | 2 MB (2 MB - 2 MB) | 0.2643 (0.2626 - 0.2655) | 0.2710 (0.2703 - 0.2722) | 0.2738 (0.2726 - 0.2749) | yes |
| Protect the output layer | fc3 dense, 80% bytes, pruning only | CSR + dense fc3 | 79.7% | 79.93% (76.44% - 82.82%) | -9.06 (-12.43 - -6.14) | 642,184 | 1.4 MB (1.4 MB - 1.4 MB) | 9.2 MB (9.2 MB - 9.2 MB) | 10.8 MB (10.8 MB - 10.8 MB) | 0.2610 (0.2600 - 0.2625) | 0.2630 (0.2617 - 0.2638) | 0.2670 (0.2659 - 0.2678) | yes |
| Protect the output layer | fc3 dense, 90% bytes, pruning only | CSR + dense fc3 | 89.7% | 68.81% (64.61% - 71.21%) | -20.18 (-24.54 - -17.66) | 322,744 | 1.1 MB (1.1 MB - 1.1 MB) | 8.9 MB (8.9 MB - 8.9 MB) | 10.5 MB (10.5 MB - 10.5 MB) | 0.2610 (0.2597 - 0.2626) | 0.2627 (0.2621 - 0.2634) | 0.2645 (0.2640 - 0.2648) | yes |
| Protect the output layer | fc3 dense, 80% bytes + fine-tune | CSR + dense fc3 | 79.7% | 89.51% (89.32% - 89.70%) | +0.52 (+0.36 - +0.83) | 642,184 | 1.4 MB (1.4 MB - 1.4 MB) | 9.2 MB (9.2 MB - 9.2 MB) | 10.8 MB (10.8 MB - 10.8 MB) | 0.2605 (0.2601 - 0.2609) | 0.2639 (0.2631 - 0.2651) | 0.2664 (0.2652 - 0.2677) | yes |
| Protect the output layer | fc3 dense, 90% bytes + fine-tune | CSR + dense fc3 | 89.7% | 88.95% (88.80% - 89.06%) | -0.04 (-0.16 - +0.10) | 322,744 | 1.1 MB (1.1 MB - 1.1 MB) | 8.9 MB (8.9 MB - 8.9 MB) | 10.5 MB (10.5 MB - 10.5 MB) | 0.2607 (0.2587 - 0.2621) | 0.2634 (0.2624 - 0.2643) | 0.2655 (0.2648 - 0.2663) | yes |
| Pruning + LoRA | Magnitude 80% + LoRA | CSR + adapters | 80.0% | 89.21% (89.08% - 89.37%) | +0.22 (-0.07 - +0.50) | 667,688 | 1.5 MB (1.5 MB - 1.5 MB) | 9.2 MB (9.2 MB - 9.2 MB) | 10.9 MB (10.9 MB - 10.9 MB) | 0.4703 (0.4698 - 0.4707) | 0.4773 (0.4745 - 0.4798) | 0.4770 (0.4754 - 0.4788) | yes |
| Pruning + LoRA | Magnitude 90% + LoRA | CSR + adapters | 90.0% | 88.68% (88.21% - 88.96%) | -0.32 (-0.94 - +0.09) | 348,248 | 1.2 MB (1.2 MB - 1.2 MB) | 8.9 MB (8.9 MB - 8.9 MB) | 10.6 MB (10.6 MB - 10.6 MB) | 0.4705 (0.4698 - 0.4712) | 0.4740 (0.4735 - 0.4749) | 0.4736 (0.4723 - 0.4750) | yes |
| INT8 without pruning | Original, INT8 weight-only | INT8 weight-only | 0.0% | 88.99% (88.90% - 89.10%) | +0.00 (-0.05 - +0.03) | 267,840 | 1.1 MB | 10.7 MB | 11.5 MB | 0.2682 (0.2670 - 0.2699) | 0.2863 (0.2858 - 0.2871) | 0.2828 (0.2823 - 0.2832) | yes |
| INT8 without pruning | Original, INT8 W8A8 | INT8 W8A8 | 0.0% | 89.00% (88.88% - 89.10%) | +0.00 (-0.05 - +0.05) | 273,312 | 1.1 MB | 444.9 KB | 2.9 MB | 0.9336 (0.9305 - 0.9376) | 0.8913 (0.8893 - 0.8943) | 0.8970 (0.8962 - 0.8975) | yes |

Stored bytes: weight storage including indices, INT8 scales and LoRA adapters (biases, 1,640 B, excluded). Resident: torch.cuda.memory_allocated before the first pass (stored tensors, biases and the input batch). Peak: torch.cuda.max_memory_allocated over the timed passes; formats that run a dense matmul (FP32 dense, dense fc3, LoRA adapters, INT8) also hold the cuBLAS workspace. Latency: median of 50 synchronized passes after 20 warm-ups, median over repetitions, mean over seeds.

## 1. Statistical pruning vs matched global magnitude

The statistical rule scores higher than global magnitude with the same retained count at 0 of 4 thresholds (by the mean over seeds).

![Statistical vs magnitude](statistical_vs_magnitude.png)

| k | Sparsity | Per-layer sparsity, statistical (fc1 / fc2 / fc3 %) | Per-layer, matched magnitude | Test acc, statistical | Test acc, matched magnitude | Difference (pp) | Stored bytes (both, CSR) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| k = 0.5 | 44.66% (44.20% - 44.95%) | 45.0 / 42.5 / 34.8 | 45.5 / 39.1 / 24.0 | 88.38% (88.08% - 88.77%) | 88.48% (88.29% - 88.71%) | -0.10 (-0.21 - +0.06) | 1,770,980 (1,761,700 - 1,785,688) |
| k = 1 | 73.21% (73.06% - 73.43%) | 73.4 / 71.7 / 71.2 | 74.0 / 67.5 / 47.9 | 75.64% (73.99% - 77.81%) | 81.19% (79.91% - 82.90%) | -5.55 (-5.92 - -5.09) | 859,136 (851,992 - 863,920) |
| k = 1.5 | 87.78% (87.66% - 87.97%) | 87.8 / 87.4 / 89.4 | 88.3 / 84.1 / 67.2 | 43.75% (43.40% - 44.08%) | 63.81% (58.92% - 66.97%) | -20.07 (-23.21 - -15.52) | 393,524 (387,484 - 397,552) |
| k = 2 | 94.65% (94.61% - 94.72%) | 94.6 / 94.7 / 95.7 | 95.0 / 92.6 / 77.6 | 24.04% (20.71% - 26.45%) | 41.29% (38.11% - 45.43%) | -17.25 (-18.98 - -15.38) | 174,272 (172,000 - 175,468) |

Per matrix: keep w when |w - mean| > k * std (population std of that matrix's original weights, biases excluded). The matched baseline is global magnitude pruning that keeps exactly the same total number of weights, so both store the same CSR bytes. No fine-tuning.

## 2. Pruning + fine-tuning

| Sparsity | Pruning only (test) | Fine-tuned (test) | Fine-tuned (val) | Stored bytes | Selected on validation |
|:---|---:|---:|---:|---:|---:|
| 80% | 75.95% (69.79% - 79.54%) | 89.36% (89.24% - 89.48%) | 89.49% (89.26% - 89.76%) | 642,184 | m42: lr 0.001 ep 5, m43: lr 0.001 ep 4, m44: lr 0.001 ep 4 |
| 90% | 56.86% (53.55% - 61.92%) | 88.81% (88.73% - 88.86%) | 89.08% (88.86% - 89.50%) | 322,744 | m42: lr 0.001 ep 8, m43: lr 0.001 ep 7, m44: lr 0.001 ep 10 |

Masks fixed during fine-tuning (10 epochs per learning rate in [0.001, 0.0003, 0.0001]; Adam, batch 128); removed weights stay exactly zero, so the CSR bytes equal the pruning-only model's.

## 3. Protect the output layer

| Matched to | Target bytes (exp. 2) | Byte mismatch | Model sparsity | fc3 dense, pruning only | fc3 dense + fine-tune | All pruned + fine-tune (exp. 2) |
|:---|---:|---:|---:|---:|---:|---:|
| 80% | 642,184 | +0 | 79.75% | 79.93% (76.44% - 82.82%) | 89.51% (89.32% - 89.70%) | 89.36% (89.24% - 89.48%) |
| 90% | 322,744 | +0 | 89.75% | 68.81% (64.61% - 71.21%) | 88.95% (88.80% - 89.06%) | 88.81% (88.73% - 88.86%) |

fc3 stays dense and unpruned; fc1 and fc2 are pruned by global magnitude with the retained count chosen so the stored weight bytes (CSR fc1 + fc2, dense fc3) match experiment 2's all-CSR model. The same fine-tuning procedure as experiment 2.

## 4. Pruning + LoRA

| Sparsity | Pruning only (test) | LoRA (test) | Fine-tune (test) | Adapter bytes | Stored bytes (CSR + adapters) | Latency b1: LoRA vs pruning only (ms) | Latency b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 80% | 75.95% (69.79% - 79.54%) | 89.21% (89.08% - 89.37%) | 89.36% (89.24% - 89.48%) | 25,504 | 667,688 | 0.4703 vs 0.2625 | 0.4770 vs 0.2743 |
| 90% | 56.86% (53.55% - 61.92%) | 88.68% (88.21% - 88.96%) | 88.81% (88.73% - 88.86%) | 25,504 | 348,248 | 0.4705 vs 0.2638 | 0.4736 vs 0.2722 |

Rank-4 adapters (alpha 4) on fc1, fc2, fc3; pruned weights and biases frozen; same budget as experiment 2. At inference the adapters run as a separate low-rank product next to the CSR weights.

## 5. INT8 without pruning

| Format | Test acc | vs FP32 (pp) | Stored bytes | Latency b1 (ms) | b32 | b256 | Peak b1 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 dense | 88.99% (88.87% - 89.15%) | +0.00 | 1,064,800 | 0.1184 (0.1182 - 0.1186) | 0.1326 (0.1314 - 0.1333) | 0.1326 (0.1318 - 0.1333) | 9.6 MB | 11 MB |
| INT8 weight-only | 88.99% (88.90% - 89.10%) | +0.00 (-0.05 - +0.03) | 267,840 | 0.2682 (0.2670 - 0.2699) | 0.2863 (0.2858 - 0.2871) | 0.2828 (0.2823 - 0.2832) | 10.7 MB | 11.5 MB |
| INT8 W8A8 | 89.00% (88.88% - 89.10%) | +0.00 (-0.05 - +0.05) | 273,312 | 0.9336 (0.9305 - 0.9376) | 0.8913 (0.8893 - 0.8943) | 0.8970 (0.8962 - 0.8975) | 444.9 KB | 2.9 MB |

INT8 matmul support check on `cuda:1`: `torch._int_mm` ran and matched an exact int64 product (smallest batch accepted: 17 rows; smaller batches are zero-padded).

Weight-only: int8 weights with one FP32 scale per output row, dequantized on the device each pass (FP32 compute). W8A8: activations quantized per sample at run time, int8 x int8 -> int32 matmul (torch._int_mm), weights zero-padded to multiples of 8. Stored bytes include the scales and padding.

## GPU memory by batch size

| Model | Format | Resident b1 | Peak b1 | Resident b32 | Peak b32 | Resident b256 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Original, FP32 dense | FP32 dense | 1.1 MB | 9.6 MB | 1.2 MB | 9.8 MB | 1.9 MB | 11 MB |
| Magnitude 80%, pruning only | CSR | 650.9 KB (650.2 KB - 651.3 KB) | 655 KB (654.3 KB - 655.4 KB) | 747.7 KB (747 KB - 748 KB) | 841.4 KB (840.7 KB - 841.7 KB) | 1.5 MB (1.4 MB - 1.5 MB) | 2.1 MB (2.1 MB - 2.1 MB) |
| Magnitude 90%, pruning only | CSR | 331.4 KB (330.8 KB - 331.8 KB) | 335.5 KB (334.8 KB - 335.9 KB) | 428.2 KB (427.5 KB - 428.5 KB) | 514.2 KB (513.5 KB - 514.6 KB) | 1.1 MB (1.1 MB - 1.1 MB) | 1.8 MB (1.8 MB - 1.8 MB) |
| Statistical, k = 0.5 | CSR | 1.8 MB (1.8 MB - 1.8 MB) | 1.8 MB (1.8 MB - 1.8 MB) | 1.9 MB (1.9 MB - 1.9 MB) | 2 MB (2 MB - 2 MB) | 2.6 MB (2.6 MB - 2.6 MB) | 3.4 MB (3.4 MB - 3.4 MB) |
| Magnitude, count of k = 0.5 | CSR | 1.8 MB (1.8 MB - 1.8 MB) | 1.8 MB (1.8 MB - 1.8 MB) | 1.9 MB (1.9 MB - 1.9 MB) | 2 MB (2 MB - 2 MB) | 2.6 MB (2.6 MB - 2.6 MB) | 3.4 MB (3.4 MB - 3.4 MB) |
| Statistical, k = 1 | CSR | 867.7 KB (860.2 KB - 872.4 KB) | 872.8 KB (865.3 KB - 877.6 KB) | 964.4 KB (956.9 KB - 969.2 KB) | 1.1 MB (1.1 MB - 1.1 MB) | 1.7 MB (1.7 MB - 1.7 MB) | 2.5 MB (2.5 MB - 2.5 MB) |
| Magnitude, count of k = 1 | CSR | 867.7 KB (860.2 KB - 871.9 KB) | 872.8 KB (865.3 KB - 877.1 KB) | 964.4 KB (956.9 KB - 968.7 KB) | 1.1 MB (1.1 MB - 1.1 MB) | 1.7 MB (1.7 MB - 1.7 MB) | 2.5 MB (2.5 MB - 2.5 MB) |
| Statistical, k = 1.5 | CSR | 401.7 KB (395.3 KB - 406 KB) | 406.9 KB (400.4 KB - 411.1 KB) | 498.5 KB (492 KB - 502.8 KB) | 604 KB (597.5 KB - 608.3 KB) | 1.2 MB (1.2 MB - 1.2 MB) | 2 MB (2 MB - 2 MB) |
| Magnitude, count of k = 1.5 | CSR | 401.9 KB (395.3 KB - 406.5 KB) | 407 KB (400.4 KB - 411.6 KB) | 498.7 KB (492 KB - 503.3 KB) | 604.7 KB (598 KB - 609.3 KB) | 1.2 MB (1.2 MB - 1.2 MB) | 2 MB (2 MB - 2 MB) |
| Statistical, k = 2 | CSR | 182.6 KB (180.7 KB - 183.8 KB) | 187.7 KB (185.9 KB - 188.9 KB) | 279.4 KB (277.5 KB - 280.6 KB) | 384.3 KB (382.5 KB - 385.5 KB) | 981.8 KB (980 KB - 983 KB) | 1.8 MB (1.8 MB - 1.8 MB) |
| Magnitude, count of k = 2 | CSR | 183 KB (180.2 KB - 184.3 KB) | 188.1 KB (185.3 KB - 189.4 KB) | 279.7 KB (277 KB - 281.1 KB) | 384.7 KB (382 KB - 386 KB) | 982.2 KB (979.5 KB - 983.6 KB) | 1.8 MB (1.8 MB - 1.8 MB) |
| Magnitude 80% + fine-tune | CSR | 650.9 KB (650.2 KB - 651.3 KB) | 656 KB (655.4 KB - 656.4 KB) | 747.7 KB (747 KB - 748 KB) | 854.2 KB (853.5 KB - 854.5 KB) | 1.5 MB (1.4 MB - 1.5 MB) | 2.3 MB (2.3 MB - 2.3 MB) |
| Magnitude 90% + fine-tune | CSR | 331.4 KB (330.8 KB - 331.8 KB) | 336.6 KB (335.9 KB - 336.9 KB) | 428.2 KB (427.5 KB - 428.5 KB) | 533.7 KB (533 KB - 534 KB) | 1.1 MB (1.1 MB - 1.1 MB) | 2 MB (2 MB - 2 MB) |
| fc3 dense, 80% bytes, pruning only | CSR + dense fc3 | 650.1 KB (649.7 KB - 650.2 KB) | 9.2 MB (9.2 MB - 9.2 MB) | 746.8 KB (746.5 KB - 747 KB) | 9.4 MB (9.4 MB - 9.4 MB) | 1.4 MB (1.4 MB - 1.4 MB) | 10.8 MB (10.8 MB - 10.8 MB) |
| fc3 dense, 90% bytes, pruning only | CSR + dense fc3 | 330.4 KB (330.2 KB - 330.8 KB) | 8.9 MB (8.9 MB - 8.9 MB) | 427.2 KB (427 KB - 427.5 KB) | 9.1 MB (9.1 MB - 9.1 MB) | 1.1 MB (1.1 MB - 1.1 MB) | 10.5 MB (10.5 MB - 10.5 MB) |
| fc3 dense, 80% bytes + fine-tune | CSR + dense fc3 | 650.1 KB (649.7 KB - 650.2 KB) | 9.2 MB (9.2 MB - 9.2 MB) | 746.8 KB (746.5 KB - 747 KB) | 9.4 MB (9.4 MB - 9.4 MB) | 1.4 MB (1.4 MB - 1.4 MB) | 10.8 MB (10.8 MB - 10.8 MB) |
| fc3 dense, 90% bytes + fine-tune | CSR + dense fc3 | 330.4 KB (330.2 KB - 330.8 KB) | 8.9 MB (8.9 MB - 8.9 MB) | 427.2 KB (427 KB - 427.5 KB) | 9.1 MB (9.1 MB - 9.1 MB) | 1.1 MB (1.1 MB - 1.1 MB) | 10.5 MB (10.5 MB - 10.5 MB) |
| Magnitude 80% + LoRA | CSR + adapters | 678.6 KB (677.9 KB - 678.9 KB) | 9.2 MB (9.2 MB - 9.2 MB) | 775.3 KB (774.7 KB - 775.7 KB) | 9.4 MB (9.4 MB - 9.4 MB) | 1.5 MB (1.5 MB - 1.5 MB) | 10.9 MB (10.9 MB - 10.9 MB) |
| Magnitude 90% + LoRA | CSR + adapters | 359.1 KB (358.4 KB - 359.4 KB) | 8.9 MB (8.9 MB - 8.9 MB) | 455.9 KB (455.2 KB - 456.2 KB) | 9.1 MB (9.1 MB - 9.1 MB) | 1.2 MB (1.2 MB - 1.2 MB) | 10.6 MB (10.6 MB - 10.6 MB) |
| Original, INT8 weight-only | INT8 weight-only | 275.5 KB | 10.7 MB | 372.2 KB | 10.8 MB | 1.1 MB | 11.5 MB |
| Original, INT8 W8A8 | INT8 W8A8 | 281.1 KB | 444.9 KB | 377.9 KB | 601.1 KB | 1.1 MB | 2.9 MB |

## Equivalence with a dense implementation of the same modified model

| Model | Format | Max epsilon (eval) | Equivalent | Bitwise | Min agreement | Benchmark batches equivalent | Max epsilon (benchmark) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Magnitude 80%, pruning only | CSR | 1.1e-05 | yes | no | 100.00% | yes | 7.6e-06 |
| Magnitude 90%, pruning only | CSR | 7.6e-06 | yes | no | 100.00% | yes | 3.8e-06 |
| Statistical, k = 0.5 | CSR | 1.5e-05 | yes | no | 100.00% | yes | 1.1e-05 |
| Magnitude, count of k = 0.5 | CSR | 2.3e-05 | yes | no | 100.00% | yes | 1.5e-05 |
| Statistical, k = 1 | CSR | 1.1e-05 | yes | no | 100.00% | yes | 7.6e-06 |
| Magnitude, count of k = 1 | CSR | 1.5e-05 | yes | no | 100.00% | yes | 7.6e-06 |
| Statistical, k = 1.5 | CSR | 5.7e-06 | yes | no | 100.00% | yes | 5.7e-06 |
| Magnitude, count of k = 1.5 | CSR | 7.6e-06 | yes | no | 100.00% | yes | 3.8e-06 |
| Statistical, k = 2 | CSR | 2.4e-06 | yes | no | 100.00% | yes | 2.9e-06 |
| Magnitude, count of k = 2 | CSR | 3.8e-06 | yes | no | 100.00% | yes | 2.4e-06 |
| Magnitude 80% + fine-tune | CSR | 1.5e-05 | yes | no | 100.00% | yes | 1.1e-05 |
| Magnitude 90% + fine-tune | CSR | 1.5e-05 | yes | no | 100.00% | yes | 7.6e-06 |
| fc3 dense, 80% bytes, pruning only | CSR + dense fc3 | 9.5e-06 | yes | no | 100.00% | yes | 7.6e-06 |
| fc3 dense, 90% bytes, pruning only | CSR + dense fc3 | 5.7e-06 | yes | no | 100.00% | yes | 3.8e-06 |
| fc3 dense, 80% bytes + fine-tune | CSR + dense fc3 | 1.5e-05 | yes | no | 100.00% | yes | 1.5e-05 |
| fc3 dense, 90% bytes + fine-tune | CSR + dense fc3 | 1.1e-05 | yes | no | 100.00% | yes | 1.1e-05 |
| Magnitude 80% + LoRA | CSR + adapters | 1.9e-05 | yes | no | 100.00% | yes | 1.1e-05 |
| Magnitude 90% + LoRA | CSR + adapters | 1.1e-05 | yes | no | 100.00% | yes | 9.5e-06 |
| Original, INT8 weight-only | INT8 weight-only | 0.0e+00 | yes | yes | 100.00% | yes | 0.0e+00 |
| Original, INT8 W8A8 | INT8 W8A8 | 0.0e+00 | yes | yes | 100.00% | yes | 0.0e+00 |

Reference: pruned dense with adapters kept separate (CSR), FP32 dense with the dequantized int8 weights (INT8 weight-only), the same activation quantization with an exact integer matmul (INT8 W8A8). Evaluation over 5,000 validation + 10,000 test images; tolerance allclose(atol=1e-5, rtol=1e-4).

## Energy

Not measured: no reliable energy method has been established for the harness yet.


## F. GPU format, low-rank, and energy summary

Source: `origin/mlp-gpu-comparison:results/mlp_gpu/summary_cuda1/summary.md`

# MLP GPU format comparison: dense, dense+mask, COO, CSR, adjacency list, low-rank factors

![latency_vs_sparsity.png](latency_vs_sparsity.png) ![energy_vs_sparsity.png](energy_vs_sparsity.png) ![low_rank_accuracy_vs_storage.png](low_rank_accuracy_vs_storage.png)

Results from `results/mlp_gpu/cuda1`. Devices: cuda:1 (NVIDIA GeForce RTX 3090). Model seeds: 42, 43, 44. 123 evaluations, 2862 benchmark runs (0 failed). Values are means over model seeds; ranges in parentheses are min - max. Per seed, repetitions are reduced by their median.

## Energy measurement

- Measured in 2862 of 2862 runs with NVML (total_energy_counter), device matched by uuid: NVIDIA GeForce RTX 3090.
- Active window: synchronized inference of the benchmark batch for at least 3 s (median 3.00 s); idle window 1.5 s before it, with the model loaded.
- Idle power from the counter: 113.0 (107.9 - 122.3) W; NVML's power reading at the end of the idle window: 114.3 (109.1 - 122.3) W. Active: counter 135.0 (111.5 - 339.9) W, power reading at the end of the window 135.5 (112.3 - 331.9) W.
- Runs with another process on the GPU: 2862 (PIDs 3700). NVML measures the whole card, so work by another process would raise the idle power measured in every run (range above). GPU utilization above 0 right before the measurement: 471 runs (this sample also covers our own latency timing, which ends just before).
- Gross = what the card drew during the window; net = gross minus idle power x window length.

## Pruned weights: all five formats (global magnitude)

| Model | Format | Test acc | Stored bytes | Latency b1 (ms) | Latency b32 (ms) | Latency b256 (ms) | Energy/example b1 (uJ) | Energy/example b32 (uJ) | Energy/example b256 (uJ) | Avg power b256 (W) | Resident b1 | Peak b1 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original model | FP32 dense | 88.99% (88.87% - 89.15%) | 1,064,800 | 0.1179 (0.1174 - 0.1182) | 0.1326 (0.1324 - 0.1330) | 0.1342 (0.1331 - 0.1360) | 13711.52 (13437.17 - 14000.65) | 498.33 (494.89 - 504.31) | 78.64 (78.05 - 79.35) | 150.3 (149.5 - 150.8) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 50% | pruned dense | 88.25% (87.86% - 88.83%) | 1,064,800 | 0.1192 (0.1182 - 0.1198) | 0.1326 (0.1322 - 0.1329) | 0.1341 (0.1338 - 0.1343) | 13773.32 (13542.15 - 14108.17) | 494.52 (492.01 - 499.37) | 78.32 (78.01 - 78.73) | 149.6 (149.4 - 149.8) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 50% | dense+mask | 88.25% (87.86% - 88.83%) | 1,331,000 | 0.1612 (0.1609 - 0.1617) | 0.1745 (0.1742 - 0.1751) | 0.1750 (0.1746 - 0.1756) | 18807.23 (18696.48 - 18903.05) | 660.30 (660.07 - 660.41) | 99.42 (98.22 - 101.23) | 145.2 (145.0 - 145.4) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 50% | COO | 88.25% (87.86% - 88.83%) | 2,662,000 | 0.5184 (0.5183 - 0.5186) | 0.5155 (0.5126 - 0.5193) | 0.5227 (0.5183 - 0.5253) | 60373.65 (60233.32 - 60546.07) | 1997.52 (1991.14 - 2003.80) | 491.22 (486.38 - 496.62) | 242.1 (241.7 - 242.3) | 2.7 MB (2.7 MB - 2.7 MB) | 3.1 MB (3.1 MB - 3.1 MB) | 4.9 MB (4.9 MB - 4.9 MB) |
| Global magnitude 50% | CSR | 88.25% (87.86% - 88.83%) | 1,600,504 | 0.2659 (0.2628 - 0.2678) | 0.2744 (0.2713 - 0.2770) | 0.4552 (0.4503 - 0.4578) | 30919.15 (30757.86 - 31062.72) | 1139.23 (1122.84 - 1163.93) | 530.81 (525.45 - 534.38) | 327.2 (326.4 - 328.1) | 1.6 MB | 1.6 MB | 3.2 MB (3.2 MB - 3.2 MB) |
| Global magnitude 50% | adjacency list | 88.25% (87.86% - 88.83%) | 1,600,504 | 0.3698 (0.3691 - 0.3710) | 0.4023 (0.3985 - 0.4050) | 0.7569 (0.7553 - 0.7586) | 43643.24 (43421.69 - 43918.40) | 2643.04 (2607.65 - 2676.95) | 966.36 (964.83 - 968.01) | 328.8 (328.4 - 329.6) | 1.6 MB | 2.5 MB (2.5 MB - 2.5 MB) | 240.5 MB (239 MB - 242.3 MB) |
| Global magnitude 80% | pruned dense | 75.95% (69.79% - 79.54%) | 1,064,800 | 0.1198 (0.1197 - 0.1200) | 0.1326 (0.1321 - 0.1330) | 0.1335 (0.1331 - 0.1339) | 14008.15 (13925.67 - 14116.66) | 507.08 (497.90 - 525.21) | 78.89 (77.73 - 79.84) | 148.9 (148.0 - 149.4) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 80% | dense+mask | 75.95% (69.79% - 79.54%) | 1,331,000 | 0.1618 (0.1615 - 0.1624) | 0.1753 (0.1743 - 0.1759) | 0.1764 (0.1760 - 0.1766) | 19047.02 (18946.78 - 19174.31) | 662.45 (660.11 - 664.53) | 99.96 (98.70 - 102.38) | 144.2 (143.8 - 144.4) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 80% | COO | 75.95% (69.79% - 79.54%) | 1,064,800 | 0.5183 (0.5167 - 0.5201) | 0.5149 (0.5120 - 0.5174) | 0.5166 (0.5115 - 0.5207) | 59818.80 (59551.55 - 60310.82) | 1918.57 (1913.92 - 1926.35) | 294.80 (293.14 - 295.77) | 146.4 (146.2 - 146.5) | 1.1 MB (1.1 MB - 1.1 MB) | 1.3 MB (1.3 MB - 1.3 MB) | 3 MB (3 MB - 3 MB) |
| Global magnitude 80% | CSR | 75.95% (69.79% - 79.54%) | 642,184 | 0.2626 (0.2610 - 0.2646) | 0.2723 (0.2710 - 0.2736) | 0.2750 (0.2739 - 0.2770) | 30733.57 (30366.49 - 31091.20) | 1043.26 (1036.69 - 1049.59) | 290.95 (289.44 - 292.96) | 268.8 (266.1 - 272.6) | 650.9 KB (650.2 KB - 651.3 KB) | 656 KB (655.4 KB - 656.4 KB) | 2.3 MB (2.3 MB - 2.3 MB) |
| Global magnitude 80% | adjacency list | 75.95% (69.79% - 79.54%) | 642,184 | 0.3662 (0.3655 - 0.3676) | 0.4029 (0.3984 - 0.4071) | 0.4070 (0.4054 - 0.4081) | 42734.94 (42707.32 - 42754.88) | 1688.39 (1683.82 - 1692.07) | 495.46 (491.89 - 497.79) | 312.2 (309.0 - 316.5) | 650.9 KB (650.2 KB - 651.3 KB) | 1 MB (1 MB - 1 MB) | 95.1 MB (94.6 MB - 95.5 MB) |
| Global magnitude 90% | pruned dense | 56.86% (53.55% - 61.92%) | 1,064,800 | 0.1194 (0.1189 - 0.1200) | 0.1322 (0.1316 - 0.1329) | 0.1335 (0.1327 - 0.1342) | 13813.03 (13745.60 - 13939.41) | 500.01 (498.86 - 501.56) | 77.18 (76.74 - 77.87) | 148.9 (148.5 - 149.3) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 90% | dense+mask | 56.86% (53.55% - 61.92%) | 1,331,000 | 0.1618 (0.1612 - 0.1622) | 0.1753 (0.1741 - 0.1762) | 0.1760 (0.1746 - 0.1770) | 18959.84 (18909.36 - 19050.71) | 665.19 (656.67 - 682.20) | 98.17 (97.33 - 98.82) | 143.9 (143.2 - 144.5) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 90% | COO | 56.86% (53.55% - 61.92%) | 532,400 | 0.5182 (0.5174 - 0.5188) | 0.5150 (0.5123 - 0.5181) | 0.5238 (0.5196 - 0.5277) | 59735.30 (59651.04 - 59853.70) | 1892.56 (1884.84 - 1901.50) | 272.59 (270.50 - 273.66) | 134.1 (133.9 - 134.4) | 540 KB (539.1 KB - 540.7 KB) | 636.9 KB (635.9 KB - 637.4 KB) | 2.4 MB (2.4 MB - 2.4 MB) |
| Global magnitude 90% | CSR | 56.86% (53.55% - 61.92%) | 322,744 | 0.2642 (0.2610 - 0.2659) | 0.2708 (0.2693 - 0.2730) | 0.2750 (0.2733 - 0.2763) | 30619.15 (30386.67 - 30972.94) | 1013.57 (1010.78 - 1018.72) | 225.22 (224.04 - 227.28) | 209.8 (209.3 - 210.4) | 331.4 KB (330.8 KB - 331.8 KB) | 336.6 KB (335.9 KB - 336.9 KB) | 2 MB (2 MB - 2 MB) |
| Global magnitude 90% | adjacency list | 56.86% (53.55% - 61.92%) | 322,744 | 0.3667 (0.3654 - 0.3679) | 0.3994 (0.3976 - 0.4008) | 0.4030 (0.4001 - 0.4070) | 42732.01 (42521.41 - 42989.43) | 1597.80 (1538.00 - 1629.44) | 359.62 (359.32 - 359.88) | 227.2 (225.3 - 229.7) | 331.4 KB (330.8 KB - 331.8 KB) | 511.5 KB (510.5 KB - 512.5 KB) | 48.1 MB (48.1 MB - 48.1 MB) |
| Global magnitude 95% | pruned dense | 40.64% (37.18% - 44.45%) | 1,064,800 | 0.1184 (0.1180 - 0.1190) | 0.1330 (0.1322 - 0.1336) | 0.1333 (0.1327 - 0.1338) | 13746.06 (13659.69 - 13812.35) | 511.30 (498.88 - 523.15) | 78.78 (76.89 - 81.84) | 147.0 (145.9 - 148.0) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 95% | dense+mask | 40.64% (37.18% - 44.45%) | 1,331,000 | 0.1615 (0.1603 - 0.1629) | 0.1760 (0.1742 - 0.1774) | 0.1757 (0.1751 - 0.1760) | 19426.69 (18807.89 - 20102.50) | 665.12 (657.52 - 671.81) | 97.69 (97.23 - 98.57) | 143.6 (143.3 - 143.9) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 95% | COO | 40.64% (37.18% - 44.45%) | 266,200 | 0.5145 (0.5115 - 0.5195) | 0.5166 (0.5145 - 0.5200) | 0.5211 (0.5205 - 0.5220) | 59312.66 (58859.73 - 59757.00) | 1871.66 (1862.58 - 1881.14) | 256.69 (252.55 - 262.88) | 125.9 (125.6 - 126.3) | 273.7 KB (273.4 KB - 274.4 KB) | 325.3 KB (324.6 KB - 326.1 KB) | 2.1 MB (2.1 MB - 2.1 MB) |
| Global magnitude 95% | CSR | 40.64% (37.18% - 44.45%) | 163,024 | 0.2648 (0.2636 - 0.2662) | 0.2718 (0.2710 - 0.2730) | 0.2736 (0.2707 - 0.2758) | 30654.31 (30475.53 - 30819.15) | 1021.90 (998.86 - 1066.27) | 150.37 (148.89 - 153.31) | 138.4 (138.0 - 139.0) | 171.3 KB (171 KB - 172 KB) | 176.5 KB (176.1 KB - 177.2 KB) | 1.8 MB (1.8 MB - 1.8 MB) |
| Global magnitude 95% | adjacency list | 40.64% (37.18% - 44.45%) | 163,024 | 0.3677 (0.3651 - 0.3701) | 0.3971 (0.3955 - 0.4000) | 0.4014 (0.4007 - 0.4027) | 42265.84 (42086.10 - 42458.98) | 1514.50 (1473.42 - 1593.73) | 233.74 (230.97 - 236.33) | 146.7 (146.0 - 147.4) | 171.3 KB (171 KB - 172 KB) | 260.6 KB (259.6 KB - 261.6 KB) | 24.4 MB (24.2 MB - 24.5 MB) |
| Global magnitude 99% | pruned dense | 12.51% (11.47% - 13.85%) | 1,064,800 | 0.1180 (0.1165 - 0.1194) | 0.1332 (0.1329 - 0.1334) | 0.1336 (0.1328 - 0.1344) | 13876.93 (13621.88 - 14345.88) | 499.91 (494.65 - 508.95) | 77.18 (76.58 - 78.13) | 145.5 (144.7 - 146.6) | 1.1 MB | 9.6 MB | 11.1 MB |
| Global magnitude 99% | dense+mask | 12.51% (11.47% - 13.85%) | 1,331,000 | 0.1620 (0.1612 - 0.1629) | 0.1751 (0.1748 - 0.1757) | 0.1767 (0.1759 - 0.1779) | 18931.50 (18790.29 - 19084.69) | 665.31 (659.21 - 677.07) | 97.63 (96.76 - 98.42) | 142.7 (142.5 - 143.0) | 1.3 MB | 10.9 MB | 12.3 MB |
| Global magnitude 99% | COO | 12.51% (11.47% - 13.85%) | 53,240 | 0.5181 (0.5174 - 0.5188) | 0.5161 (0.5141 - 0.5196) | 0.5173 (0.5128 - 0.5200) | 59778.60 (59493.71 - 60284.93) | 1867.57 (1851.87 - 1875.57) | 238.59 (238.43 - 238.79) | 119.5 (118.8 - 120.2) | 60.8 KB (60.4 KB - 60.9 KB) | 76.8 KB | 1.8 MB |
| Global magnitude 99% | CSR | 12.51% (11.47% - 13.85%) | 35,248 | 0.2634 (0.2620 - 0.2659) | 0.2704 (0.2694 - 0.2725) | 0.2725 (0.2707 - 0.2745) | 30850.64 (30496.41 - 31424.47) | 988.46 (980.10 - 996.78) | 128.37 (127.74 - 129.04) | 120.4 (119.4 - 120.9) | 43.5 KB | 48.6 KB | 1.7 MB |
| Global magnitude 99% | adjacency list | 12.51% (11.47% - 13.85%) | 35,248 | 0.3652 (0.3641 - 0.3663) | 0.3994 (0.3978 - 0.4007) | 0.4046 (0.4038 - 0.4051) | 42119.10 (41947.67 - 42364.41) | 1485.01 (1443.88 - 1536.41) | 193.51 (191.81 - 195.83) | 122.5 (122.3 - 122.7) | 43.5 KB | 61.8 KB (61.4 KB - 62.5 KB) | 6.1 MB (6 MB - 6.2 MB) |

Energy per example is gross (whole card during synchronized inference) divided by the batch size; net values (minus idle power) and every method are in `pruned.csv`. Random pruning is timed with pruning seed 101.

## Accuracy and storage, every pruning method

| Method | Sparsity | Test acc | Loss vs original (pp) | Units | Edges | pruned dense bytes | dense+mask bytes | COO bytes | CSR bytes | adjacency list bytes |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global magnitude | 50% | 88.25% (87.86% - 88.83%) | +0.75 (+0.13 - +1.29) | 3 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Global magnitude | 80% | 75.95% (69.79% - 79.54%) | +13.04 (+9.42 - +19.36) | 3 | 53,240 | 1,064,800 | 1,331,000 | 1,064,800 | 642,184 | 642,184 |
| Global magnitude | 90% | 56.86% (53.55% - 61.92%) | +32.14 (+27.04 - +35.60) | 3 | 26,620 | 1,064,800 | 1,331,000 | 532,400 | 322,744 | 322,744 |
| Global magnitude | 95% | 40.64% (37.18% - 44.45%) | +48.35 (+44.51 - +51.69) | 3 | 13,310 | 1,064,800 | 1,331,000 | 266,200 | 163,024 | 163,024 |
| Global magnitude | 99% | 12.51% (11.47% - 13.85%) | +76.49 (+75.11 - +77.68) | 3 | 2,662 | 1,064,800 | 1,331,000 | 53,240 | 35,248 | 35,248 |
| Top-K per neuron | 50% | 86.24% (85.05% - 87.20%) | +2.75 (+1.67 - +4.10) | 3 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Top-K per neuron | 80% | 66.13% (64.50% - 67.74%) | +22.86 (+21.22 - +24.65) | 3 | 53,300 | 1,064,800 | 1,331,000 | 1,066,000 | 642,904 | 642,904 |
| Top-K per neuron | 90% | 35.74% (34.16% - 37.42%) | +53.26 (+51.73 - +54.71) | 3 | 26,800 | 1,064,800 | 1,331,000 | 536,000 | 324,904 | 324,904 |
| Top-K per neuron | 95% | 23.40% (18.77% - 26.77%) | +65.60 (+62.19 - +70.10) | 3 | 13,550 | 1,064,800 | 1,331,000 | 271,000 | 165,904 | 165,904 |
| Top-K per neuron | 99% | 9.10% (8.64% - 10.00%) | +79.90 (+79.15 - +80.32) | 3 | 2,710 | 1,064,800 | 1,331,000 | 54,200 | 35,824 | 35,824 |
| Global random | 50% | 66.32% (42.91% - 80.89%) | +22.67 (+8.07 - +46.24) | 9 | 133,100 | 1,064,800 | 1,331,000 | 2,662,000 | 1,600,504 | 1,600,504 |
| Global random | 80% | 21.94% (12.72% - 36.50%) | +67.05 (+52.46 - +76.43) | 9 | 53,240 | 1,064,800 | 1,331,000 | 1,064,800 | 642,184 | 642,184 |
| Global random | 90% | 12.69% (8.43% - 18.04%) | +76.31 (+70.92 - +80.53) | 9 | 26,620 | 1,064,800 | 1,331,000 | 532,400 | 322,744 | 322,744 |
| Global random | 95% | 10.81% (9.03% - 14.01%) | +78.18 (+74.95 - +79.93) | 9 | 13,310 | 1,064,800 | 1,331,000 | 266,200 | 163,024 | 163,024 |
| Global random | 99% | 10.00% | +78.99 (+78.87 - +79.15) | 9 | 2,662 | 1,064,800 | 1,331,000 | 53,240 | 35,248 | 35,248 |

Every format holds the same retained weights, so they share one accuracy (checked below). Adjacency list bytes: 4 B value + 8 B neighbor index per edge + 8 B per offset, the same as CSR.

## Low-rank factor networks: accuracy and storage

| Model | Test acc | Change vs original (pp) | Agreement with original (test) | Factor edges | Factor sparsity | Factor adjacency bytes | Dense factor bytes |
|:---|---:|---:|---:|---:|---:|---:|---:|
| rank 4, all | 11.28% (10.00% - 13.53%) | -77.71 (-79.15 - -75.43) | 10.86% (9.53% - 12.97%) | 6,376 | 0.0% | 79,936 (7.5%) | 25,504 (2.4%) |
| rank 8, all | 30.98% (26.20% - 33.55%) | -58.02 (-62.67 - -55.60) | 31.90% (27.28% - 34.32%) | 12,752 | 0.0% | 156,544 (14.7%) | 51,008 (4.8%) |
| rank 16, all | 66.66% (63.19% - 68.99%) | -22.33 (-25.68 - -20.16) | 69.03% (65.16% - 71.51%) | 24,844 | 0.0% | 301,792 (28.3%) | 99,376 (9.3%) |
| rank 32, all | 85.89% (85.33% - 86.74%) | -3.10 (-3.82 - -2.22) | 91.12% (89.91% - 93.33%) | 48,588 | 0.0% | 586,976 (55.1%) | 194,352 (18.3%) |
| rank 64, all | 88.30% (88.15% - 88.41%) | -0.70 (-1.00 - -0.54) | 95.81% (95.07% - 96.64%) | 96,076 | 0.0% | 1,157,344 (108.7%) | 384,304 (36.1%) |
| rank 4, abs-std k = 0 | 9.90% (7.12% - 14.86%) | -79.09 (-81.75 - -74.10) | 9.46% (6.54% - 14.17%) | 2,582 (2,513 - 2,630) | 59.5% (58.8% - 60.6%) | 34,984 (3.3%) | 25,504 (2.4%) |
| rank 8, abs-std k = 0 | 33.18% (22.06% - 42.26%) | -55.82 (-66.81 - -46.70) | 33.80% (23.13% - 43.25%) | 5,192 (5,099 - 5,272) | 59.3% (58.7% - 60.0%) | 66,784 (6.3%) | 51,008 (4.8%) |
| rank 16, abs-std k = 0 | 56.54% (52.58% - 64.07%) | -32.46 (-36.29 - -25.08) | 57.61% (53.98% - 64.86%) | 10,047 (9,969 - 10,154) | 59.6% (59.1% - 59.9%) | 125,512 (11.8%) | 99,376 (9.3%) |
| rank 32, abs-std k = 0 | 67.02% (61.56% - 72.79%) | -21.97 (-27.31 - -16.36) | 68.80% (63.48% - 74.53%) | 19,511 (19,356 - 19,649) | 59.8% (59.6% - 60.2%) | 239,708 (22.5%) | 194,352 (18.3%) |
| rank 64, abs-std k = 0 | 69.22% (61.42% - 74.96%) | -19.77 (-27.45 - -14.19) | 71.37% (64.11% - 76.49%) | 38,264 (37,964 - 38,480) | 60.2% (59.9% - 60.5%) | 466,192 (43.8%) | 384,304 (36.1%) |
| rank 4, abs-std k = 1 | 10.86% (9.52% - 13.07%) | -78.13 (-79.35 - -76.08) | 10.80% (9.60% - 12.99%) | 915 (899 - 932) | 85.6% (85.4% - 85.9%) | 14,608 (1.4%) | 25,504 (2.4%) |
| rank 8, abs-std k = 1 | 9.54% (7.99% - 10.43%) | -79.46 (-80.88 - -78.72) | 9.09% (7.83% - 9.97%) | 1,873 (1,854 - 1,887) | 85.3% (85.2% - 85.5%) | 26,164 (2.5%) | 51,008 (4.8%) |
| rank 16, abs-std k = 1 | 25.77% (18.11% - 37.44%) | -63.22 (-71.04 - -51.52) | 25.83% (17.61% - 37.55%) | 3,683 (3,672 - 3,698) | 85.2% (85.1% - 85.2%) | 48,040 (4.5%) | 99,376 (9.3%) |
| rank 32, abs-std k = 1 | 30.75% (26.25% - 39.68%) | -58.24 (-62.90 - -49.28) | 31.06% (25.99% - 40.48%) | 7,179 (7,153 - 7,221) | 85.2% (85.1% - 85.3%) | 90,572 (8.5%) | 194,352 (18.3%) |
| rank 64, abs-std k = 1 | 29.28% (24.39% - 37.35%) | -59.72 (-64.76 - -51.61) | 29.60% (24.04% - 37.69%) | 14,071 (13,944 - 14,176) | 85.4% (85.2% - 85.5%) | 174,544 (16.4%) | 384,304 (36.1%) |

W ~= B A from a truncated SVD of each trained weight matrix (rank capped at 10 for fc3), factor entries kept by the rule, no fine-tuning (Pranavi's definition). Percentages are of the original dense weight bytes. Dense factors store every factor entry (unselected ones as 0).

## Low-rank factor networks: latency, energy, memory

| Model | Format | Latency b1 (ms) | Latency b32 (ms) | Latency b256 (ms) | Energy/example b1 (uJ) | Energy/example b32 (uJ) | Energy/example b256 (uJ) | Peak b1 | Peak b256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 4, all | factor adjacency list | 0.6102 (0.6085 - 0.6115) | 0.6546 (0.6530 - 0.6556) | 0.6559 (0.6537 - 0.6573) | 70654.30 (70221.32 - 71410.20) | 2371.64 (2360.68 - 2393.14) | 314.95 (313.35 - 317.36) | 117.8 KB | 8.1 MB |
| rank 4, all | dense factors | 0.2046 (0.2039 - 0.2059) | 0.2001 (0.1988 - 0.2021) | 0.1936 (0.1924 - 0.1946) | 24041.88 (23543.31 - 24994.06) | 724.81 (723.57 - 725.92) | 90.05 (89.58 - 90.31) | 8.6 MB | 10.1 MB |
| rank 8, all | factor adjacency list | 0.6118 (0.6093 - 0.6135) | 0.6538 (0.6523 - 0.6556) | 0.6546 (0.6536 - 0.6554) | 70124.33 (70085.92 - 70189.54) | 2363.39 (2361.30 - 2366.34) | 343.41 (340.34 - 345.89) | 218.1 KB | 14.6 MB |
| rank 8, all | dense factors | 0.2042 (0.2038 - 0.2048) | 0.1995 (0.1990 - 0.2003) | 0.1948 (0.1946 - 0.1950) | 23508.79 (23426.51 - 23553.26) | 729.04 (724.36 - 731.69) | 90.31 (89.96 - 90.65) | 8.6 MB | 10.1 MB |
| rank 16, all | factor adjacency list | 0.6134 (0.6112 - 0.6149) | 0.6581 (0.6571 - 0.6600) | 0.6594 (0.6552 - 0.6626) | 71210.91 (71039.35 - 71419.03) | 2448.65 (2436.16 - 2456.55) | 402.74 (400.20 - 407.42) | 412.2 KB | 27.6 MB |
| rank 16, all | dense factors | 0.2038 (0.2031 - 0.2043) | 0.2043 (0.2035 - 0.2057) | 0.2045 (0.2039 - 0.2052) | 23447.10 (23377.90 - 23535.47) | 751.33 (740.78 - 765.14) | 95.07 (94.75 - 95.59) | 8.6 MB | 10.2 MB |
| rank 32, all | factor adjacency list | 0.6093 (0.6085 - 0.6099) | 0.6517 (0.6502 - 0.6532) | 0.6597 (0.6570 - 0.6610) | 70718.96 (70495.38 - 71154.24) | 2528.94 (2500.51 - 2551.48) | 611.20 (607.38 - 616.12) | 796.7 KB | 53.6 MB |
| rank 32, all | dense factors | 0.2055 (0.2038 - 0.2071) | 0.2018 (0.2012 - 0.2029) | 0.2090 (0.2086 - 0.2097) | 24172.45 (23761.51 - 24874.96) | 738.47 (736.19 - 742.57) | 97.79 (97.39 - 98.25) | 8.7 MB | 10.3 MB |
| rank 64, all | factor adjacency list | 0.6112 (0.6085 - 0.6150) | 0.6561 (0.6557 - 0.6565) | 0.6627 (0.6610 - 0.6650) | 70432.20 (70028.63 - 70812.25) | 2767.97 (2749.20 - 2793.07) | 839.15 (835.69 - 843.70) | 1.6 MB | 107.6 MB |
| rank 64, all | dense factors | 0.2053 (0.2049 - 0.2061) | 0.2005 (0.1996 - 0.2015) | 0.2074 (0.2050 - 0.2096) | 23827.85 (23660.64 - 24051.81) | 728.76 (721.26 - 733.83) | 100.51 (99.92 - 101.03) | 8.9 MB | 10.5 MB |
| rank 4, abs-std k = 0 | factor adjacency list | 0.5999 (0.5986 - 0.6025) | 0.6457 (0.6406 - 0.6488) | 0.6482 (0.6470 - 0.6491) | 69327.82 (69309.41 - 69354.70) | 2348.09 (2301.14 - 2411.47) | 301.01 (298.51 - 303.49) | 57.2 KB (55.8 KB - 58.4 KB) | 4.2 MB (4.1 MB - 4.3 MB) |
| rank 4, abs-std k = 0 | dense factors | 0.2034 (0.2026 - 0.2047) | 0.1994 (0.1983 - 0.2013) | 0.1953 (0.1952 - 0.1955) | 23618.30 (23555.38 - 23682.54) | 730.29 (714.75 - 754.54) | 90.40 (90.28 - 90.56) | 8.6 MB | 10.1 MB |
| rank 8, abs-std k = 0 | factor adjacency list | 0.6092 (0.6080 - 0.6116) | 0.6517 (0.6476 - 0.6547) | 0.6559 (0.6543 - 0.6586) | 69851.38 (69571.43 - 70153.31) | 2345.52 (2338.07 - 2354.43) | 314.00 (313.43 - 314.95) | 98 KB (96.8 KB - 98.8 KB) | 6.8 MB (6.8 MB - 6.9 MB) |
| rank 8, abs-std k = 0 | dense factors | 0.2047 (0.2045 - 0.2049) | 0.1991 (0.1968 - 0.2010) | 0.1951 (0.1943 - 0.1964) | 23703.99 (23452.43 - 23954.42) | 732.52 (724.70 - 744.70) | 90.38 (90.28 - 90.45) | 8.6 MB | 10.1 MB |
| rank 16, abs-std k = 0 | factor adjacency list | 0.6107 (0.6106 - 0.6108) | 0.6554 (0.6533 - 0.6590) | 0.6562 (0.6541 - 0.6596) | 70604.41 (70183.88 - 70959.32) | 2405.02 (2364.63 - 2484.11) | 331.21 (328.94 - 334.40) | 176.6 KB (175.6 KB - 178.7 KB) | 12 MB (12 MB - 12 MB) |
| rank 16, abs-std k = 0 | dense factors | 0.2053 (0.2043 - 0.2060) | 0.2034 (0.2014 - 0.2049) | 0.2035 (0.2027 - 0.2050) | 24107.73 (23511.69 - 24867.86) | 743.47 (742.94 - 743.86) | 94.59 (94.28 - 94.76) | 8.6 MB | 10.2 MB |
| rank 32, abs-std k = 0 | factor adjacency list | 0.6123 (0.6094 - 0.6145) | 0.6522 (0.6467 - 0.6614) | 0.6525 (0.6500 - 0.6549) | 70442.46 (70246.15 - 70637.97) | 2397.01 (2375.64 - 2431.12) | 361.76 (360.33 - 363.12) | 330.4 KB (328.2 KB - 332.3 KB) | 22.8 MB (22.8 MB - 22.8 MB) |
| rank 32, abs-std k = 0 | dense factors | 0.2046 (0.2030 - 0.2055) | 0.2018 (0.2003 - 0.2037) | 0.2085 (0.2079 - 0.2092) | 23620.08 (23375.95 - 23824.28) | 737.58 (730.95 - 742.60) | 98.19 (95.62 - 101.78) | 8.7 MB | 10.3 MB |
| rank 64, abs-std k = 0 | factor adjacency list | 0.6101 (0.6082 - 0.6122) | 0.6565 (0.6550 - 0.6592) | 0.6616 (0.6592 - 0.6662) | 70450.35 (69848.74 - 71215.34) | 2530.97 (2488.00 - 2589.46) | 548.14 (545.51 - 550.74) | 638 KB (634.9 KB - 640.5 KB) | 44 MB (44 MB - 44 MB) |
| rank 64, abs-std k = 0 | dense factors | 0.2044 (0.2027 - 0.2055) | 0.2005 (0.1998 - 0.2010) | 0.2077 (0.2069 - 0.2086) | 24383.88 (23600.57 - 24964.01) | 757.69 (732.28 - 803.86) | 100.31 (99.78 - 100.59) | 8.9 MB | 10.5 MB |
| rank 4, abs-std k = 1 | factor adjacency list | 0.6000 (0.5957 - 0.6025) | 0.6422 (0.6399 - 0.6442) | 0.6492 (0.6468 - 0.6514) | 70172.28 (68544.40 - 72836.22) | 2286.39 (2275.26 - 2298.33) | 297.19 (293.86 - 301.62) | 32.4 KB (32.3 KB - 32.8 KB) | 2.5 MB (2.5 MB - 2.5 MB) |
| rank 4, abs-std k = 1 | dense factors | 0.2034 (0.2027 - 0.2039) | 0.1982 (0.1976 - 0.1987) | 0.1933 (0.1919 - 0.1941) | 23533.79 (23439.21 - 23602.97) | 718.42 (716.46 - 719.45) | 91.80 (89.31 - 96.24) | 8.6 MB | 10.1 MB |
| rank 8, abs-std k = 1 | factor adjacency list | 0.5981 (0.5962 - 0.5993) | 0.6476 (0.6451 - 0.6497) | 0.6466 (0.6447 - 0.6488) | 69206.94 (68962.86 - 69509.65) | 2324.45 (2313.09 - 2335.26) | 305.10 (297.60 - 316.38) | 45.2 KB (44.5 KB - 45.6 KB) | 3.4 MB (3.4 MB - 3.4 MB) |
| rank 8, abs-std k = 1 | dense factors | 0.2050 (0.2046 - 0.2055) | 0.1994 (0.1990 - 0.2001) | 0.1956 (0.1942 - 0.1963) | 23844.45 (23807.00 - 23886.92) | 754.35 (726.16 - 806.38) | 92.60 (90.17 - 95.74) | 8.6 MB | 10.1 MB |
| rank 16, abs-std k = 1 | factor adjacency list | 0.6064 (0.6021 - 0.6140) | 0.6433 (0.6387 - 0.6526) | 0.6522 (0.6470 - 0.6617) | 70123.62 (69535.71 - 70432.16) | 2312.13 (2277.29 - 2352.05) | 306.48 (303.34 - 311.01) | 74.1 KB (73.2 KB - 74.8 KB) | 5.3 MB (5.3 MB - 5.3 MB) |
| rank 16, abs-std k = 1 | dense factors | 0.2043 (0.2031 - 0.2053) | 0.2029 (0.2026 - 0.2034) | 0.2048 (0.2032 - 0.2060) | 23693.54 (23557.61 - 23822.56) | 734.33 (732.51 - 737.60) | 96.02 (94.14 - 99.55) | 8.6 MB | 10.2 MB |
| rank 32, abs-std k = 1 | factor adjacency list | 0.6077 (0.6036 - 0.6144) | 0.6420 (0.6407 - 0.6429) | 0.6479 (0.6460 - 0.6511) | 69598.55 (69169.63 - 70315.27) | 2308.44 (2273.77 - 2337.87) | 314.34 (312.04 - 315.77) | 131.8 KB (131.1 KB - 132.1 KB) | 9.3 MB (9.2 MB - 9.3 MB) |
| rank 32, abs-std k = 1 | dense factors | 0.2055 (0.2040 - 0.2070) | 0.2016 (0.2004 - 0.2023) | 0.2088 (0.2076 - 0.2102) | 23798.85 (23679.25 - 23999.65) | 734.68 (732.22 - 737.65) | 96.59 (96.18 - 96.94) | 8.7 MB | 10.3 MB |
| rank 64, abs-std k = 1 | factor adjacency list | 0.6033 (0.5999 - 0.6096) | 0.6542 (0.6463 - 0.6588) | 0.6498 (0.6456 - 0.6535) | 71563.61 (69655.26 - 75050.97) | 2372.51 (2345.69 - 2395.28) | 342.93 (338.18 - 346.56) | 247.3 KB (245.8 KB - 248.3 KB) | 17.4 MB (17.3 MB - 17.4 MB) |
| rank 64, abs-std k = 1 | dense factors | 0.2046 (0.2035 - 0.2064) | 0.2008 (0.1996 - 0.2016) | 0.2076 (0.2071 - 0.2083) | 23481.71 (23397.75 - 23533.00) | 744.27 (735.06 - 753.91) | 100.51 (99.25 - 102.91) | 8.9 MB | 10.5 MB |

## Equivalence with the reference implementation

| Format | Reference | Evaluations | Same predictions | Within tolerance | Max epsilon | Max error vs float64 | Reference's error vs float64 | Max \|logit\| | Benchmark batches | Batches: same predictions | Batches within tolerance |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense+mask | pruned dense | 75 | yes | 75 / 75 | 0.0e+00 | 1.4e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| COO | pruned dense | 75 | yes | 75 / 75 | 1.5e-05 | 1.7e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| CSR | pruned dense | 75 | yes | 75 / 75 | 1.5e-05 | 1.4e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| adjacency list | pruned dense | 75 | yes | 75 / 75 | 3.4e-05 | 3.2e-05 | 1.4e-05 | 113 | 405 | yes | 405 / 405 |
| factor adjacency list | dense factors | 45 | yes | 23 / 45 | 1.6e-04 | 1.5e-04 | 3.1e-05 | 127 | 405 | yes | 390 / 405 |

Evaluations cover 5,000 validation + 10,000 test images per model. Same predictions: identical predicted class for every image and identical accuracy. Within tolerance: the project's criterion, allclose(atol=1e-5, rtol=1e-4) against the FP32 reference as well. Float64 columns: largest distance of the format and of the FP32 reference from an exact float64 computation of the same model, which separates rounding (different summation order, large logits) from errors.

## Agreement with Pranavi's CPU results

| Model | Format | Her CPU test acc | GPU test acc | Difference (images) | Same edges | Same bytes | Source |
|:---|---:|---:|---:|---:|---:|---:|---:|
| m42_lowrank_r16_abs_std_k0 | factor adjacency list | 52.58% | 52.58% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r16_abs_std_k1 | factor adjacency list | 21.76% | 21.76% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r16_all | factor adjacency list | 63.19% | 63.19% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r32_abs_std_k0 | factor adjacency list | 61.56% | 61.56% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r32_abs_std_k1 | factor adjacency list | 26.33% | 26.33% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r32_all | factor adjacency list | 85.60% | 85.60% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r4_abs_std_k0 | factor adjacency list | 7.12% | 7.12% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r4_abs_std_k1 | factor adjacency list | 9.52% | 9.52% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r4_all | factor adjacency list | 10.31% | 10.31% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r64_abs_std_k0 | factor adjacency list | 61.42% | 61.42% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r64_abs_std_k1 | factor adjacency list | 26.09% | 26.09% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r64_all | factor adjacency list | 88.33% | 88.33% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r8_abs_std_k0 | factor adjacency list | 22.06% | 22.06% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_lowrank_r8_abs_std_k1 | factor adjacency list | 7.99% | 7.99% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m42_lowrank_r8_all | factor adjacency list | 26.20% | 26.20% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m42_magnitude_s50 | adjacency list | 88.05% | 88.05% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s80 | adjacency list | 78.52% | 78.52% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s90 | adjacency list | 55.10% | 55.10% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s95 | adjacency list | 37.18% | 37.18% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_magnitude_s99 | adjacency list | 12.20% | 12.20% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s50 | adjacency list | 65.43% | 65.43% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s80 | adjacency list | 15.93% | 15.93% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s90 | adjacency list | 10.52% | 10.52% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s95 | adjacency list | 9.38% | 9.38% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_random_p101_s99 | adjacency list | 10.00% | 10.00% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s50 | adjacency list | 87.20% | 87.20% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s80 | adjacency list | 66.16% | 66.16% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s90 | adjacency list | 34.16% | 34.16% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s95 | adjacency list | 18.77% | 18.77% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m42_topk_per_neuron_s99 | adjacency list | 8.65% | 8.65% | +0 | yes | - | reports/adjacency_list_mlp_benchmark.csv |
| m43_lowrank_r16_abs_std_k0 | factor adjacency list | 64.07% | 64.07% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r16_abs_std_k1 | factor adjacency list | 18.11% | 18.11% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r16_all | factor adjacency list | 68.99% | 68.99% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r32_abs_std_k0 | factor adjacency list | 72.79% | 72.79% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r32_abs_std_k1 | factor adjacency list | 26.25% | 26.25% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r32_all | factor adjacency list | 85.33% | 85.33% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r4_abs_std_k0 | factor adjacency list | 7.73% | 7.73% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r4_abs_std_k1 | factor adjacency list | 13.07% | 13.07% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r4_all | factor adjacency list | 10.00% | 10.00% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r64_abs_std_k0 | factor adjacency list | 74.96% | 74.96% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r64_abs_std_k1 | factor adjacency list | 24.39% | 24.39% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r64_all | factor adjacency list | 88.15% | 88.15% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r8_abs_std_k0 | factor adjacency list | 35.21% | 35.21% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m43_lowrank_r8_abs_std_k1 | factor adjacency list | 10.43% | 10.43% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m43_lowrank_r8_all | factor adjacency list | 33.55% | 33.55% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r16_abs_std_k0 | factor adjacency list | 52.96% | 52.96% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r16_abs_std_k1 | factor adjacency list | 37.44% | 37.44% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r16_all | factor adjacency list | 67.80% | 67.80% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r32_abs_std_k0 | factor adjacency list | 66.72% | 66.72% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r32_abs_std_k1 | factor adjacency list | 39.68% | 39.68% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r32_all | factor adjacency list | 86.74% | 86.74% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r4_abs_std_k0 | factor adjacency list | 14.86% | 14.86% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r4_abs_std_k1 | factor adjacency list | 9.99% | 9.99% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r4_all | factor adjacency list | 13.53% | 13.53% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r64_abs_std_k0 | factor adjacency list | 71.28% | 71.28% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r64_abs_std_k1 | factor adjacency list | 37.35% | 37.35% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r64_all | factor adjacency list | 88.41% | 88.41% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r8_abs_std_k0 | factor adjacency list | 42.26% | 42.26% | +0 | yes | yes | reports/low_rank_adjacency.csv |
| m44_lowrank_r8_abs_std_k1 | factor adjacency list | 10.19% | 10.19% | +0 | yes | yes | reports/low_rank_adjacency_k1.csv |
| m44_lowrank_r8_all | factor adjacency list | 33.18% | 33.18% | +0 | yes | yes | reports/low_rank_adjacency.csv |

60 of 60 models give exactly the same test accuracy. Her runs compute in float64 on the FP32 values in NumPy; these run in FP32 on the device, so a few borderline images can flip.

## Consistency with the original sweep

- Accuracy: 78 of 78 models give the same test accuracy as the original sweep (`results/mlp/cuda1/evaluate`, same checkpoints); 78 give bit-identical logits.

| Format | Batch | Models | Latency now / before (median) | Range | Within 5% |
|:---|---:|---:|---:|---:|---:|
| pruned dense | 1 | 48 | 1.008 | 0.990 - 1.033 | 100% |
| pruned dense | 32 | 48 | 1.001 | 0.984 - 1.014 | 100% |
| pruned dense | 256 | 48 | 1.005 | 0.986 - 1.026 | 100% |
| dense+mask | 1 | 45 | 1.004 | 0.990 - 1.021 | 100% |
| dense+mask | 32 | 45 | 0.998 | 0.977 - 1.013 | 100% |
| dense+mask | 256 | 45 | 1.008 | 0.997 - 1.023 | 100% |
| COO | 1 | 45 | 1.007 | 0.986 - 1.021 | 100% |
| COO | 32 | 45 | 1.000 | 0.983 - 1.012 | 100% |
| COO | 256 | 45 | 1.003 | 0.982 - 1.018 | 100% |
| CSR | 1 | 45 | 1.004 | 0.987 - 1.024 | 100% |
| CSR | 32 | 45 | 1.002 | 0.984 - 1.029 | 100% |
| CSR | 256 | 45 | 1.003 | 0.985 - 1.023 | 100% |

`runs.csv` has one row per benchmark run (latency, memory and every energy field).


## G. Hypergraph raw result tables

### results/gpu_initial/*.csv

```csv
```

### results/gpu_full/*.csv

```csv
```

## H. Run-level artifact index

The summary tables above aggregate the run-level files. The complete individual JSON records are retained in the repository under these directories:

- `results/gpu/` — Cora and PubMed format benchmarks.
- `results/synthetic/` — synthetic size and density sweep runs.
- `results/pruning/` — Cora and PubMed pruning runs.
- `results/mlp/cuda1/` — original MLP evaluation and benchmark runs.
- `results/mlp_followup/cuda1/` — statistical pruning, fine-tuning, protected-layer, LoRA, and INT8 runs.
- `results/mlp_gpu/cuda1/` — GPU format, low-rank, equivalence, stability, and energy runs.
- `results/gpu_initial/` and `results/gpu_full/` — hypergraph experiment outputs.

These JSON records are intentionally indexed rather than pasted individually into the document because they contain repeated per-run metadata; the complete tables and values are included above.
