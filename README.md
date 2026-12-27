# Memory-Efficient Machine Learning Using Adjacency Lists

CS 180 Individual Studies — San Jose State University, Fall 2026
Student: Pranavi Immanni
Professor: William Andreopoulos

## Project overview

This project studies whether adjacency lists can replace adjacency
matrices to reduce memory usage in graph-based machine learning, while
keeping model predictions equivalent. See `docs/` for the formal
specification of how memory is measured and how equivalence is checked.

## Structure

- `src/conversion/` — general method for converting any matrix into an
  adjacency matrix, and from there into an adjacency list (and back).
- `src/operations/` — adjacency-list analogs of matrix operations
  (starting with multiplication).
- `src/measurement/` — memory measurement and equivalence-check
  utilities (`memory_utils.py`).
- `src/synthetic/` — synthetic graph generators: `generator.py` (small
  dense matrices for conversion tests) and `edge_generator.py` (G(n, m)
  edge lists for the GCN size and density sweeps).
- `src/gcn/` — device-portable two-layer GCN that runs on dense, COO, or
  CSR normalized adjacency (see `docs/gcn_inference_plan.md`), plus edge
  pruning (`pruning.py`) and error analysis (`error_analysis.py`, see
  `docs/pruning_and_error_analysis.md`).
- `src/mlp/` — Fashion-MNIST MLP weight pruning: signed-weight pruning
  interface, dense / dense+mask / COO / CSR weight storage, harness entry
  points (see `docs/mlp_weight_pruning_plan.md`).
- `scripts/` — GCN entry points: train, compare formats, benchmark,
  synthetic sweeps (`run_synthetic_sweep.py`), pruning
  (`run_pruning_experiments.py`); MLP entry points (`run_mlp_experiments.py`).
- `configs/` — experiment configs (`gcn_baseline.json`, `mlp_fashion_mnist.json`).
- `tests/` — round-trip correctness tests and equivalence tests.
- `docs/` — formalization write-up and `memory_eval_spec.md`.
- `data/` — downloaded datasets (not committed — see `.gitignore`).
- `reports/` — weekly updates, results, and graphs.
- `notebooks/publication_reproduction.ipynb` — Colab entry point for downloading the datasets to Google Drive, creating a checksum manifest, and verifying publication results.
- `notebooks/mlp_gpu_comparison_results.ipynb` — Colab notebook for the completed RTX 3090/NVML comparison on the `mlp-gpu-comparison` branch.
- `checkpoints/`, `results/raw/` — trained models and per-run benchmark
  JSON (not committed).

## How to run things

For the publication-facing workflow, open `notebooks/publication_reproduction.ipynb` in Google Colab. It stores downloaded datasets under `My Drive/adjacency-list-project/datasets/` and documents the recorded lab-GPU environment in `docs/reproducibility.md`.

Setup (Python 3.10+; on the NVIDIA machine install the CUDA build of
PyTorch first):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### GCN: dense vs COO vs CSR

1. Unit tests (offline). The Cora integration test downloads data, so
   it only runs when asked for:

   ```bash
   pytest
   pytest -m integration
   ```

2. Train the Cora GCN on CPU, using COO adjacency. This downloads Cora to
   `data/` on the first run:

   ```bash
   python scripts/train_gcn.py --dataset cora --device cpu --output checkpoints/cora_seed42.pt
   ```

3. Check that the same checkpoint gives equivalent predictions with dense,
   COO and CSR. The script exits non-zero if any format fails:

   ```bash
   python scripts/compare_gcn_formats.py --dataset cora --device cpu --checkpoint checkpoints/cora_seed42.pt
   ```

4. CPU benchmark dry run. Each run covers one dataset, format, device and
   repetition, and writes one JSON file:

   ```bash
   python scripts/benchmark_gcn.py --dataset cora --format csr --device cpu \
     --checkpoint checkpoints/cora_seed42.pt --output results/raw/cora_csr_cpu_rep0.json
   ```

   To see all results as tables and charts, run the summary script. It
   reads every JSON file in `results/raw/` and writes
   `results/summary/summary.md` plus PNG charts. Open `summary.md` with
   the Markdown preview (Cmd+Shift+V in VS Code):

   ```bash
   python scripts/compare_gcn_formats.py --checkpoint checkpoints/cora_seed42.pt \
     --output results/raw/cora_format_comparison_cpu.json
   python scripts/summarize_gcn_results.py
   ```

5. **CPU timings are for debugging only** and are marked
   `latency_is_debug_only: true`. Official latency and GPU-memory results
   will be collected later on the lab NVIDIA GPU by running the same
   commands with `--device cuda:0`. See `docs/gcn_inference_plan.md` §5.

### GCN: synthetic size and density sweeps

These use random G(n, m) graphs and an untrained GCN with fixed random weights,
so no checkpoint is needed. Each run is checked against COO on CPU. Run the
pilot first, then the two sweeps. Each command writes JSON files to
`results/synthetic/<sweep>_<device>/`, and you can rerun a command to resume
it. See `docs/gcn_inference_plan.md` §8.

```bash
python scripts/run_synthetic_sweep.py --sweep pilot --device cuda:0
python scripts/run_synthetic_sweep.py --sweep size --device cuda:0
python scripts/run_synthetic_sweep.py --sweep density --device cuda:0
```

To get tables, crossover points and charts for every sweep folder, run the
command below. It writes `results/synthetic/summary/summary.md` and the PNG
charts:

```bash
python scripts/summarize_synthetic_results.py
```

### GCN: PubMed, edge pruning and error analysis

PubMed uses the same model and procedure as Cora. Pruning removes unique
undirected edges, either at random (pruning seeds 101–103) or least
feature-similar first. It then re-evaluates each dataset's one frozen checkpoint
with CSR at 0/10/25/50/75% removal and reports accuracy loss, prediction
disagreement, memory, latency and a prediction-margin analysis. The method,
fixed settings, theory and full reproduction commands are in
`docs/pruning_and_error_analysis.md`. Short version, on the lab GPU:

```bash
python scripts/run_pruning_experiments.py --dataset cora --stage full --device cuda:1
python scripts/run_pruning_experiments.py --dataset cora --stage verify --device cuda:1
python scripts/train_gcn.py --dataset pubmed --device cuda:1 --output checkpoints/pubmed_seed42_gpu.pt
# ...PubMed format comparison and benchmarks (see the doc), then the same two stages with --dataset pubmed
python scripts/summarize_pruning_results.py   # writes results/pruning/summary/
```

### MLP: weight pruning on Fashion-MNIST

One fixed MLP (784-300-100-10) is trained with model seeds 42/43/44. Its
weights are then pruned by global magnitude, top-K per output neuron, or global random
(50-99% sparsity, no fine-tuning), and the same pruned weights are run as
pruned dense, dense+mask, COO and CSR at batch sizes 1, 32 and 256. Design,
pruning contract and harness interface: `docs/mlp_weight_pruning_plan.md`.
On the lab GPU:

```bash
python scripts/run_mlp_experiments.py --stage pilot     --device cuda:1   # seed 42, magnitude 90%: checks the pipeline
python scripts/run_mlp_experiments.py --stage train     --device cuda:1
python scripts/run_mlp_experiments.py --stage evaluate  --device cuda:1
python scripts/run_mlp_experiments.py --stage benchmark --device cuda:1   # ~1,650 runs: use tmux
python scripts/summarize_mlp_results.py --results-dir results/mlp/cuda1
```

### MLP follow-up: statistical pruning, recovery, protected output layer, LoRA, INT8

Five follow-up experiments reuse the sweep above as their baselines:
- the professor's statistical rule (keep |w - mean| > k std), compared with global magnitude at the same retained count;
- masked fine-tuning;
- a dense output layer at matched storage;
- rank-4 LoRA adapters;
- INT8 without pruning.

Plan, choices and controls are in `docs/mlp_followup_plan.md`. Seed 42 first:

```bash
python scripts/run_mlp_followup.py --experiments statistical --stage all --seeds 42 --device cuda:1
python scripts/run_mlp_followup.py --experiments finetune protect_fc3 lora int8 --stage all --seeds 42 --device cuda:1
python scripts/summarize_mlp_followup.py --run cuda1
```

### MLP: all formats on the GPU, with energy

Pranavi's adjacency-list and low-rank factor networks, measured on the lab GPU next to dense, dense+mask, COO and
CSR, with the same checkpoints, seeds, batch sizes, warm-ups and repetitions as the original sweep, plus GPU
energy from NVML (average power, energy per batch and per example). Design and decisions:
`docs/mlp_gpu_comparison_plan.md`. On the lab GPU (after `pip install nvidia-ml-py`):

```bash
python scripts/run_mlp_gpu_comparison.py --stage pilot --seeds 42 --device cuda:1
python scripts/run_mlp_gpu_comparison.py --stage all --seeds 42 43 44 --device cuda:1   # use tmux
python scripts/summarize_mlp_gpu_comparison.py --run cuda1
```

### Existing utilities

```bash
python src/measurement/run_benchmarks.py   # structural memory vs sparsity
python src/operations/multiplication.py    # adjacency-list multiply demo
python src/operations/strassen.py          # Strassen demo
```
