# Reproducibility and execution environment

## Publication notebook

Run [`notebooks/publication_reproduction.ipynb`](../notebooks/publication_reproduction.ipynb) in Google Colab. It clones the repository and verifies the committed results.

## Datasets

The raw datasets are not committed to GitHub because `data/` is gitignored. Cora, PubMed and Fashion-MNIST, together with their SHA-256 checksums, are available in a public Google Drive folder: <https://drive.google.com/drive/folders/1Gtqxh_C34bUozvIL1aU5zx3kbaS-_KsY>.

## Where the existing experiments ran

The committed GPU result metadata identifies the execution environment as:

| Field | Recorded value |
|---|---|
| Hardware | NVIDIA GeForce RTX 3090 |
| CUDA device | `cuda:1` |
| OS/platform | Linux x86-64, kernel `6.8.0-138-generic`, glibc 2.39 |
| PyTorch | `2.14.1+cu130` |
| CUDA | `13.0` |
| Historical working directory | `/data/adjli/adjacency-list-project` |

For a publication statement, use: “Experiments were run on a lab server with an NVIDIA GeForce RTX 3090.”

## Main rerun commands

From the repository root:

```bash
python scripts/train_gcn.py --dataset cora --device cuda:1 --output checkpoints/cora_seed42_gpu.pt
python scripts/compare_gcn_formats.py --dataset cora --device cuda:1 --checkpoint checkpoints/cora_seed42_gpu.pt
python scripts/train_gcn.py --dataset pubmed --device cuda:1 --output checkpoints/pubmed_seed42_gpu.pt
python scripts/compare_gcn_formats.py --dataset pubmed --device cuda:1 --checkpoint checkpoints/pubmed_seed42_gpu.pt
python scripts/run_synthetic_sweep.py --sweep size --device cuda:1
python scripts/run_synthetic_sweep.py --sweep density --device cuda:1
python scripts/run_mlp_experiments.py --stage pilot --device cuda:1
python scripts/run_mlp_experiments.py --stage train --device cuda:1
python scripts/run_mlp_experiments.py --stage evaluate --device cuda:1
python scripts/run_mlp_experiments.py --stage benchmark --device cuda:1
```

The notebook verifies the already committed `results/gpu/*_format_comparison_cuda1.json` artifacts without changing them.
