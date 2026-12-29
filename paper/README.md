# Paper

`main.tex` is the IEEE conference paper, `references.bib` contains its
references, and `figures/` contains the four PDF figures that `main.tex`
includes. The Overleaf project is the working copy of the paper. After each
revision, copy `main.tex`, `references.bib` and `figures/` into this folder.

Compile with pdfLaTeX and BibTeX. The paper uses `ieeeconf.cls` from the
conference template package when it is present and the standard `IEEEtran`
class otherwise.

The numbers in the paper come from the following committed files:

| Result | File |
|---|---|
| Analytical and stored weight storage | `results/mlp/summary_cuda1/weight_storage.csv` |
| Statistical graph construction | `reports/statistical_graph_conversion.csv` |
| Edge-type ablation | `reports/statistical_edge_type_ablation.csv` |
| Low-rank factor adjacency lists on the CPU | `reports/low_rank_adjacency.csv` |
| Seed-42 CPU adjacency-list benchmark | `reports/adjacency_list_mlp_benchmark.csv` |
| RTX 3090 format and low-rank comparison | `results/mlp_gpu/summary_cuda1/` |
