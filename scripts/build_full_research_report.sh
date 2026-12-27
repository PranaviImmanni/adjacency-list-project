#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
base="$root/reports/project_findings_report.md"
full="$root/reports/project_findings_full.md"

cp "$base" "$full"

append_heading() {
  printf '\n\n---\n\n# Full Results Appendix\n\n'
}

append_heading >> "$full"
cat >> "$full" <<'EOF'
This appendix contains the complete summary tables and raw CSV tables available from the checked-out project and the available Git branches. The main report contains interpreted findings; this appendix preserves the detailed result records in document form.

## A. Current CPU report tables

EOF

for csv in "$root"/reports/*.csv; do
  name="$(basename "$csv")"
  {
    printf '### %s\n\n' "$name"
    printf '```csv\n'
    sed -n '1,20000p' "$csv"
    printf '```\n\n'
  } >> "$full"
done

append_git_file() {
  local title="$1"
  local spec="$2"
  {
    printf '## %s\n\n' "$title"
    printf 'Source: `%s`\n\n' "$spec"
    git -C "$root" show "$spec"
    printf '\n\n'
  } >> "$full"
}

append_git_file "B. Cora and PubMed GCN summary" "origin/main:results/summary_gpu/summary.md"
append_git_file "C. Synthetic size and density sweep summary" "origin/main:results/synthetic/summary/summary.md"
append_git_file "D. GCN pruning and error-analysis summary" "origin/main:results/pruning/summary/summary.md"
append_git_file "E. MLP follow-up summary" "origin/mlp-followup-experiments:results/mlp_followup/summary_cuda1/summary.md"
append_git_file "F. GPU format, low-rank, and energy summary" "origin/mlp-gpu-comparison:results/mlp_gpu/summary_cuda1/summary.md"

{
  printf '## G. Hypergraph raw result tables\n\n'
  for f in results/gpu_initial/*.csv results/gpu_full/*.csv; do
    printf '### %s\n\n' "$f"
    printf '```csv\n'
    git -C "$root" show "origin/dai-hypergraph-experiments:$f"
    printf '```\n\n'
  done
} >> "$full"

cat >> "$full" <<'EOF'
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
EOF

printf '%s\n' "$full"
