# Privacy-Preserving Alignment at a Cost

**Mitigating Demographic Disparities in Differentially Private RLHF Reward Modeling via Adaptive Gradient Scaling**

Abraham Yilma · Bereket Demissie

This repository contains the paper, implementation, experiments, and results for a study of
differentially private (DP) reward modeling in RLHF, and a bounded mitigation method — Adaptive
Gradient Scaling (AGS) — aimed at reducing worst-group degradation under a fixed privacy budget.

## What this project asks

Reward models are the stage of RLHF where human preference comparisons first become an object of
learning, which makes them both privacy-sensitive and fairness-sensitive. The study asks two
questions on the PRISM preference dataset, using participant region as the group attribute:

1. Does example-level differential privacy widen the demographic accuracy gap of a reward model
   (`Gap_DP > Gap_NP`)?
2. Can bounded Adaptive Gradient Scaling reduce worst-group degradation at a fixed `(ε, δ)` budget,
   without changing the privacy guarantee?

The method assigns each group a bounded, group-specific scaling factor and applies it to the
per-example loss **before** DP-SGD clipping, so the per-step sensitivity — and therefore the RÉnyi
privacy accounting — is preserved.

## Contents

| Path | Description |
|------|-------------|
| `main.pdf` | The paper (literature review and methodology). |
| `dp_rlhf_fairness_full.ipynb` | Main implementation: DP-SGD reward modeling, AGS, static/balanced baselines, RÉnyi accounting, group metrics, mechanism analysis, ablations. |
| `dp_rlhf_fairness (1).ipynb` | Earlier variant of the implementation. |
| `results/` | All experiment outputs: `results.jsonl` (grid), `results_ablation.jsonl`, `nonprivate.json`, summary tables (`table_*.csv`), and figures (`fig_*.png`). |
| `draft_sections.pdf` | Draft write-up of the empirical sections generated from `results/`. |
| `gen_draft.py` | Builds `draft_sections.pdf` from the files in `results/`. |
| `run_full.py`, `supervise_run.sh`, `stop_when_done.sh`, `watch_and_record.sh` | Scripts used to run the full grid unattended on a single GPU and to keep the job resilient. |
| `cpu_validate.py`, `l4_timing.py`, `smoke_nb.py`, `diag.py`, `check_*.py` | Validation, timing, and diagnostic helpers. |
| `recovered_*` | Backups of run artifacts (`results.jsonl`, `nonprivate.json`, census, and the tokenized preference pairs `recovered_pairs_region.pkl`). |
| `*.log`, `run_stream.txt` | Logs from the full run. |

## Experimental setup (pilot run)

- **Model:** Pythia-160M with a scalar reward head and LoRA adapters.
- **Data:** PRISM pairwise preference comparisons; group attribute is participant region.
  Group-level metrics are reported over the nine regions with at least 100 evaluation examples.
- **Privacy:** Opacus DP-SGD with a RÉnyi accountant, `ε ∈ {1, 2, 4, 8}`, `δ = 1.25e-4`, batch
  size 64, clipping norm set to the median per-example gradient norm.
- **Conditions:** non-private baseline, standard DP-SGD, DP-SGD + AGS, DP-SGD + static
  inverse-frequency weights, DP-SGD + group-balanced sampling.
- **Budget:** the full 32-run grid plus 8 ablations ran in about 2.5 hours on a single L4 GPU.

## Results summary

At this reduced scale the reward model is only modestly above chance (non-private average accuracy
0.564, worst-group 0.483, gap 0.150), and every privacy/fairness effect should be read in that
light.

- **Privacy vs. utility:** DP-SGD lowers average accuracy to ~0.51 and worst-group accuracy to
  ~0.454, consistently across `ε`.
- **Privacy vs. fairness:** DP does **not** widen the demographic gap in this pilot; every private
  configuration has a gap at or below the non-private 0.150, because privacy pulls the stronger
  regions toward chance faster than the weaker ones.
- **AGS:** small worst-group gains at the strongest privacy levels (e.g. +0.015 at `ε = 1`) with no
  average-accuracy cost, but within seed-to-seed noise.
- **Mechanism:** per-group clipping rates vary widely (≈0.08–0.80 at `ε = 1`), confirming the uneven
  private optimization the method targets, even where the downstream fairness effect is not yet
  measurable.
- **Ablations:** a narrow scaling range `(0.75, 1.25)` and moderate smoothing help; an aggressive
  range hurts — consistent with the paper's argument for a conservative, bounded design.

These are pilot results at Pythia-160M with 4,000 pairs and two seeds. A run at the planned
Pythia-410M scale, with the full dataset and more seeds, is needed to test the central hypotheses
rather than merely bound them.

## Reproducing

The main experiment lives in `dp_rlhf_fairness_full.ipynb`. It was run on Google Colab with an L4
GPU. The notebook installs its dependencies (Opacus, Transformers, PEFT, Datasets) in its first
cell and writes all artifacts to an output directory that mirrors `results/`. `run_full.py` executes
the notebook's cells in order with retry/resume for unattended runs. `gen_draft.py` rebuilds the
write-up from `results/`.

## Data

The preference data is derived from the **PRISM Alignment Dataset** (Kirk et al., NeurIPS 2024
Datasets and Benchmarks Track). Please consult the PRISM dataset's own license and terms before
redistributing or reusing the derived files in this repository (`recovered_pairs_region.pkl`).
