# When Does Relational Structure Pay Off?

**Graph models vs. gradient boosting for clinical trial outcome prediction.**
Stanford CS224W (Machine Learning with Graphs) course project, Fall 2026 · Manel Bermad.

[![tests](https://github.com/mbermad/relational-trials/actions/workflows/ci.yml/badge.svg)](https://github.com/mbermad/relational-trials/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mbermad/relational-trials/blob/main/notebooks/final_colab.ipynb)

On RelBench's clinical-trial database (`rel-trial`, 15 tables, 5.4M rows from
ClinicalTrials.gov), graph neural networks trained end to end on the raw tables lose to
gradient-boosted trees. This project shows why, and when it matters:

1. **The GNN misses label history.** How a trial's sponsor and condition fared in earlier
   trials is not stored in any table the GNN can reach. Given that history explicitly, every
   GNN gains +0.03 to +0.06 AUROC; tuning and a stronger architecture (RelGNN) do not
   substitute, and masking the history at inference costs the trained GNN 0.05 AUROC.
2. **A rule, tested.** Explicit label history helps a model exactly when the label cannot be
   derived from what that model already sees. A controlled synthetic experiment confirms it:
   history lifts the GNN by up to +0.25 AUROC when the signal is stored nowhere, and by at
   most +0.02 when the same signal is a column two hops away. On `rel-stack`, where the label
   is one-hop activity, history adds nothing.
3. **Cost.** LightGBM with time-safe aggregates is both the most accurate and the cheapest
   model on `rel-trial` (about 10 s per seed vs. 2–25 min on a GPU); a LightGBM + GNN blend
   adds at most +0.003 AUROC.
4. **History in a static graph goes stale.** Written onto link rows, history is only as
   current as each link's date; at equal freshness it works as well as history at the head.

## Results

rel-trial, mean ± 95% CI over 3 seeds (full tables: [`results/final/tables`](results/final/tables)):

| Model | Outcome AUROC (val) | Outcome AUROC (test) | Adverse NMAE (test) |
|---|---|---|---|
| LightGBM + aggregates + label history | **0.700 ± 0.007** | **0.723 ± 0.041** | **0.103 ± 0.004** |
| LightGBM, trial's own row | 0.689 ± 0.013 | 0.718 ± 0.035 | 0.106 ± 0.002 |
| GNN (GloVe text) + label history | 0.671 ± 0.004 | 0.701 ± 0.017 | 0.131 ± 0.002 |
| GNN (GloVe text) | 0.639 ± 0.007 | 0.664 ± 0.036 | 0.130 ± 0.002 |
| RelGNN + label history | 0.663 ± 0.012 | 0.689 ± 0.060 | 0.134 ± 0.002 |
| RelGNN | 0.637 ± 0.015 | 0.659 ± 0.039 | 0.135 ± 0.003 |

Also in [`results/`](results): paired bootstrap tests for every comparison, the deletion
test, LightGBM + GNN blends, the accuracy-vs-cost figure, `rel-stack` and `rel-f1` contrasts
(`rel-f1` is supporting evidence only: two 2026 papers report temporal leakage in it), and
the controlled experiment ([`results/controlled`](results/controlled)).

## Reproduce

**Colab (recommended):** open [`notebooks/final_colab.ipynb`](notebooks/final_colab.ipynb)
with the badge above, pick a GPU, Run all. `QUICK = True` reproduces the core results in
about 30–40 minutes on an L4; `QUICK = False` runs the full 3-seed protocol. The
`final_part*.ipynb` notebooks are the exact runs behind every saved result.

**Local:**

```bash
git clone https://github.com/mbermad/relational-trials.git && cd relational-trials
pip install -e ".[dev]"                     # data, LightGBM, evaluation, tests
pip install -e ".[gnn]"                     # + PyTorch Geometric, PyTorch Frame
pip install pyg-lib -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html  # TORCH = your torch minor version + .0, CUDA e.g. cu130

python scripts/run.py explore                          # schema, label stats, figures
python scripts/run.py lgbm --features table agg agg_nohist --mask_eval
python scripts/run.py rdl --text glove                 # GNN
python scripts/run.py rdl --text glove --history       # GNN + label history at the head
python scripts/run.py rdl --text glove --graph_history # GNN + label history in the graph
python scripts/run.py rdl --arch relgnn --history      # RelGNN, official config
python scripts/run.py ensemble && python scripts/run.py tables && python scripts/run.py bootstrap && python scripts/run.py figures
pytest -q                                              # 36 tests on synthetic data
```

Every command accepts `--dataset`, `--tasks`, `--seeds`, `--results`;
`python scripts/run.py -h` lists all options.

## Design

```
src/reltrial/
  data.py       load a RelBench task + train/val/test tables (test labels for offline eval)
  features.py   leakage-safe tabular + relational aggregate features
  lgbm.py       LightGBM: fixed random-search budget on val, then several seeds
  rdl.py        relational entity graph + hetero GraphSAGE / RelGNN, label history (head or graph)
  relgnn/       RelGNN layers (vendored, MIT)
  evaluate.py   metrics, run records, CIs
  significance.py  paired bootstrap for every comparison
  masking.py    deletion test: history masked at inference
  ensemble.py   LightGBM + GNN blend, weight picked on validation
  cases.py      case studies: trials where history moved the GNN most
  controlled.py controlled synthetic experiment (hidden vs. visible sponsor quality)
  figures.py    accuracy-vs-cost and masking figures
  explore.py    schema summary, label statistics, figures
  tables.py     results tables (Markdown, LaTeX)
scripts/run.py  one command per result
tests/          leakage tests, metric tests, end-to-end runs on synthetic data
notebooks/      final_colab.ipynb (submission) + the notebooks behind each saved result
```

**Leakage rules.** A prediction for a trial at seed time *t* may only use (1) database rows
dated ≤ *t*, the rule RelBench's temporal neighbor sampler applies to the GNN, and (2) other
trials' labels once they are known, i.e. label time + the task's 1-year window ≤ *t*.
`tests/test_features.py` checks both on hand-built examples.

**Fair comparison.** All models share the same splits, metrics, seeds (0, 1, 2) and logging.
LightGBM variants get the same tuning budget (20 trials); the GNN uses RelBench's reference
hyperparameters, plus a tuned variant (12 random-search trials); RelGNN uses its official
per-task configuration. Every run writes `results/runs/<task>/<model>/seed<k>.json` with metrics,
training time, inference latency and peak GPU memory.

## Acknowledgements

`src/reltrial/rdl.py` adapts RelBench's reference GNN (Apache-2.0); `src/reltrial/relgnn/`
vendors RelGNN (Chen, Kanatsoulis & Leskovec, ICML 2025; MIT). Data: RelBench `rel-trial`
(Robinson et al., NeurIPS 2024), derived from ClinicalTrials.gov via the AACT database.
