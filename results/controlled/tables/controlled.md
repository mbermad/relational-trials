| Sponsor quality | Strength | Model | AUROC without history | with history | Gain | 95% CI |
|---|---|---|---|---|---|---|
| hidden | 0 | GNN | 0.533 | 0.526 | -0.007 | [-0.020, +0.007] |
| hidden | 0.5 | GNN | 0.533 | 0.617 | +0.084 | [+0.058, +0.111] |
| hidden | 1 | GNN | 0.544 | 0.719 | +0.175 | [+0.149, +0.200] |
| hidden | 2 | GNN | 0.586 | 0.841 | +0.254 | [+0.228, +0.278] |
| hidden | 0 | GNN, history in graph | 0.533 | 0.537 | +0.004 | [+0.001, +0.007] |
| hidden | 0.5 | GNN, history in graph | 0.533 | 0.602 | +0.069 | [+0.045, +0.097] |
| hidden | 1 | GNN, history in graph | 0.544 | 0.715 | +0.171 | [+0.146, +0.195] |
| hidden | 2 | GNN, history in graph | 0.586 | 0.834 | +0.248 | [+0.222, +0.272] |
| hidden | 0 | LightGBM | 0.525 | 0.528 | +0.003 | [-0.008, +0.012] |
| hidden | 0.5 | LightGBM | 0.536 | 0.614 | +0.078 | [+0.052, +0.104] |
| hidden | 1 | LightGBM | 0.527 | 0.716 | +0.189 | [+0.160, +0.221] |
| hidden | 2 | LightGBM | 0.500 | 0.837 | +0.337 | [+0.308, +0.365] |
| visible | 0 | GNN | 0.530 | 0.534 | +0.004 | [-0.002, +0.011] |
| visible | 0.5 | GNN | 0.602 | 0.610 | +0.009 | [+0.001, +0.016] |
| visible | 1 | GNN | 0.705 | 0.714 | +0.009 | [+0.003, +0.015] |
| visible | 2 | GNN | 0.817 | 0.838 | +0.021 | [+0.014, +0.028] |
| visible | 0 | GNN, history in graph | 0.530 | 0.530 | +0.000 | [-0.003, +0.003] |
| visible | 0.5 | GNN, history in graph | 0.602 | 0.607 | +0.006 | [+0.002, +0.010] |
| visible | 1 | GNN, history in graph | 0.705 | 0.714 | +0.010 | [+0.005, +0.014] |
| visible | 2 | GNN, history in graph | 0.817 | 0.835 | +0.018 | [+0.012, +0.023] |
| visible | 0 | LightGBM | 0.525 | 0.528 | +0.003 | [-0.008, +0.012] |
| visible | 0.5 | LightGBM | 0.536 | 0.614 | +0.078 | [+0.052, +0.104] |
| visible | 1 | LightGBM | 0.527 | 0.716 | +0.189 | [+0.160, +0.221] |
| visible | 2 | LightGBM | 0.500 | 0.837 | +0.337 | [+0.308, +0.365] |

Test AUROC, mean of seeds; gain = with - without history, paired bootstrap (1000 resamples) on the test split.
