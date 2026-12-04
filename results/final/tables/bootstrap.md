| Task | Question | A | B | Split | A − B (better = +) | 95% CI | P(A better) |
|---|---|---|---|---|---|---|---|
| study-outcome | label history | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | Blend: LightGBM + aggregates & GNN (GloVe text) | val | +0.000 | [-0.002, +0.002] | 0.597 |
| study-outcome | label history | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | Blend: LightGBM + aggregates & GNN (GloVe text) | test | +0.002 | [-0.001, +0.004] | 0.920 |
| study-outcome | label history | GNN (GloVe text) + label history | GNN (GloVe text) | val | +0.032 | [+0.010, +0.055] | 0.997 |
| study-outcome | label history | GNN (GloVe text) + label history | GNN (GloVe text) | test | +0.037 | [+0.012, +0.064] | 0.998 |
| study-outcome | label history | GNN (GloVe text) + label history, tuned | GNN (GloVe text), tuned | val | +0.029 | [+0.002, +0.057] | 0.982 |
| study-outcome | label history | GNN (GloVe text) + label history, tuned | GNN (GloVe text), tuned | test | -0.004 | [-0.033, +0.027] | 0.401 |
| study-outcome | label history | GNN, no text + label history | GNN, no text | val | +0.042 | [+0.014, +0.069] | 0.999 |
| study-outcome | label history | GNN, no text + label history | GNN, no text | test | +0.060 | [+0.031, +0.089] | 1.000 |
| study-outcome | label history | RelGNN (GloVe text) + label history | RelGNN (GloVe text) | val | +0.027 | [+0.001, +0.052] | 0.981 |
| study-outcome | label history | RelGNN (GloVe text) + label history | RelGNN (GloVe text) | test | +0.030 | [+0.002, +0.060] | 0.982 |
| study-outcome | label history | LightGBM + aggregates | LightGBM + aggregates, no label history | val | +0.001 | [-0.016, +0.017] | 0.536 |
| study-outcome | label history | LightGBM + aggregates | LightGBM + aggregates, no label history | test | +0.007 | [-0.013, +0.028] | 0.769 |
| study-outcome | text | GNN (GloVe text) | GNN, no text | val | +0.006 | [-0.020, +0.030] | 0.663 |
| study-outcome | text | GNN (GloVe text) | GNN, no text | test | +0.027 | [-0.002, +0.056] | 0.963 |
| study-outcome | tuning | GNN (GloVe text), tuned | GNN (GloVe text) | val | +0.003 | [-0.015, +0.020] | 0.662 |
| study-outcome | tuning | GNN (GloVe text), tuned | GNN (GloVe text) | test | +0.035 | [+0.016, +0.054] | 1.000 |
| study-outcome | RelGNN vs GraphSAGE | RelGNN (GloVe text) | GNN (GloVe text) | val | -0.002 | [-0.024, +0.019] | 0.417 |
| study-outcome | RelGNN vs GraphSAGE | RelGNN (GloVe text) | GNN (GloVe text) | test | -0.005 | [-0.028, +0.018] | 0.327 |
| study-outcome | RelGNN vs GraphSAGE (with history) | RelGNN (GloVe text) + label history | GNN (GloVe text) + label history | val | -0.007 | [-0.022, +0.008] | 0.172 |
| study-outcome | RelGNN vs GraphSAGE (with history) | RelGNN (GloVe text) + label history | GNN (GloVe text) + label history | test | -0.012 | [-0.028, +0.003] | 0.053 |
| study-outcome | LightGBM vs best GNN | LightGBM + aggregates | GNN (GloVe text) + label history | val | +0.029 | [+0.009, +0.049] | 0.998 |
| study-outcome | LightGBM vs best GNN | LightGBM + aggregates | GNN (GloVe text) + label history | test | +0.022 | [-0.001, +0.045] | 0.972 |
| study-outcome | LightGBM (own row) vs GNN | LightGBM (trial table) | GNN (GloVe text) | val | +0.050 | [+0.023, +0.076] | 1.000 |
| study-outcome | LightGBM (own row) vs GNN | LightGBM (trial table) | GNN (GloVe text) | test | +0.054 | [+0.024, +0.083] | 1.000 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) | LightGBM + aggregates | val | +0.001 | [-0.001, +0.002] | 0.757 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) | LightGBM + aggregates | test | +0.001 | [-0.001, +0.003] | 0.916 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) | GNN (GloVe text) | val | +0.062 | [+0.036, +0.086] | 1.000 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) | GNN (GloVe text) | test | +0.061 | [+0.035, +0.089] | 1.000 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | LightGBM + aggregates | val | +0.001 | [-0.001, +0.003] | 0.789 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | LightGBM + aggregates | test | +0.003 | [+0.001, +0.005] | 0.993 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | GNN (GloVe text) + label history | val | +0.030 | [+0.012, +0.048] | 1.000 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates & GNN (GloVe text) + label history | GNN (GloVe text) + label history | test | +0.025 | [+0.005, +0.045] | 0.992 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates, no label history & GNN (GloVe text) | LightGBM + aggregates, no label history | val | +0.001 | [-0.001, +0.003] | 0.848 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates, no label history & GNN (GloVe text) | LightGBM + aggregates, no label history | test | +0.001 | [-0.001, +0.003] | 0.864 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates, no label history & GNN (GloVe text) | GNN (GloVe text) | val | +0.061 | [+0.037, +0.084] | 1.000 |
| study-outcome | blend vs single model | Blend: LightGBM + aggregates, no label history & GNN (GloVe text) | GNN (GloVe text) | test | +0.053 | [+0.027, +0.079] | 1.000 |
| study-outcome | history used at inference | LightGBM + aggregates | LightGBM + aggregates, history masked at inference | val | +0.032 | [+0.012, +0.052] | 1.000 |
| study-outcome | history used at inference | LightGBM + aggregates | LightGBM + aggregates, history masked at inference | test | +0.024 | [+0.003, +0.047] | 0.986 |
| study-outcome | history in the graph | GNN (GloVe text) + history in the graph | GNN (GloVe text) | val | +0.006 | [-0.005, +0.018] | 0.865 |
| study-outcome | history in the graph | GNN (GloVe text) + history in the graph | GNN (GloVe text) | test | -0.003 | [-0.015, +0.009] | 0.317 |
| study-outcome | history in the graph vs at the head | GNN (GloVe text) + history in the graph | GNN (GloVe text) + label history | val | -0.026 | [-0.048, -0.003] | 0.013 |
| study-outcome | history in the graph vs at the head | GNN (GloVe text) + history in the graph | GNN (GloVe text) + label history | test | -0.040 | [-0.068, -0.014] | 0.003 |
| study-outcome | history used at inference | GNN (GloVe text) + label history | GNN (GloVe text) + label history, history masked at inference | val | +0.052 | [+0.027, +0.077] | 1.000 |
| study-outcome | history used at inference | GNN (GloVe text) + label history | GNN (GloVe text) + label history, history masked at inference | test | +0.041 | [+0.012, +0.070] | 0.997 |
| study-outcome | history at seed time vs at trial start | GNN (GloVe text) + label history | GNN (GloVe text) + label history (as of trial start) | val | +0.014 | [-0.003, +0.030] | 0.944 |
| study-outcome | history at seed time vs at trial start | GNN (GloVe text) + label history | GNN (GloVe text) + label history (as of trial start) | test | +0.030 | [+0.013, +0.047] | 1.000 |
| study-outcome | history at the head vs in the graph, same date | GNN (GloVe text) + label history (as of trial start) | GNN (GloVe text) + history in the graph | val | +0.012 | [-0.013, +0.036] | 0.838 |
| study-outcome | history at the head vs in the graph, same date | GNN (GloVe text) + label history (as of trial start) | GNN (GloVe text) + history in the graph | test | +0.010 | [-0.019, +0.040] | 0.757 |

Paired bootstrap over rows (2000 resamples), metrics averaged over seeds. AUROC difference for classification; NMAE difference (sign flipped) for regression.
