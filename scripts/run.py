"""One entry point for every milestone result.

Examples:
    python scripts/run.py explore
    python scripts/run.py lgbm --features table --tasks study-outcome study-adverse
    python scripts/run.py lgbm --features agg
    python scripts/run.py rdl --text glove
    python scripts/run.py tables
    python scripts/run.py all            # everything above, in order

Add ``--dataset path/to/local/folder`` to run on a local copy (the tests use a tiny
synthetic one). Results land in ``results/``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reltrial import data as D  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["explore", "lgbm", "rdl", "tables", "bootstrap", "ensemble",
                                          "figures", "cases", "all"])
    p.add_argument("--dataset", default=D.DEFAULT_DATASET)
    p.add_argument("--tasks", nargs="+", default=list(D.TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--results", default="results")
    p.add_argument("--max_train", type=int, default=None,
                   help="train on the most recent ~N training rows only (large datasets)")
    # LightGBM
    p.add_argument("--features", nargs="+", default=["table", "agg"],
                   choices=["table", "agg", "agg_nohist"])
    p.add_argument("--n_trials", type=int, default=20, help="tuning budget per model")
    # RDL
    p.add_argument("--text", default="glove", choices=["glove", "hash", "none"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--history", action="store_true",
                   help="give the GNN the time-safe label history of linked entities")
    p.add_argument("--history_as_of", default="seed", choices=["seed", "start"],
                   help="compute --history as of the seed time (default) or the trial's start")
    p.add_argument("--graph_history", action="store_true",
                   help="write time-safe label history onto junction rows (history in the graph)")
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--num_neighbors", type=int, default=128)
    p.add_argument("--max_steps_per_epoch", type=int, default=2000)
    p.add_argument("--arch", default="sage", choices=["sage", "relgnn"],
                   help="sage: RelBench's hetero GraphSAGE; relgnn: RelGNN with its official config")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=None, help="early stopping (epochs)")
    p.add_argument("--tune", type=int, default=0,
                   help="random-search trials on validation before training (0 = off)")
    p.add_argument("--cache_dir", default=os.path.expanduser("~/.cache/reltrial"))
    p.add_argument("--mask_eval", action="store_true",
                   help="deletion test: also score with label history masked at inference")
    p.add_argument("--save_embeddings", action="store_true",
                   help="export trial embeddings for C3 (first seed only)")
    return p.parse_args()


def main() -> None:
    a = parse()
    runs = f"{a.results}/runs"
    preds = f"{a.results}/preds"
    cmds = ["explore", "lgbm", "rdl", "tables"] if a.command == "all" else [a.command]
    dataset = None
    bundles = {}

    def bundle(task):
        nonlocal dataset
        if task not in bundles:
            print(f"Loading {a.dataset} / {task} ...")
            bundles[task] = D.load_bundle(task, a.dataset, dataset=dataset, max_train=a.max_train)
            dataset = bundles[task].dataset
        return bundles[task]

    for cmd in cmds:
        if cmd == "explore":
            from reltrial import explore

            explore.run({t: bundle(t) for t in a.tasks}, out_dir=f"{a.results}/explore")
        elif cmd == "lgbm":
            from reltrial import lgbm

            for t in a.tasks:
                for fs in a.features:
                    lgbm.run(bundle(t), feature_set=fs, seeds=a.seeds, n_trials=a.n_trials,
                             out_dir=runs, save_preds=preds, mask_eval=a.mask_eval)
        elif cmd == "rdl":
            from reltrial import rdl

            for t in a.tasks:
                b = bundle(t)
                print(f"[{t}] building graph (text={a.text}) ...")
                data, stats = rdl.build_graph(b, cache_dir=f"{a.cache_dir}/{Path(a.dataset).name}",
                                              text=a.text, graph_history=a.graph_history)
                hist = rdl.history_features(b, as_of=a.history_as_of) if a.history else None
                prefix = "relgnn" if a.arch == "relgnn" else "rdl_sage"
                name = prefix + ("_notext" if a.text == "none" else "") + \
                    ("_hist" if a.history else "") + \
                    ("_atstart" if a.history and a.history_as_of == "start" else "") + \
                    ("_ghist" if a.graph_history else "") + ("_tuned" if a.tune else "") + \
                    (f"_L{a.num_layers}" if a.num_layers != 2 and a.arch == "sage" else "") + \
                    (f"_e{a.epochs}" if a.epochs != 30 else "")
                # Settings: our defaults; RelGNN's official per-task config for --arch relgnn.
                kw = dict(epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, channels=a.channels,
                          num_layers=a.num_layers, num_neighbors=a.num_neighbors,
                          max_steps_per_epoch=a.max_steps_per_epoch, arch=a.arch,
                          dropout=a.dropout, weight_decay=a.weight_decay, patience=a.patience)
                if a.arch == "relgnn":
                    kw.update(rdl.relgnn_config(a.dataset, t))
                if a.tune:
                    print(f"[{t}] tuning {name} ({a.tune} trials on validation, seed 0) ...")
                    fixed = {k: v for k, v in kw.items() if k not in rdl.TUNE_SPACE}
                    fixed["patience"] = a.patience or 6
                    base = {k: kw[k] for k in rdl.TUNE_SPACE}
                    kw.update(rdl.tune(b, data, stats, n_trials=a.tune, base=base, hist=hist, **fixed))
                    kw["patience"] = fixed["patience"]
                print(f"[{t}] training {name} with {kw}")
                rdl.run(b, data, stats, seeds=a.seeds, hist=hist, out_dir=runs, save_preds=preds,
                        model_name=name, mask_eval=a.mask_eval,
                        save_embeddings=f"{a.results}/embeddings" if a.save_embeddings else None,
                        **kw)
        elif cmd == "bootstrap":
            from reltrial import significance

            significance.run({t: bundle(t) for t in a.tasks}, preds_root=preds,
                             out_dir=f"{a.results}/tables")
        elif cmd == "ensemble":
            from reltrial import ensemble

            ensemble.run({t: bundle(t) for t in a.tasks}, results=a.results)
        elif cmd == "cases":
            from reltrial import cases

            cases.run(bundle("study-outcome"), preds_root=preds, out_dir=f"{a.results}/tables")
        elif cmd == "figures":
            from reltrial import figures

            figures.pareto(runs, f"{a.results}/figures/pareto.png")
            if Path(f"{a.results}/masking").exists():
                figures.masking_bars(f"{a.results}/masking", f"{a.results}/figures/masking.png")
        elif cmd == "tables":
            from reltrial import masking, tables

            tables.build(runs_dir=runs, out_dir=f"{a.results}/tables")
            md = masking.summarize(f"{a.results}/masking", f"{a.results}/tables")
            if md:
                print(md)


if __name__ == "__main__":
    main()
