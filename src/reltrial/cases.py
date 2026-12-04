"""Case studies: test trials where label history moved the GNN's prediction the most.

For each trial we show what the history model saw: the lead sponsor's and the conditions'
earlier trials whose outcomes were known at prediction time, and how the GNN's predicted
probability changed when history was added (both seed-averaged). We pick the largest moves
toward the true outcome, and, to stay honest, the largest move away from it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .data import TaskBundle
from .significance import load_seed_preds


def _name_col(df: pd.DataFrame, prefer=("name", "mesh_term", "brief_title", "official_title")) -> str:
    for c in prefer:
        if c in df.columns:
            return c
    return next(c for c in df.columns if df[c].dtype == object)


def _record(bundle: TaskBundle, link: str, key: str, ids, t: pd.Timestamp) -> Dict:
    """Outcomes of earlier trials linked to ``ids`` that were KNOWN by time t."""
    task, db = bundle.task, bundle.db
    links = db.table_dict[link].df[[task.entity_col, key]]
    hist = bundle.history_rows
    known = hist[pd.to_datetime(hist[task.time_col]) + task.timedelta <= t]
    k = known.merge(links[links[key].isin(list(ids))], on=task.entity_col)
    k = k.drop_duplicates(task.entity_col)
    return {"n": int(len(k)), "met": int(k[task.target_col].sum())}


def find(bundle: TaskBundle, preds_root: str, base: str = "rdl_sage", hist: str = "rdl_sage_hist",
         split: str = "test", n_help: int = 3, n_hurt: int = 1, min_record: int = 5) -> List[Dict]:
    task, db = bundle.task, bundle.db
    df = bundle.split(split).df.reset_index(drop=True)
    P0 = load_seed_preds(preds_root, bundle.task_name, base, split)
    P1 = load_seed_preds(preds_root, bundle.task_name, hist, split)
    if P0 is None or P1 is None:
        raise FileNotFoundError(f"need predictions for {base} and {hist} under {preds_root}")
    p0, p1 = P0.mean(0), P1.mean(0)
    y = df[task.target_col].to_numpy(dtype=float)
    toward = (p1 - p0) * (2 * y - 1)  # > 0: history moved the prediction toward the truth

    studies = db.table_dict[task.entity_table].df.set_index(task.entity_col)
    ss = db.table_dict["sponsors_studies"].df
    sponsors = db.table_dict["sponsors"].df.set_index("sponsor_id")
    cs = db.table_dict["conditions_studies"].df
    conds = db.table_dict["conditions"].df.set_index("condition_id")
    title_col = _name_col(studies.reset_index(), ("brief_title", "official_title"))

    def describe(i: int) -> Dict:
        r = df.iloc[i]
        nct, t = r[task.entity_col], pd.Timestamp(r[task.time_col])
        mine = ss[ss[task.entity_col] == nct]
        lead = mine[mine.get("lead_or_collaborator", pd.Series("lead", index=mine.index)) == "lead"]
        lead_ids = list((lead if len(lead) else mine)["sponsor_id"])
        cond_ids = list(cs[cs[task.entity_col] == nct]["condition_id"])
        st = studies.loc[nct] if nct in studies.index else pd.Series(dtype=object)
        return {
            "nct_id": str(nct), "asked_on": f"{t:%Y-%m-%d}",
            "title": str(st.get(title_col, "")),
            "phase": str(st.get("phase", "")),
            "lead_sponsor": ", ".join(str(sponsors.loc[s, _name_col(sponsors.reset_index())])
                                      for s in lead_ids if s in sponsors.index),
            "sponsor_record": _record(bundle, "sponsors_studies", "sponsor_id", lead_ids, t),
            "conditions": ", ".join(str(conds.loc[c, _name_col(conds.reset_index())])
                                    for c in cond_ids[:3] if c in conds.index),
            "condition_record": _record(bundle, "conditions_studies", "condition_id", cond_ids, t),
            "outcome_met": bool(y[i]),
            "p_without_history": round(float(p0[i]), 3),
            "p_with_history": round(float(p1[i]), 3),
        }

    cases = []
    for kind, order, n_max, sign in (("helped", np.argsort(-toward), n_help, 1),
                                     ("hurt", np.argsort(toward), n_hurt, -1)):
        picked = 0
        for i in order:
            if picked >= n_max or sign * toward[i] <= 0:
                break
            c = describe(int(i))
            if c["sponsor_record"]["n"] >= min_record:
                cases.append({"kind": kind, **c})
                picked += 1
    return cases


def to_markdown(cases: List[Dict]) -> str:
    out = []
    for c in cases:
        sr, cr = c["sponsor_record"], c["condition_record"]
        verdict = "met its primary outcome" if c["outcome_met"] else "did not meet its primary outcome"
        head = "History helped" if c["kind"] == "helped" else "History misled"
        out += [f"**{head}: {c['title'] or c['nct_id']}** ({c['nct_id']}, {c['phase']})",
                "",
                f"- Lead sponsor: {c['lead_sponsor'] or 'unknown'}; earlier trials with a known outcome: "
                f"{sr['met']} of {sr['n']} met it.",
                f"- Conditions: {c['conditions'] or 'unknown'}; earlier trials: {cr['met']} of {cr['n']} met it.",
                f"- GNN's probability of success: {c['p_without_history']:.2f} without history, "
                f"{c['p_with_history']:.2f} with it. The trial {verdict}.",
                ""]
    return "\n".join(out)


def run(bundle: TaskBundle, preds_root: str, out_dir: str, **kw) -> List[Dict]:
    cases = find(bundle, preds_root, **kw)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps(cases, indent=2))
    md = to_markdown(cases)
    (out / "cases.md").write_text(md)
    print(md)
    return cases
