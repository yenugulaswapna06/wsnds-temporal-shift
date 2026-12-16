#!/usr/bin/env python3
"""
E13_prevalence_reweight.py — separate the label-prior shift from the feature
shift, answering reviewer question Q12.

Attack prevalence in the temporal test partition is about 2.7 times that of the
random partition. Prevalence-invariant metrics are reported throughout, but the
two shifts have not been separated experimentally: a reader can object that part
of the temporal penalty is a change in class proportions rather than a change in
what the classes look like.

This script removes the prior shift and leaves the feature shift in place. For
each model and seed it reweights the temporal test records so their class
proportions match those of that seed's random test partition, then recomputes
the metrics. Weights are per class, w_c = p_random(c) / p_temporal(c), applied
as sample weights; no record is discarded, so the result is not subject to the
sampling noise a subsample would add.

Reading it. Macro-recall is already invariant to class proportions, so its gap
should be unchanged by reweighting; that is the control, and a change in it
would indicate a bug rather than a finding. Macro-F1 and accuracy are not
invariant. If their gaps survive reweighting largely intact, the penalty is a
feature shift and the prior shift is incidental. If they collapse, much of the
reported penalty is prevalence.

    from E13_prevalence_reweight import run
    run()                       # seconds; reads <out>/e8_preds/*.npz
"""

import os, re, glob
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score, accuracy_score

from wsnds_paper1_v3 import (paired_test, holm, COMMON_CLASSES, CLASS_NAMES,
                             DEFAULT_OUT)

FNAME = re.compile(r"^(random|node_disjoint|temporal)_(.+)_s(\d+)\.npz$")


def load_preds(pdir):
    out = {}
    for path in sorted(glob.glob(f"{pdir}/*.npz")):
        m = FNAME.match(os.path.basename(path))
        if not m:
            continue
        proto = m.group(1).replace("_", "-")
        d = np.load(path)
        yt, yp = d["y_true"], d["y_pred"]
        keep = np.isin(yt, COMMON_CLASSES)
        out[(proto, m.group(2), int(m.group(3)))] = (yt[keep], yp[keep])
    return out


def metrics(yt, yp, w=None):
    return {
        "macro_f1": f1_score(yt, yp, labels=COMMON_CLASSES, average="macro",
                             sample_weight=w, zero_division=0),
        "macro_recall": recall_score(yt, yp, labels=COMMON_CLASSES, average="macro",
                                     sample_weight=w, zero_division=0),
        "accuracy": accuracy_score(yt, yp, sample_weight=w),
    }


def run(out=DEFAULT_OUT):
    pdir = f"{out}/e8_preds"
    preds = load_preds(pdir)
    if not preds:
        raise RuntimeError(f"no cached predictions in {pdir}; run E8_binary first")

    models = sorted({k[1] for k in preds})
    seeds = sorted({k[2] for k in preds})
    print(f"[E13] {len(models)} models x {len(seeds)} seeds")

    rows = []
    for model in models:
        for seed in seeds:
            if ("random", model, seed) not in preds or ("temporal", model, seed) not in preds:
                continue
            ytr, ypr = preds[("random", model, seed)]
            ytt, ypt = preds[("temporal", model, seed)]

            p_rand = np.array([(ytr == c).mean() for c in COMMON_CLASSES])
            p_temp = np.array([(ytt == c).mean() for c in COMMON_CLASSES])
            if (p_temp == 0).any():
                print(f"[E13] {model} seed {seed}: a common class is absent from the "
                      f"temporal test partition, skipping")
                continue
            ratio = p_rand / p_temp
            w = np.ones(len(ytt), dtype=float)
            for c, r in zip(COMMON_CLASSES, ratio):
                w[ytt == c] = r

            rec = {"model": model, "seed": seed}
            for k, v in metrics(ytr, ypr).items():
                rec[f"random_{k}"] = v
            for k, v in metrics(ytt, ypt).items():
                rec[f"temporal_{k}"] = v
            for k, v in metrics(ytt, ypt, w).items():
                rec[f"temporal_reweighted_{k}"] = v
            for c, r in zip(COMMON_CLASSES, ratio):
                rec[f"weight_{CLASS_NAMES[c]}"] = r
            rows.append(rec)

    res = pd.DataFrame(rows)
    if res.empty:
        raise RuntimeError("no model/seed pair had both a random and a temporal partition")
    res.to_csv(f"{out}/e13_prevalence_reweight_raw.csv", index=False)

    for k in ["macro_f1", "macro_recall", "accuracy"]:
        res[f"gap_{k}"] = res[f"random_{k}"] - res[f"temporal_{k}"]
        res[f"gap_{k}_reweighted"] = res[f"random_{k}"] - res[f"temporal_reweighted_{k}"]

    cols = [c for c in res.columns if c.startswith("gap_")]
    summ = res.groupby("model")[cols].mean().round(4)
    summ.to_csv(f"{out}/e13_prevalence_reweight_summary.csv")
    print("\n[E13] transfer gap before and after matching the random partition's "
          "class proportions:")
    print(summ.to_string())

    recs = []
    for model in sorted(res.model.unique()):
        s = res[res.model == model]
        for k in ["macro_f1", "accuracy"]:
            a = s[f"gap_{k}"].values
            b = s[f"gap_{k}_reweighted"].values
            t = paired_test(a, b)
            share = 100 * (1 - b.mean() / a.mean()) if abs(a.mean()) > 1e-9 else np.nan
            recs.append({"model": model, "metric": k,
                         "gap": a.mean(), "gap_reweighted": b.mean(),
                         "pct_of_gap_removed_by_matching_prevalence": share,
                         "n": t["n"], "p": t["p"], "at_floor": t["at_floor"]})
    dec = pd.DataFrame(recs)
    dec["p_holm"] = holm(dec["p"])
    dec.to_csv(f"{out}/e13_prevalence_tests.csv", index=False)
    print("\n[E13] how much of each gap the prior shift accounts for:")
    print(dec.round(4).to_string(index=False))

    ctrl = (res["gap_macro_recall"] - res["gap_macro_recall_reweighted"]).abs().max()
    print(f"\n[E13] control: macro-recall is prevalence-invariant, so reweighting "
          f"should not move its gap.\n      Largest change observed: {ctrl:.2e}. "
          f"Anything above about 1e-9 indicates a bug, not a finding.")
    print(f"\nDone. Outputs in {out}")
    return res, dec


if __name__ == "__main__":
    run()
