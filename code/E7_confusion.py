#!/usr/bin/env python3
"""
E7_confusion.py — diagnose the Blackhole recall collapse under temporal
evaluation revealed by Table 5.

Table 5 shows Blackhole recall 0.955 -> 0.646 while Grayhole rises 0.870 -> 0.901.
That pattern is consistent with Blackhole being RECLASSIFIED as Grayhole rather
than missed. This script tests that directly: it reports the full confusion
matrix per protocol, per-class precision/recall/F1, and the specific
Blackhole->Grayhole misclassification rate.

Only RF-balanced is refitted (20 fits, ~10 min on the full dataset).

    from E7_confusion import run
    run()
"""

import os, numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from wsnds_paper1_v3 import (load_data, feature_matrix, make_models, fit_predict,
                             split_random, split_node_disjoint, split_temporal,
                             COMMON_CLASSES, CLASS_NAMES, DEFAULT_CSV, DEFAULT_OUT)

SPLITTERS = {"random": split_random,
             "node-disjoint": split_node_disjoint,
             "temporal": split_temporal}
MODEL = "RF-balanced"


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10, sample=None):
    if not os.path.exists(csv):
        raise RuntimeError(f"CSV not found: {csv}")
    os.makedirs(out, exist_ok=True)

    df = load_data(csv, sample=sample)
    X = feature_matrix(df).values
    y = df["label"].values
    seeds = list(range(seeds))

    cms, prf, flows = {}, [], []
    for proto, splitter in SPLITTERS.items():
        acc = np.zeros((len(COMMON_CLASSES), len(COMMON_CLASSES)), float)
        for seed in seeds:
            tr, te = splitter(df, seed)
            yp = fit_predict(MODEL, make_models(seed)[MODEL], X[tr], y[tr], X[te])

            keep = np.isin(y[te], COMMON_CLASSES)
            yt_k, yp_k = y[te][keep], yp[keep]

            cm = confusion_matrix(yt_k, yp_k, labels=COMMON_CLASSES)
            acc += cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

            p, r, f, _ = precision_recall_fscore_support(
                yt_k, yp_k, labels=COMMON_CLASSES, zero_division=0)
            for i, c in enumerate(COMMON_CLASSES):
                prf.append({"protocol": proto, "seed": seed, "class": c,
                            "class_name": CLASS_NAMES[c],
                            "precision": p[i], "recall": r[i], "f1": f[i]})
            print(f"[E7] {proto:<13s} seed={seed:<2d} done")

        cms[proto] = acc / len(seeds)

        # where does each true class actually go?
        for i, ct in enumerate(COMMON_CLASSES):
            for j, cp in enumerate(COMMON_CLASSES):
                if i == j:
                    continue
                flows.append({"protocol": proto,
                              "true": CLASS_NAMES[ct], "predicted": CLASS_NAMES[cp],
                              "rate": cms[proto][i, j]})

    names = [CLASS_NAMES[c] for c in COMMON_CLASSES]
    for proto, cm in cms.items():
        t = pd.DataFrame(cm, index=names, columns=names).round(4)
        t.to_csv(f"{out}/e7_confusion_{proto.replace('-','_')}.csv")
        print(f"\n[E7] row-normalised confusion matrix — {proto} "
              f"(rows = true, cols = predicted):")
        print(t.to_string())

    fl = pd.DataFrame(flows)
    fl.to_csv(f"{out}/e7_misclassification_flows.csv", index=False)
    piv = fl.pivot_table(index=["true", "predicted"], columns="protocol",
                         values="rate")
    if "random" in piv.columns and "temporal" in piv.columns:
        piv["shift"] = piv["temporal"] - piv["random"]
        piv = piv.sort_values("shift", ascending=False)
    piv.to_csv(f"{out}/e7_flow_shift.csv")
    print("\n[E7] misclassification flows, largest temporal increase first:")
    print(piv.round(4).to_string())

    prf = pd.DataFrame(prf)
    prf.to_csv(f"{out}/e7_prf_raw.csv", index=False)
    summ = (prf.groupby(["class_name", "protocol"])[["precision", "recall", "f1"]]
               .mean().round(4))
    summ.to_csv(f"{out}/e7_per_class_prf.csv")
    print("\n[E7] per-class precision / recall / F1 by protocol:")
    print(summ.to_string())

    # the specific hypothesis
    try:
        bg_r = cms["random"][COMMON_CLASSES.index(1), COMMON_CLASSES.index(3)]
        bg_t = cms["temporal"][COMMON_CLASSES.index(1), COMMON_CLASSES.index(3)]
        bn_r = cms["random"][COMMON_CLASSES.index(1), COMMON_CLASSES.index(0)]
        bn_t = cms["temporal"][COMMON_CLASSES.index(1), COMMON_CLASSES.index(0)]
        print("\n[E7] VERDICT — where does the lost Blackhole recall go?")
        print(f"     Blackhole predicted as Grayhole: {bg_r:.4f} -> {bg_t:.4f} "
              f"({bg_t-bg_r:+.4f})")
        print(f"     Blackhole predicted as Normal:   {bn_r:.4f} -> {bn_t:.4f} "
              f"({bn_t-bn_r:+.4f})")
        if (bg_t - bg_r) > (bn_t - bn_r):
            print("     -> Reclassification into Grayhole dominates. The attack is "
                  "detected but mislabelled; the two attack profiles converge as the "
                  "network depletes. Report as a class-confusion result.")
        else:
            print("     -> Leakage into Normal dominates. The attack becomes invisible, "
                  "not confused. This is a detection-failure result and is the more "
                  "serious of the two for a deployed IDS.")
    except Exception as e:
        print(f"[E7] verdict skipped: {e}")

    print(f"\nDone. Outputs in {out}")
    return cms, prf


if __name__ == "__main__":
    run()
