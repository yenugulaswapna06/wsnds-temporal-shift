#!/usr/bin/env python3
"""
E8b_binary_balacc.py — per-model attack-vs-normal decomposition, computed from
the predictions E8 already cached. No refitting.

E8 reports the binary gap as macro-F1. Table 5 of the manuscript reports it as
balanced accuracy, which is prevalence-invariant and is the figure quoted in the
abstract. This script computes balanced accuracy and MCC for every cached
prediction file, so the per-model decomposition can be stated in the same metric
Table 5 uses.

    from E8b_binary_balacc import run
    run()                       # seconds; reads <out>/e8_preds/*.npz
"""

import os, re, glob
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

from wsnds_paper1_v3 import (paired_test, holm, wilcoxon_floor,
                             COMMON_CLASSES, DEFAULT_OUT)

NORMAL = 0
FNAME = re.compile(r"^(random|node_disjoint|temporal)_(.+)_s(\d+)\.npz$")


def run(out=DEFAULT_OUT):
    pdir = f"{out}/e8_preds"
    files = sorted(glob.glob(f"{pdir}/*.npz"))
    if not files:
        raise RuntimeError(f"no cached predictions in {pdir}; run E8_binary first")

    rows = []
    for path in files:
        m = FNAME.match(os.path.basename(path))
        if not m:
            print(f"[E8b] skipping unrecognised file: {os.path.basename(path)}")
            continue
        proto = m.group(1).replace("_", "-")
        model, seed = m.group(2), int(m.group(3))

        d = np.load(path)
        yt, yp = d["y_true"], d["y_pred"]
        keep = np.isin(yt, COMMON_CLASSES)
        yt, yp = yt[keep], yp[keep]

        bt = (yt != NORMAL).astype(int)
        bp = (yp != NORMAL).astype(int)
        rows.append({"protocol": proto, "model": model, "seed": seed,
                     "n_test": int(keep.sum()),
                     "binary_bal_acc": balanced_accuracy_score(bt, bp),
                     "binary_mcc": matthews_corrcoef(bt, bp)})

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e8b_binary_balacc_raw.csv", index=False)
    print(f"[E8b] read {len(res)} cached prediction files "
          f"({res.model.nunique()} models x {res.protocol.nunique()} protocols "
          f"x {res.seed.nunique()} seeds)")

    summ = (res.groupby(["model", "protocol"])[["binary_bal_acc", "binary_mcc"]]
               .agg(["mean", "std"]).round(4))
    summ.to_csv(f"{out}/e8b_binary_balacc_summary.csv")
    print("\n[E8b] binary balanced accuracy and MCC, by model and protocol:")
    print(summ.to_string())

    recs = []
    for name in sorted(res.model.unique()):
        s = res[res.model == name]
        r = s[s.protocol == "random"].set_index("seed").sort_index()
        t = s[s.protocol == "temporal"].set_index("seed").sort_index()
        i = r.index.intersection(t.index)
        if len(i) < 2:
            print(f"[E8b] {name}: only {len(i)} paired seeds, skipping test")
            continue
        g_ba = (r.loc[i, "binary_bal_acc"] - t.loc[i, "binary_bal_acc"]).values
        g_mc = (r.loc[i, "binary_mcc"] - t.loc[i, "binary_mcc"]).values
        tst = paired_test(g_ba, np.zeros_like(g_ba))
        recs.append({"model": name,
                     "random_bal_acc": r.loc[i, "binary_bal_acc"].mean(),
                     "temporal_bal_acc": t.loc[i, "binary_bal_acc"].mean(),
                     "gap_bal_acc": g_ba.mean(),
                     "gap_bal_acc_sd": g_ba.std(ddof=1),
                     "gap_mcc": g_mc.mean(),
                     "n": len(i),
                     "n_positive": int((g_ba > 0).sum()),
                     "p": tst["p"], "at_floor": tst["at_floor"]})

    dec = pd.DataFrame(recs)
    dec["p_holm"] = holm(dec["p"])
    dec.to_csv(f"{out}/e8b_binary_gap_by_model.csv", index=False)
    print("\n[E8b] ATTACK-VS-NORMAL GAP (random - temporal), balanced accuracy:")
    print(dec.round(4).to_string(index=False))
    print(f"\n[E8b] signed-rank floor at n={dec['n'].max()} is "
          f"{wilcoxon_floor(int(dec['n'].max())):.2e}.")
    print("[E8b] A positive gap means detection is worse under temporal "
          "evaluation; a negative gap means it is better.")
    print(f"[E8b] largest gap in either direction: "
          f"{dec['gap_bal_acc'].abs().max():.4f} "
          f"({dec.loc[dec['gap_bal_acc'].abs().idxmax(), 'model']})")
    return res, dec


if __name__ == "__main__":
    run()
