#!/usr/bin/env python3
"""
E9_prevalence_check.py — verify that the near-zero binary transfer gap found in
E8 is not an artifact of differing attack prevalence between the random and
temporal test partitions.

E8 reported binary macro-F1 of 0.9903 (random) against 0.9926 (temporal), a gap
of -0.0023, while attack RECALL moved the other way (0.9811 -> 0.9777). The gain
is therefore coming from precision, and precision depends on class prevalence.
Since the two test partitions do not have the same attack mix, binary macro-F1
alone cannot distinguish "detection is unaffected" from "detection is unaffected
because the temporal partition is easier".

Balanced accuracy -- the unweighted mean of Normal recall and attack recall --
is invariant to prevalence and settles it.

Reads the cached predictions from E8. No refitting; runs in seconds.

    from E9_prevalence_check import run
    run()
"""

import os, glob, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, matthews_corrcoef

from wsnds_paper1_v3 import (paired_test, wilcoxon_floor,
                             COMMON_CLASSES, CLASS_NAMES, DEFAULT_OUT)

NORMAL = 0


def run(out=DEFAULT_OUT):
    pdir = f"{out}/e8_preds"
    files = sorted(glob.glob(f"{pdir}/*.npz"))
    if not files:
        raise RuntimeError(
            f"no cached predictions in {pdir}. Run E8_binary.run() first "
            f"with cache_preds=True (the default).")
    print(f"[E9] {len(files)} cached prediction files")

    rows = []
    for f in files:
        m = re.match(r"(.+)_(.+)_s(\d+)\.npz", os.path.basename(f))
        proto, model, seed = m.group(1).replace("_", "-"), m.group(2), int(m.group(3))
        d = np.load(f)
        yt, yp = d["y_true"].astype(int), d["y_pred"].astype(int)

        keep = np.isin(yt, COMMON_CLASSES)
        yt, yp = yt[keep], yp[keep]

        bt = (yt != NORMAL).astype(int)
        bp = (yp != NORMAL).astype(int)

        rec_norm = recall_score(bt, bp, pos_label=0, zero_division=0)
        rec_atk = recall_score(bt, bp, pos_label=1, zero_division=0)

        rows.append({
            "protocol": proto, "model": model, "seed": seed,
            "attack_prevalence": float(bt.mean()),
            "n_test": int(len(bt)),
            "binary_macro_f1": f1_score(bt, bp, average="macro", zero_division=0),
            "balanced_accuracy": 0.5 * (rec_norm + rec_atk),
            "normal_recall": rec_norm,
            "attack_recall": rec_atk,
            "attack_precision": (bp[bt == 1].sum() / max(bp.sum(), 1)),
            "mcc": matthews_corrcoef(bt, bp) if len(np.unique(bt)) > 1 else np.nan,
        })

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e9_prevalence_check_raw.csv", index=False)

    summ = (res.groupby(["model", "protocol"])
               [["attack_prevalence", "binary_macro_f1", "balanced_accuracy",
                 "normal_recall", "attack_recall", "attack_precision", "mcc"]]
               .mean().round(4))
    summ.to_csv(f"{out}/e9_prevalence_check_summary.csv")
    print("\n[E9] binary metrics by protocol:")
    print(summ.to_string())

    prev = res.groupby("protocol")["attack_prevalence"].mean()
    print("\n[E9] attack prevalence in the test partition:")
    for k, v in prev.items():
        print(f"     {k:<14s} {v:.4f}")
    if "random" in prev and "temporal" in prev:
        print(f"     difference (temporal - random): {prev['temporal']-prev['random']:+.4f}")
        print("     If this is large, binary macro-F1 and precision are not "
              "comparable across protocols; balanced accuracy and MCC are.")

    print("\n[E9] TRANSFER GAP (random - temporal) UNDER EACH METRIC:")
    recs = []
    for model in sorted(res.model.unique()):
        s = res[res.model == model]
        r = s[s.protocol == "random"].set_index("seed").sort_index()
        t = s[s.protocol == "temporal"].set_index("seed").sort_index()
        i = r.index.intersection(t.index)
        if len(i) < 6:
            print(f"     {model}: only {len(i)} paired seeds, test skipped")
            continue
        for metric in ["binary_macro_f1", "balanced_accuracy", "mcc",
                       "attack_recall"]:
            tst = paired_test(r.loc[i, metric].values, t.loc[i, metric].values)
            recs.append({"model": model, "metric": metric,
                         "random": r.loc[i, metric].mean(),
                         "temporal": t.loc[i, metric].mean(),
                         "gap": tst["mean_diff"], "n": tst["n"],
                         "n_positive": tst["n_positive"], "p": tst["p"],
                         "at_floor": tst["at_floor"]})
    gaps = pd.DataFrame(recs).round(4)
    gaps.to_csv(f"{out}/e9_gap_by_metric.csv", index=False)
    print(gaps.to_string(index=False))
    n = res.groupby(["model", "protocol"]).size().min()
    print(f"\n[E9] signed-rank floor at n={n} is {wilcoxon_floor(int(n)):.2e}.")

    ba = gaps[gaps.metric == "balanced_accuracy"]
    if len(ba):
        g = ba["gap"].mean()
        print(f"\n[E9] VERDICT: balanced-accuracy transfer gap = {g:+.4f}")
        if abs(g) < 0.01:
            print("     -> Detection is essentially unaffected by temporal shift under "
                  "a prevalence-independent metric. The E8 result is not an artifact "
                  "of the differing attack mix. Report balanced accuracy alongside "
                  "binary macro-F1 so a reviewer can see the check was done.")
        elif g > 0:
            print("     -> A real detection gap appears once prevalence is controlled. "
                  "The near-zero binary macro-F1 gap in E8 WAS partly a composition "
                  "effect. Report balanced accuracy as primary and temper the "
                  "'detection is preserved' claim accordingly.")
        else:
            print("     -> Detection is genuinely better under temporal partitioning "
                  "even after controlling prevalence. Investigate before claiming it: "
                  "check whether the late-round partition is dominated by easier "
                  "high-intensity attack instances.")

    print(f"\nDone. Outputs in {out}")
    return res, gaps


if __name__ == "__main__":
    run()
