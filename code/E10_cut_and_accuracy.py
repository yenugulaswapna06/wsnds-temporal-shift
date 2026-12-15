#!/usr/bin/env python3
"""
E10_cut_and_accuracy.py — closes the last two open items in Paper 1.

PART A (instant, no refitting)
    Overall accuracy under each protocol for the balanced random forest,
    read from the predictions cached by E8_binary in <out>/e8_preds/.
    Fills the three [recompute] placeholders in Table 12, and reports the
    majority-class baseline beside each so the figures are interpretable.

PART B (~40 min on the full dataset)
    Re-runs the temporal cut-sensitivity experiment recording per-class
    recall as well as macro-F1, so the trend can be reported in a
    prevalence-invariant metric. Section 5.6 currently shows macro-F1
    rising from 0.8647 at the 0.60 cut to 0.9802 at 0.85 while attack
    prevalence rises from 0.173 to 0.300; macro-F1 incorporates precision
    and precision rises with prevalence, so the trend cannot presently be
    separated from a composition effect. Macro-recall is invariant to
    prevalence and settles it.

    Reads the verdict at the end: if the macro-recall trend tracks the
    macro-F1 trend, the drift account in Section 5.6 stands as written;
    if it is flat or weaker, the macro-F1 trend is substantially a
    prevalence effect and the text must say so.

    from E10_cut_and_accuracy import run
    run()                      # both parts
    run(part='A')              # accuracy only, seconds
    run(cuts=(0.60, 0.70, 0.75, 0.80, 0.85))
"""

import os, glob, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, accuracy_score

from wsnds_paper1_v3 import (load_data, feature_matrix, make_models, fit_predict,
                             split_temporal, COMMON_CLASSES, ALL_CLASSES,
                             CLASS_NAMES, DEFAULT_CSV, DEFAULT_OUT)

MODEL = "RF-balanced"


# ============================ PART A ========================================

def part_A(out):
    """Overall accuracy per protocol, from cached predictions. No refitting."""
    pdir = f"{out}/e8_preds"
    files = sorted(glob.glob(f"{pdir}/*.npz"))
    if not files:
        print("[A] no cached predictions in", pdir,
              "- run E8_binary.run() first; skipping Part A")
        return None

    rows = []
    for f in files:
        m = re.match(r"(.+)_(.+)_s(\d+)\.npz", os.path.basename(f))
        proto = m.group(1).replace("_", "-")
        seed = int(m.group(3))
        d = np.load(f)
        yt, yp = d["y_true"].astype(int), d["y_pred"].astype(int)

        # all classes present in that partition (Flooding included where present)
        acc_all = accuracy_score(yt, yp)
        maj_all = pd.Series(yt).value_counts(normalize=True).max()

        # restricted to the four common classes, matching the macro-F1 reported
        k = np.isin(yt, COMMON_CLASSES)
        acc_cc = accuracy_score(yt[k], yp[k])
        maj_cc = pd.Series(yt[k]).value_counts(normalize=True).max()

        rows.append({"protocol": proto, "seed": seed,
                     "accuracy_all_classes": acc_all, "majority_baseline_all": maj_all,
                     "accuracy_common_classes": acc_cc, "majority_baseline_common": maj_cc,
                     "n_test": len(yt)})

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e10_accuracy_raw.csv", index=False)
    summ = (res.groupby("protocol")
               [["accuracy_all_classes", "majority_baseline_all",
                 "accuracy_common_classes", "majority_baseline_common"]]
               .agg(["mean", "std"]).round(4))
    summ.to_csv(f"{out}/e10_accuracy_summary.csv")
    print("\n[A] Overall accuracy by protocol, balanced random forest "
          f"({res.seed.nunique()} seeds):")
    print(summ.to_string())
    print("\n[A] For Table 12, use the common-class column, which matches the "
          "macro-F1 already reported. Quote the majority baseline beside it: "
          "accuracy is not comparable across protocols because the baseline differs.")
    return res


# ============================ PART B ========================================

def part_B(out, df, seeds, cuts):
    """Cut sensitivity in macro-F1 AND macro-recall, with composition."""
    X = feature_matrix(df).values
    y = df["label"].values

    rows, per_class = [], []
    for cut in cuts:
        tr, te = split_temporal(df, cut=cut)
        yte = y[te]
        prevalence = float(np.isin(yte, [c for c in COMMON_CLASSES if c != 0]).sum()
                           / max(np.isin(yte, COMMON_CLASSES).sum(), 1))
        normal_share = float((yte[np.isin(yte, COMMON_CLASSES)] == 0).mean())

        for seed in seeds:
            yp = fit_predict(MODEL, make_models(seed)[MODEL], X[tr], y[tr], X[te])

            mf1 = f1_score(yte, yp, labels=COMMON_CLASSES, average="macro",
                           zero_division=0)
            mrec = recall_score(yte, yp, labels=COMMON_CLASSES, average="macro",
                                zero_division=0)
            rows.append({"cut": cut, "seed": seed, "macro_f1": mf1,
                         "macro_recall": mrec, "attack_prevalence": prevalence,
                         "normal_share": normal_share, "n_test": len(te)})

            rec = recall_score(yte, yp, labels=COMMON_CLASSES, average=None,
                               zero_division=0)
            for c, v in zip(COMMON_CLASSES, rec):
                per_class.append({"cut": cut, "seed": seed, "class": c,
                                  "class_name": CLASS_NAMES[c], "recall": v})
            print(f"[B] cut={cut} seed={seed:<2d} macroF1={mf1:.4f} "
                  f"macroRecall={mrec:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e10_cut_raw.csv", index=False)
    pc = pd.DataFrame(per_class)
    pc.to_csv(f"{out}/e10_cut_per_class_raw.csv", index=False)

    summ = (res.groupby("cut")
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    macro_recall_mean=("macro_recall", "mean"),
                    macro_recall_std=("macro_recall", "std"),
                    attack_prevalence=("attack_prevalence", "first"),
                    normal_share=("normal_share", "first"),
                    n_test=("n_test", "first"))
               .round(4).reset_index())
    summ.to_csv(f"{out}/e10_cut_summary.csv", index=False)
    print("\n[B] Cut sensitivity, macro-F1 and macro-recall:")
    print(summ.to_string(index=False))

    pcs = pc.pivot_table(index="cut", columns="class_name", values="recall").round(4)
    pcs.to_csv(f"{out}/e10_cut_per_class_summary.csv")
    print("\n[B] Per-class recall by cut:")
    print(pcs.to_string())

    # ---- verdict ----
    lo, hi = summ.cut.min(), summ.cut.max()
    g = summ.set_index("cut")
    d_f1 = float(g.loc[hi, "macro_f1_mean"] - g.loc[lo, "macro_f1_mean"])
    d_rec = float(g.loc[hi, "macro_recall_mean"] - g.loc[lo, "macro_recall_mean"])
    d_prev = float(g.loc[hi, "attack_prevalence"] - g.loc[lo, "attack_prevalence"])
    print(f"\n[B] VERDICT  ({lo} -> {hi})")
    print(f"     macro-F1 rises      {d_f1:+.4f}")
    print(f"     macro-recall rises  {d_rec:+.4f}   (prevalence-invariant)")
    print(f"     attack prevalence   {d_prev:+.4f}")
    if d_f1 == 0:
        print("     -> no macro-F1 trend to explain.")
    else:
        ratio = d_rec / d_f1
        print(f"     macro-recall retains {100*ratio:.0f}% of the macro-F1 trend")
        if ratio > 0.7:
            print("     -> The trend survives in a prevalence-invariant metric. "
                  "Section 5.6 stands as written: a later cut genuinely shrinks the "
                  "train-test distance. Report both metrics in Table 10 and delete "
                  "the caution paragraph.")
        elif ratio > 0.3:
            print("     -> The trend is partly real and partly a prevalence effect. "
                  "Report both metrics in Table 10 and state that roughly "
                  f"{100*ratio:.0f}% of the macro-F1 movement survives a "
                  "prevalence-invariant metric.")
        else:
            print("     -> The macro-F1 trend is substantially a prevalence artifact. "
                  "Rewrite Section 5.6 around macro-recall, and state plainly that "
                  "the apparent improvement with a later cut is mostly the rising "
                  "attack share of the test partition, not reduced distribution shift.")
    return res, summ


# ============================ main ==========================================

def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10, sample=None,
        cuts=(0.60, 0.75, 0.85), part="AB"):
    if not os.path.exists(csv) and "B" in part:
        raise RuntimeError(f"CSV not found: {csv}")
    os.makedirs(out, exist_ok=True)

    if "A" in part:
        part_A(out)

    if "B" in part:
        df = load_data(csv, sample=sample)
        part_B(out, df, list(range(seeds)), tuple(cuts))

    print(f"\nDone. Outputs in {out}")


if __name__ == "__main__":
    run()
