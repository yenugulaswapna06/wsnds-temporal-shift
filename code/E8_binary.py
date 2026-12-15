#!/usr/bin/env python3
"""
E8_binary.py — decompose the temporal transfer gap into DETECTION failure and
IDENTIFICATION failure.

E7 established that Blackhole recall collapses under temporal evaluation
(0.9886 -> 0.6039) almost entirely by reclassification into Grayhole (+0.3840),
with near-zero leakage into Normal (+0.0007). If the transfer gap is taxonomic
rather than a detection failure, then collapsing the problem to attack-vs-normal
should largely close it.

This script computes, from ONE set of fits per protocol/seed:
  (a) multiclass macro-F1 over COMMON_CLASSES        -- the Paper 1 headline
  (b) binary macro-F1, attack vs normal              -- detection only
  (c) Blackhole-vs-Grayhole discrimination, restricted to those two classes
  (d) per-class attack-flagged rate (1 - leakage into Normal)

and tests whether the binary gap is smaller than the multiclass gap.

Predictions are cached to <out>/e8_preds/ so later analyses need not refit.

    from E8_binary import run
    run()                    # RF-balanced, 30 fits, ~15 min
    run(all_models=True)     # all six, 180 fits, ~1 h
"""

import os, numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score

from wsnds_paper1_v3 import (load_data, feature_matrix, make_models, fit_predict,
                             split_random, split_node_disjoint, split_temporal,
                             paired_test, holm, wilcoxon_floor,
                             COMMON_CLASSES, CLASS_NAMES, DEFAULT_CSV, DEFAULT_OUT)

SPLITTERS = {"random": split_random,
             "node-disjoint": split_node_disjoint,
             "temporal": split_temporal}
BLACKHOLE, GRAYHOLE, NORMAL = 1, 3, 0


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10, sample=None,
        all_models=False, cache_preds=True):
    if not os.path.exists(csv):
        raise RuntimeError(f"CSV not found: {csv}")
    os.makedirs(out, exist_ok=True)
    pdir = f"{out}/e8_preds"
    if cache_preds:
        os.makedirs(pdir, exist_ok=True)

    df = load_data(csv, sample=sample)
    X = feature_matrix(df).values
    y = df["label"].values
    seeds = list(range(seeds))

    rows = []
    for proto, splitter in SPLITTERS.items():
        for seed in seeds:
            tr, te = splitter(df, seed)
            models = make_models(seed)
            if not all_models:
                models = {"RF-balanced": models["RF-balanced"]}
            for name, mdl in models.items():
                yp = fit_predict(name, mdl, X[tr], y[tr], X[te])
                yt = y[te]

                if cache_preds:
                    np.savez_compressed(
                        f"{pdir}/{proto.replace('-','_')}_{name}_s{seed}.npz",
                        y_true=yt.astype(np.int8), y_pred=yp.astype(np.int8))

                keep = np.isin(yt, COMMON_CLASSES)
                yt_k, yp_k = yt[keep], yp[keep]

                # (a) multiclass
                mc = f1_score(yt_k, yp_k, labels=COMMON_CLASSES,
                              average="macro", zero_division=0)

                # (b) binary: attack vs normal
                bt = (yt_k != NORMAL).astype(int)
                bp = (yp_k != NORMAL).astype(int)
                bin_macro = f1_score(bt, bp, average="macro", zero_division=0)
                atk_recall = recall_score(bt, bp, pos_label=1, zero_division=0)

                # (c) Blackhole vs Grayhole only, among records the model
                #     assigned to one of the two
                m2 = np.isin(yt_k, [BLACKHOLE, GRAYHOLE]) & \
                     np.isin(yp_k, [BLACKHOLE, GRAYHOLE])
                bh_gh = (f1_score(yt_k[m2], yp_k[m2], labels=[BLACKHOLE, GRAYHOLE],
                                  average="macro", zero_division=0)
                         if m2.sum() else np.nan)

                rec = {"protocol": proto, "seed": seed, "model": name,
                       "multiclass_macro_f1": mc, "binary_macro_f1": bin_macro,
                       "attack_recall": atk_recall, "bh_vs_gh_macro_f1": bh_gh}

                # (d) per-class attack-flagged rate
                for c in COMMON_CLASSES:
                    if c == NORMAL:
                        continue
                    m = yt_k == c
                    rec[f"flagged_{CLASS_NAMES[c]}"] = (
                        float((yp_k[m] != NORMAL).mean()) if m.sum() else np.nan)

                rows.append(rec)
                print(f"[E8] {proto:<13s} seed={seed:<2d} {name:<16s} "
                      f"mc={mc:.4f} bin={bin_macro:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e8_raw.csv", index=False)

    summ = (res.groupby(["model", "protocol"])
               [["multiclass_macro_f1", "binary_macro_f1", "attack_recall",
                 "bh_vs_gh_macro_f1"]].mean().round(4))
    summ.to_csv(f"{out}/e8_summary.csv")
    print("\n[E8] means by model and protocol:")
    print(summ.to_string())

    flag_cols = [c for c in res.columns if c.startswith("flagged_")]
    fl = res.groupby("protocol")[flag_cols].mean().round(4)
    fl.to_csv(f"{out}/e8_attack_flagged_rate.csv")
    print("\n[E8] attack-flagged rate (1 - leakage into Normal) — "
          "detection irrespective of type:")
    print(fl.to_string())

    # ---- the decomposition ----
    print("\n[E8] TRANSFER GAP DECOMPOSITION (random - temporal):")
    recs = []
    for name in sorted(res.model.unique()):
        s = res[res.model == name]
        r = s[s.protocol == "random"].set_index("seed").sort_index()
        t = s[s.protocol == "temporal"].set_index("seed").sort_index()
        i = r.index.intersection(t.index)
        g_mc = (r.loc[i, "multiclass_macro_f1"] - t.loc[i, "multiclass_macro_f1"]).values
        g_bin = (r.loc[i, "binary_macro_f1"] - t.loc[i, "binary_macro_f1"]).values

        tst = paired_test(g_mc, g_bin)
        closed = 100 * (1 - g_bin.mean() / g_mc.mean()) if g_mc.mean() else np.nan
        recs.append({"model": name,
                     "gap_multiclass": g_mc.mean(), "gap_binary": g_bin.mean(),
                     "pct_of_gap_that_is_taxonomic": closed,
                     "n": tst["n"], "n_positive": tst["n_positive"],
                     "p": tst["p"], "at_floor": tst["at_floor"]})
    dec = pd.DataFrame(recs)
    dec["p_holm"] = holm(dec["p"])
    dec = dec.round(4)
    dec.to_csv(f"{out}/e8_gap_decomposition.csv", index=False)
    print(dec.to_string(index=False))
    print(f"\n[E8] signed-rank floor at n={len(seeds)} is "
          f"{wilcoxon_floor(len(seeds)):.2e}. A p at the floor means every seed "
          f"showed the binary gap to be smaller, not that the effect is large.")

    m = dec["pct_of_gap_that_is_taxonomic"].mean()
    print(f"\n[E8] VERDICT: {m:.1f}% of the multiclass transfer gap disappears when "
          f"the task is reduced to attack-vs-normal.")
    if m > 60:
        print("     -> The gap is predominantly a failure of attack IDENTIFICATION, "
              "not of DETECTION. Lead Paper 1 with this decomposition; the aggregate "
              "macro-F1 gap understates what is actually happening.")
    elif m > 30:
        print("     -> The gap is mixed. Report both components; neither framing alone "
              "is accurate.")
    else:
        print("     -> The gap survives binarisation, so it is a genuine detection "
              "failure. The Blackhole/Grayhole confusion in E7 is then a secondary "
              "effect and must not be presented as the main mechanism.")

    print(f"\nDone. Outputs in {out}"
          + (f"; predictions cached in {pdir}" if cache_preds else ""))
    return res, dec


if __name__ == "__main__":
    run()
