"""Diagnose the bimodal seed behaviour of the balanced random forest.

Two anomalies have been observed, both in RF-balanced, both seed-dependent:

  A. Cut sensitivity at the 60th percentile (E10 Part B). Eight seeds give
     macro-F1 0.8912 (sd 0.0011), two give 0.7589 (sd 0.0024). Per-class recall
     shows the collapse is Blackhole-only: 0.8768 against 0.3555, with Grayhole,
     Normal and Scheduling identical to three decimal places.

  B. The Time ablation (Section 5.5). The transfer gap shifts by a mean of
     +0.0208 against a median of -0.0084, because six seeds move by about -0.010
     and four by about +0.066.

Whether these are one phenomenon or two is unknown. Per-class recall alone cannot
answer it, because Blackhole records misclassified as Grayhole reduce Grayhole's
precision while leaving its recall untouched. This script records precision as
well as recall, and the full destination of every true Blackhole record.

Writes to <out>/:
    e11_cut060_per_seed.csv        per-class precision/recall, cut 0.60, per seed
    e11_cut060_blackhole_flow.csv  where true Blackhole records are predicted
    e11_time_temporal_per_seed.csv per-class precision/recall, temporal cut 0.75,
                                   with and without Time, per seed
    e11_time_blackhole_flow.csv    the same destinations for the ablation

Runtime: CPU, standard RAM. No GPU - these are tree ensembles on a 374,661 x 15
matrix and a GPU would sit idle. Thirty random-forest fits, so allow roughly
20-40 minutes on a standard Colab CPU runtime.

Usage:
    python E11_bimodality.py --csv /path/to/WSN-DS_full_374661.csv --out ./results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wsnds_paper1_v3 import (  # noqa: E402
    CLASS_NAMES, COMMON_CLASSES, DEFAULT_CSV, DEFAULT_OUT,
    feature_matrix, load_data, make_models, split_temporal,
)

BH = 1  # Blackhole, in this encoding


def fit_one(df, seed, cut, include_time):
    """Fit RF-balanced on one temporal split. Returns (y_true, y_pred)."""
    tr, te = split_temporal(df, cut=cut)
    X = feature_matrix(df, include_time=include_time).values
    y = df["label"].values
    model = make_models(seed)["RF-balanced"]
    model.fit(X[tr], y[tr])
    return y[te], model.predict(X[te])


def per_class(yte, yp):
    """Precision and recall for every common class, by name."""
    prec = precision_score(yte, yp, labels=COMMON_CLASSES, average=None,
                           zero_division=0)
    rec = recall_score(yte, yp, labels=COMMON_CLASSES, average=None,
                       zero_division=0)
    out = {}
    for c, p, r in zip(COMMON_CLASSES, prec, rec):
        out[f"precision_{CLASS_NAMES[c]}"] = float(p)
        out[f"recall_{CLASS_NAMES[c]}"] = float(r)
    return out


def blackhole_flow(yte, yp):
    """Row-normalised destination of every true Blackhole record."""
    classes = sorted(CLASS_NAMES)
    cm = confusion_matrix(yte, yp, labels=classes)
    row = cm[classes.index(BH)].astype(float)
    total = row.sum()
    if total == 0:
        return {f"to_{CLASS_NAMES[c]}": np.nan for c in classes}, 0
    return ({f"to_{CLASS_NAMES[c]}": float(v / total)
             for c, v in zip(classes, row)}, int(total))


def section(df, seeds, cut, include_time, label):
    rows, flows = [], []
    for seed in seeds:
        yte, yp = fit_one(df, seed, cut, include_time)
        pc = per_class(yte, yp)
        fl, n_bh = blackhole_flow(yte, yp)
        base = dict(seed=seed, cut=cut, include_time=include_time)
        rows.append({**base, **pc})
        flows.append({**base, "n_true_blackhole": n_bh, **fl})
        print(f"  {label} seed {seed}: "
              f"BH recall {pc['recall_Blackhole']:.4f}  "
              f"BH precision {pc['precision_Blackhole']:.4f}  "
              f"GH precision {pc['precision_Grayhole']:.4f}")
    return pd.DataFrame(rows), pd.DataFrame(flows)


def report_modes(d, col, label):
    """Split a column into modes by the largest gap between sorted values."""
    v = np.sort(d[col].values)
    gaps = np.diff(v)
    if len(gaps) == 0:
        return
    i = int(np.argmax(gaps))
    if gaps[i] < 5 * np.median(np.abs(np.diff(v))) or gaps[i] < 0.02:
        print(f"  {label}: no clear split (largest gap {gaps[i]:.4f})")
        return
    lo, hi = v[:i + 1], v[i + 1:]
    print(f"  {label}: two modes, {len(lo)} seeds at {lo.mean():.4f} "
          f"and {len(hi)} at {hi.mean():.4f}, separated by {gaps[i]:.4f}")


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10):
    if isinstance(seeds, int):
        seeds = list(range(seeds))
    os.makedirs(out, exist_ok=True)
    df = load_data(csv)

    print("\n[A] Cut 0.60, RF-balanced, Time excluded")
    a_pc, a_fl = section(df, seeds, 0.60, False, "cut0.60")
    a_pc.to_csv(f"{out}/e11_cut060_per_seed.csv", index=False)
    a_fl.to_csv(f"{out}/e11_cut060_blackhole_flow.csv", index=False)

    print("\n[B] Temporal cut 0.75, RF-balanced, Time excluded then included")
    parts_pc, parts_fl = [], []
    for inc in (False, True):
        pc, fl = section(df, seeds, 0.75, inc, f"time={inc}")
        parts_pc.append(pc)
        parts_fl.append(fl)
    b_pc = pd.concat(parts_pc, ignore_index=True)
    b_fl = pd.concat(parts_fl, ignore_index=True)
    b_pc.to_csv(f"{out}/e11_time_temporal_per_seed.csv", index=False)
    b_fl.to_csv(f"{out}/e11_time_blackhole_flow.csv", index=False)

    # ------------------------------------------------------------- verdict
    print("\n" + "=" * 70)
    print("MODE STRUCTURE")
    print("=" * 70)
    report_modes(a_pc, "recall_Blackhole", "cut 0.60, Blackhole recall")
    for inc in (False, True):
        report_modes(b_pc[b_pc.include_time == inc], "recall_Blackhole",
                     f"cut 0.75 Time={inc}, Blackhole recall")

    print("\nWHERE THE BLACKHOLE RECORDS GO")
    lo = a_pc.nsmallest(2, "recall_Blackhole").seed.tolist()
    f = a_fl.set_index("seed")
    cols = [c for c in f.columns if c.startswith("to_")]
    print(f"  cut 0.60, the two lowest seeds {lo}:")
    print("   ", f.loc[lo, cols].mean().round(4).to_dict())
    print(f"  cut 0.60, the remaining seeds:")
    print("   ", f.drop(lo)[cols].mean().round(4).to_dict())

    print("\nREAD THIS AS FOLLOWS")
    print("  If the lost Blackhole records land on Grayhole, the collapse is the")
    print("  same convergence mechanism Section 5.6 describes, and Grayhole")
    print("  precision will fall in those seeds while its recall does not.")
    print("  If they land on Normal, it is a detection failure, not an")
    print("  attribution failure, and Section 5.2 would need qualifying.")
    print("  If the cut 0.75 ablation shows the same two-mode structure, the")
    print("  two anomalies are one phenomenon and Section 5.5 can say so.")
    print(f"\nwritten to {out}/e11_*.csv")
    return a_pc, b_pc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--seeds", type=int, default=10)
    a, _ = p.parse_known_args()
    run(csv=a.csv, out=a.out, seeds=a.seeds)


if __name__ == "__main__":
    main()
