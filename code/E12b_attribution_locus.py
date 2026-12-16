#!/usr/bin/env python3
"""
E12b_attribution_locus.py — where the Blackhole-to-Grayhole misattribution
actually happens.

E12 tested the mechanism proposed in Section 5.7 and did not support it. Among
cluster heads carrying traffic, the forwarding ratio separates Blackhole from
Grayhole almost perfectly in both periods (KS 0.9914 early, 0.9943 late), so the
two behaviours do not converge as the network depletes. The discriminating
signal is still present when the classifier fails to use it.

E12 also showed that most attack records carry no forwarding observation at all:
only 6,794 of 24,645 Blackhole and Grayhole records are cluster heads with
DATA_R > 0. On the remaining 17,851 the node is not currently forwarding, so
nothing in the record distinguishes a total dropper from a partial one.

This script asks whether the misattribution is concentrated there. It needs no
refitting: it reads the predictions E8 cached and the partition indices
export_partitions.py wrote, and splits the errors by whether the record carried
a forwarding observation.

Reading it. If Blackhole-to-Grayhole errors are concentrated on silent records,
the failure is an absence of evidence rather than a convergence of behaviour,
and Section 5.7 should say so. If the errors fall on records that did carry a
forwarding observation, then the signal was available and unused, which points
at the representation instead: DATA_R and Data_Sent_To_BS are features but
their ratio is not, and median DATA_R per cluster head falls from 1064 to 620
between periods, so any split on an absolute packet count learned early is
mis-scaled late.

    from E12b_attribution_locus import run
    run()                       # minutes; no model fitting
"""

import os, glob, re
import numpy as np, pandas as pd

from wsnds_paper1_v3 import load_data, DEFAULT_CSV, DEFAULT_OUT

BLACKHOLE, GRAYHOLE = 1, 3
FNAME = re.compile(r"^(random|node_disjoint|temporal)_(.+)_s(\d+)\.npz$")


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, protocols=("temporal", "random")):
    df = load_data(csv)
    for c in ["Is_CH", "DATA_R", "Data_Sent_To_BS", "Time", "label"]:
        if c not in df.columns:
            raise RuntimeError(f"column missing: {c}")

    observable = ((df["Is_CH"] == 1) & (df["DATA_R"] > 0)).values
    label = df["label"].values
    print(f"[E12b] records carrying a forwarding observation: "
          f"{observable.sum():,} of {len(df):,}")

    pdir, qdir = f"{out}/e8_preds", f"{out}/partitions"
    for d in (pdir, qdir):
        if not os.path.isdir(d):
            raise RuntimeError(f"missing directory: {d}")

    rows = []
    for path in sorted(glob.glob(f"{pdir}/*.npz")):
        m = FNAME.match(os.path.basename(path))
        if not m:
            continue
        proto_raw, model, seed = m.group(1), m.group(2), int(m.group(3))
        proto = proto_raw.replace("_", "-")
        if proto not in protocols:
            continue

        part = f"{qdir}/{proto_raw}_s{seed}.npz"
        if not os.path.exists(part):
            print(f"[E12b] no partition file for {proto} seed {seed}, skipping")
            continue
        te = np.load(part)["test"]

        d = np.load(path)
        yt, yp = d["y_true"], d["y_pred"]
        if len(yt) != len(te):
            print(f"[E12b] length mismatch for {os.path.basename(path)}: "
                  f"{len(yt)} predictions vs {len(te)} test indices, skipping")
            continue
        if not np.array_equal(yt, label[te]):
            print(f"[E12b] cached y_true does not match the partition for "
                  f"{os.path.basename(path)}, skipping")
            continue

        obs_te = observable[te]
        for name, mask in [("observed", obs_te), ("silent", ~obs_te)]:
            bh = (yt == BLACKHOLE) & mask
            if bh.sum() == 0:
                continue
            rows.append({
                "protocol": proto, "model": model, "seed": seed, "subset": name,
                "n_blackhole": int(bh.sum()),
                "recall": float((yp[bh] == BLACKHOLE).mean()),
                "to_grayhole": float((yp[bh] == GRAYHOLE).mean()),
                "to_other": float((~np.isin(yp[bh], [BLACKHOLE, GRAYHOLE])).mean()),
            })

    if not rows:
        raise RuntimeError("nothing matched; check that e8_preds and partitions "
                           "were written by the same run")

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e12b_attribution_locus_raw.csv", index=False)

    summ = (res.groupby(["protocol", "subset", "model"])
               [["n_blackhole", "recall", "to_grayhole", "to_other"]]
               .mean().round(4))
    summ.to_csv(f"{out}/e12b_attribution_locus_summary.csv")
    print("\n[E12b] Blackhole records: recall and where the errors go,")
    print("       split by whether the record carried a forwarding observation:")
    print(summ.to_string())

    print("\n[E12b] averaged over models, temporal protocol:")
    t = res[res.protocol == "temporal"].groupby("subset")[
        ["n_blackhole", "recall", "to_grayhole"]].mean().round(4)
    print(t.to_string())
    if {"observed", "silent"} <= set(t.index):
        print(f"\n[E12b] Blackhole recall on records that carried a forwarding "
              f"observation: {t.loc['observed','recall']:.4f}")
        print(f"[E12b] Blackhole recall on records that did not: "
              f"{t.loc['silent','recall']:.4f}")
        print("[E12b] A large difference means the failure is an absence of "
              "evidence.\n       A small one means the evidence was present and "
              "went unused, and\n       Section 5.7 needs a different mechanism, "
              "not a softened one.")

    print(f"\nDone. Outputs in {out}")
    return res, summ


if __name__ == "__main__":
    run()
