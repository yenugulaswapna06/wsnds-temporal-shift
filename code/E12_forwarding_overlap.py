#!/usr/bin/env python3
"""
E12_forwarding_overlap.py — direct test of the cluster-collapse mechanism
proposed in Section 5.7, answering reviewer question Q2.

Section 5.7 argues that Blackhole and Grayhole become hard to tell apart under
chronological evaluation because, as the network depletes, clusters shrink and
the forwarding behaviour that distinguishes a total dropper from a partial one
stops being observable. That argument is currently supported indirectly, by
feature drift and by the confusion matrix. This script tests it directly.

Observable. A cluster head receives DATA_R packets from its members and
forwards Data_Sent_To_BS of them to the base station. The forwarding ratio

    r = Data_Sent_To_BS / DATA_R

is 0 for an ideal Blackhole and strictly between 0 and 1 for an ideal Grayhole,
so r is the quantity on which the two classes are separable in principle. Only
cluster-head records with DATA_R > 0 carry the observation; every other record
is silent about forwarding and is excluded, with the excluded counts reported.

Test. Split records at the same Time quantile the temporal protocol uses, then
measure how far apart the Blackhole and Grayhole distributions of r are in each
period, using

  - the two-sample Kolmogorov-Smirnov statistic (1 = disjoint, 0 = identical),
  - the Bhattacharyya coefficient on a fixed binning (1 = identical, 0 = disjoint),
  - the share of Grayhole records at exactly r = 0, i.e. partial droppers that
    are indistinguishable from total droppers in that round.

If the mechanism holds, KS falls and the Bhattacharyya coefficient rises from
early to late, and the share of Grayhole records at r = 0 grows. If the two
distributions stay as far apart late as early, the mechanism is not supported
and Section 5.7 must be weakened.

    from E12_forwarding_overlap import run
    run()                       # minutes; no model fitting
"""

import os
import numpy as np, pandas as pd
from scipy.stats import ks_2samp

from wsnds_paper1_v3 import load_data, DEFAULT_CSV, DEFAULT_OUT

BLACKHOLE, GRAYHOLE = 1, 3
BINS = np.array([0.0, 1e-12, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9])


def bhattacharyya(a, b, bins=BINS):
    """Overlap of two samples on a fixed binning. 1 = identical, 0 = disjoint."""
    pa, _ = np.histogram(a, bins=bins)
    pb, _ = np.histogram(b, bins=bins)
    if pa.sum() == 0 or pb.sum() == 0:
        return np.nan
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return float(np.sqrt(pa * pb).sum())


def describe(x):
    if len(x) == 0:
        return {}
    qs = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
            "p5": qs[0], "p25": qs[1], "median": qs[2], "p75": qs[3], "p95": qs[4],
            "frac_at_zero": float((x <= 0).mean())}


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, cut=0.75):
    if not os.path.exists(csv):
        raise RuntimeError(f"CSV not found: {csv}")
    os.makedirs(out, exist_ok=True)

    df = load_data(csv)
    need = ["Is_CH", "DATA_R", "Data_Sent_To_BS", "Time", "label"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise RuntimeError(f"columns missing from the dataset: {missing}")

    thr = df["Time"].quantile(cut)
    df = df.assign(period=np.where(df["Time"] > thr, "late", "early"))

    attacks = df[df["label"].isin([BLACKHOLE, GRAYHOLE])].copy()
    is_ch = attacks["Is_CH"] == 1
    has_traffic = attacks["DATA_R"] > 0
    obs = attacks[is_ch & has_traffic].copy()
    obs["r"] = obs["Data_Sent_To_BS"] / obs["DATA_R"]
    obs["r"] = obs["r"].clip(0, 1)

    print(f"[E12] temporal cut at Time > {thr:g} (quantile {cut})")
    print(f"[E12] Blackhole and Grayhole records: {len(attacks):,}")
    print(f"[E12]   cluster heads: {int(is_ch.sum()):,}"
          f"   of those with DATA_R > 0: {len(obs):,}")
    print(f"[E12]   excluded as carrying no forwarding observation: "
          f"{len(attacks) - len(obs):,}")
    if len(obs) == 0:
        raise RuntimeError("no cluster-head records with DATA_R > 0; "
                           "check Is_CH and DATA_R encoding before interpreting")

    rows = []
    for period in ["early", "late"]:
        for lab, nm in [(BLACKHOLE, "Blackhole"), (GRAYHOLE, "Grayhole")]:
            x = obs.loc[(obs.period == period) & (obs.label == lab), "r"].values
            rows.append({"period": period, "class": nm, **describe(x)})
    dist = pd.DataFrame(rows)
    dist.to_csv(f"{out}/e12_forwarding_distributions.csv", index=False)
    print("\n[E12] forwarding ratio r = Data_Sent_To_BS / DATA_R, by period and class:")
    print(dist.round(4).to_string(index=False))

    recs = []
    for period in ["early", "late"]:
        bh = obs.loc[(obs.period == period) & (obs.label == BLACKHOLE), "r"].values
        gh = obs.loc[(obs.period == period) & (obs.label == GRAYHOLE), "r"].values
        if len(bh) < 2 or len(gh) < 2:
            print(f"[E12] {period}: too few records to compare "
                  f"(Blackhole {len(bh)}, Grayhole {len(gh)})")
            continue
        ks = ks_2samp(bh, gh)
        cluster = obs.loc[obs.period == period, "DATA_R"]
        recs.append({"period": period, "n_blackhole": len(bh), "n_grayhole": len(gh),
                     "ks_distance": ks.statistic, "ks_p": ks.pvalue,
                     "bhattacharyya": bhattacharyya(bh, gh),
                     "grayhole_frac_at_zero": float((gh <= 0).mean()),
                     "blackhole_frac_at_zero": float((bh <= 0).mean()),
                     "median_DATA_R": float(cluster.median()),
                     "mean_DATA_R": float(cluster.mean())})
    sep = pd.DataFrame(recs)
    sep.to_csv(f"{out}/e12_class_separability.csv", index=False)
    print("\n[E12] separability of the two classes on r, by period:")
    print(sep.round(4).to_string(index=False))

    hist_rows = []
    for period in ["early", "late"]:
        for lab, nm in [(BLACKHOLE, "Blackhole"), (GRAYHOLE, "Grayhole")]:
            x = obs.loc[(obs.period == period) & (obs.label == lab), "r"].values
            counts, _ = np.histogram(x, bins=BINS)
            for lo, hi, c in zip(BINS[:-1], BINS[1:], counts):
                hist_rows.append({"period": period, "class": nm,
                                  "bin_lo": lo, "bin_hi": hi, "count": int(c),
                                  "share": float(c / len(x)) if len(x) else np.nan})
    pd.DataFrame(hist_rows).to_csv(f"{out}/e12_forwarding_histograms.csv", index=False)

    if len(sep) == 2:
        e, l = sep.iloc[0], sep.iloc[1]
        d_ks = l.ks_distance - e.ks_distance
        d_bc = l.bhattacharyya - e.bhattacharyya
        d_z = l.grayhole_frac_at_zero - e.grayhole_frac_at_zero
        print(f"\n[E12] early -> late:  KS {e.ks_distance:.4f} -> {l.ks_distance:.4f} "
              f"({d_ks:+.4f});  Bhattacharyya {e.bhattacharyya:.4f} -> "
              f"{l.bhattacharyya:.4f} ({d_bc:+.4f});  Grayhole at r = 0 "
              f"{e.grayhole_frac_at_zero:.4f} -> {l.grayhole_frac_at_zero:.4f} ({d_z:+.4f})")
        print(f"[E12] median DATA_R per cluster head {e.median_DATA_R:g} -> "
              f"{l.median_DATA_R:g}")
        print("\n[E12] Read it as follows. Falling KS with rising Bhattacharyya and a "
              "rising\n      share of Grayhole records at r = 0 supports the mechanism. "
              "If KS holds\n      up, the mechanism is not supported and Section 5.7 must "
              "be weakened.\n      Do not read any single one of the three on its own.")

    print(f"\nDone. Outputs in {out}")
    return dist, sep


if __name__ == "__main__":
    run()
