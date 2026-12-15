"""
Reconciliation of the full-feature temporal macro-F1 between Paper 1 and Paper 2.

Paper 1 reports  random 0.9783, temporal 0.8841  (gap 0.0942)
Paper 2 reports  random 0.9775, temporal 0.8886  (gap 0.0889)

The random values agree to 0.0008, which is within seed noise. The temporal
values differ by 0.0045 against reported standard deviations of 0.0004 and
0.0002 -- roughly ten standard deviations, so not seed noise.

Both papers describe the same configuration: 15 raw features, identifiers and
round index dropped, 75th-percentile chronological cut, macro-F1 over the four
classes present under both protocols, balanced-subsample random forest, ten
seeds. This script computes that quantity once, from the dataset, printing
every intermediate that could differ between two implementations of it.

Whichever manuscript disagrees with the output is the one to correct.

Runtime: CPU, standard RAM. No GPU. Random forests on 374,661 x 15 are
CPU-bound; a GPU would sit idle. Expect roughly 15-25 minutes for ten seeds.

Usage in Colab:
    from google.colab import drive; drive.mount('/content/drive')
    !python reconcile_gap.py --csv /content/drive/MyDrive/Swapna/WSN-DS.csv \
                             --out /content/drive/MyDrive/Swapna/reconcile_out

Versions this was written against: numpy 1.26+, pandas 2.x, scikit-learn 1.4+.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

DEFAULT_CSV = "/content/drive/MyDrive/Swapna/WSN-DS.csv"
DEFAULT_OUT = "/content/drive/MyDrive/Swapna/reconcile_out"

# Paper 1's convention, reproduced verbatim from wsnds_paper1_v3.py
DROP_ALWAYS = ["id", "who_CH", "Time", "label"]
P1_COMMON_CLASSES = [0, 1, 3, 4]

# The four class NAMES both papers say they average over. Names, not indices --
# the whole point of this script is that the indices may not agree.
COMMON_NAMES = ["Normal", "Blackhole", "Grayhole", "Scheduling"]
EXCLUDED_NAME = "Flooding"

SEEDS = list(range(10))


# --------------------------------------------------------------- data loading
def load(csv):
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    print(f"loaded {len(df):,} records, {len(df.columns)} columns")
    print("columns:", list(df.columns))
    return df


def encode_labels(df):
    """Return (y, name_to_code, code_to_name) and show every encoding that a
    reasonable implementation might have produced."""
    raw = df["label"] if "label" in df.columns else df["Attack type"]
    raw = raw.astype(str).str.strip()

    uniq = sorted(raw.unique())
    print("\nraw label values, sorted:", uniq)

    # Encoding A: alphabetical (what LabelEncoder and pd.factorize(sort=True) give)
    alpha = {n: i for i, n in enumerate(uniq)}
    # Encoding B: order of first appearance (what pd.factorize() gives by default)
    order = {}
    for v in raw:
        if v not in order:
            order[v] = len(order)

    print("\nencoding A, alphabetical (sklearn LabelEncoder):")
    for n, i in sorted(alpha.items(), key=lambda kv: kv[1]):
        print(f"    {i} -> {n}")
    print("encoding B, first appearance (pd.factorize default):")
    for n, i in sorted(order.items(), key=lambda kv: kv[1]):
        print(f"    {i} -> {n}")

    if alpha != order:
        print("\n  *** the two encodings DISAGREE. This alone can produce the")
        print("      discrepancy: a hard-coded label list such as [0, 1, 3, 4]")
        print("      selects a different set of four classes under each.")
    else:
        print("\n  the two encodings agree, so label order is not the cause.")

    # Everything below uses alphabetical, and refers to classes by NAME.
    y = raw.map(alpha).values
    inv = {i: n for n, i in alpha.items()}
    return y, alpha, inv, raw


def feature_matrix(df):
    drop = [c for c in DROP_ALWAYS if c in df.columns]
    # tolerate the alternative label column name
    for alt in ("Attack type", "Attack_type"):
        if alt in df.columns and alt not in drop:
            drop.append(alt)
    X = df.drop(columns=drop)
    nonnum = [c for c in X.columns if not np.issubdtype(X[c].dtype, np.number)]
    if nonnum:
        raise RuntimeError(f"non-numeric feature columns remain: {nonnum}")
    print(f"\ndropped: {drop}")
    print(f"feature count: {X.shape[1]}")
    print("features:", list(X.columns))
    if X.shape[1] != 15:
        print(f"  *** expected 15 features, got {X.shape[1]}. Both manuscripts")
        print(f"      state fifteen. This is a candidate cause on its own.")
    return X.values.astype(np.float64), list(X.columns)


# ------------------------------------------------------------------- splitting
def split_random(n, y, seed):
    tr, te = train_test_split(
        np.arange(n), test_size=0.25, random_state=seed, stratify=y
    )
    return tr, te


def split_temporal(df, cut=0.75):
    """Deterministic. Paper 1: thr = quantile(cut); train = Time <= thr."""
    t = df["Time"].values
    thr = np.quantile(t, cut)
    tr = np.where(t <= thr)[0]
    te = np.where(t > thr)[0]

    # Report every boundary choice an implementation might have made, because a
    # one-round shift moves a few hundred records and macro-F1 on the rare
    # classes is sensitive to that.
    print(f"\n  temporal cut diagnostics (cut={cut}):")
    print(f"    np.quantile linear        : thr={thr:.6f}")
    for method in ("lower", "higher", "nearest", "midpoint"):
        print(f"    np.quantile {method:<14}: thr={np.quantile(t, cut, method=method):.6f}")
    print(f"    pandas .quantile()        : thr={pd.Series(t).quantile(cut):.6f}")
    print(f"    train n={len(tr):,} ({len(tr)/len(t):.4%}), test n={len(te):,} ({len(te)/len(t):.4%})")
    print(f"    rounds in train: [{t[tr].min():.0f}, {t[tr].max():.0f}]  "
          f"test: [{t[te].min():.0f}, {t[te].max():.0f}]")
    return tr, te


# ------------------------------------------------------------------- evaluation
def evaluate(X, y, tr, te, seed, inv):
    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X[tr], y[tr])
    yp = clf.predict(X[te])

    present_true = sorted(set(y[te].tolist()))
    present_pred = sorted(set(yp.tolist()))

    # per-class F1 over every class in the dataset, by name
    all_codes = sorted(inv)
    per = f1_score(y[te], yp, labels=all_codes, average=None, zero_division=0)
    per_named = {inv[c]: float(v) for c, v in zip(all_codes, per)}

    common_codes = [c for c in all_codes if inv[c] in COMMON_NAMES]
    res = {
        "seed": seed,
        "present_true": [inv[c] for c in present_true],
        "present_pred": [inv[c] for c in present_pred],
        "per_class_f1": per_named,
        # the quantity both papers claim to report: four classes, by name
        "macro_f1_by_name": float(
            f1_score(y[te], yp, labels=common_codes, average="macro", zero_division=0)
        ),
        # what a hard-coded [0, 1, 3, 4] gives, whatever those indices mean here
        "macro_f1_hardcoded_0134": float(
            f1_score(y[te], yp, labels=P1_COMMON_CLASSES, average="macro",
                     zero_division=0)
        ),
        # what sklearn's bare default gives: union of true and predicted labels
        "macro_f1_sklearn_default": float(
            f1_score(y[te], yp, average="macro", zero_division=0)
        ),
        # all five classes, for completeness
        "macro_f1_all_classes": float(
            f1_score(y[te], yp, labels=all_codes, average="macro", zero_division=0)
        ),
    }
    return res


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=SEEDS, cut=0.75):
    os.makedirs(out, exist_ok=True)
    df = load(csv)
    y, alpha, inv, raw = encode_labels(df)
    X, featnames = feature_matrix(df)

    print(f"\nclass prevalence:")
    for n, c in sorted(alpha.items(), key=lambda kv: kv[1]):
        k = int((y == c).sum())
        print(f"    {c} {n:<12} {k:>7,}  {k/len(y):7.4%}")

    hard_names = [inv[c] for c in P1_COMMON_CLASSES if c in inv]
    print(f"\n  a hard-coded [0, 1, 3, 4] selects: {hard_names}")
    print(f"  the four names both papers state  : {COMMON_NAMES}")
    if set(hard_names) != set(COMMON_NAMES):
        print(f"  *** THESE DIFFER. A manuscript using the hard-coded list is")
        print(f"      not averaging over the classes its caption claims.")
    else:
        print(f"  these agree under this encoding.")

    rows = []
    for proto in ("random", "temporal"):
        print(f"\n{'=' * 70}\n{proto} protocol\n{'=' * 70}")
        if proto == "temporal":
            tr, te = split_temporal(df, cut=cut)
        for seed in seeds:
            if proto == "random":
                tr, te = split_random(len(y), y, seed)
            r = evaluate(X, y, tr, te, seed, inv)
            r["protocol"] = proto
            rows.append(r)
            print(f"  seed {seed}: by-name {r['macro_f1_by_name']:.4f}  "
                  f"hardcoded {r['macro_f1_hardcoded_0134']:.4f}  "
                  f"sklearn-default {r['macro_f1_sklearn_default']:.4f}")

    # ------------------------------------------------------------- summary
    d = pd.DataFrame(rows)
    d.to_json(os.path.join(out, "reconcile_raw.json"), orient="records", indent=2)

    print(f"\n{'=' * 70}\nSUMMARY: mean (sd) over {len(seeds)} seeds\n{'=' * 70}")
    variants = [
        ("macro_f1_by_name", "four classes by NAME (what both papers claim)"),
        ("macro_f1_hardcoded_0134", "hard-coded labels [0, 1, 3, 4]"),
        ("macro_f1_sklearn_default", "sklearn default (union of true+pred)"),
        ("macro_f1_all_classes", "all five classes"),
    ]
    summary = {}
    for key, desc in variants:
        rnd = d[d.protocol == "random"][key]
        tmp = d[d.protocol == "temporal"][key]
        gap = rnd.mean() - tmp.mean()
        summary[key] = dict(random=rnd.mean(), random_sd=rnd.std(ddof=1),
                            temporal=tmp.mean(), temporal_sd=tmp.std(ddof=1),
                            gap=gap)
        print(f"\n  {desc}")
        print(f"    random   {rnd.mean():.4f} ({rnd.std(ddof=1):.4f})")
        print(f"    temporal {tmp.mean():.4f} ({tmp.std(ddof=1):.4f})")
        print(f"    gap      {gap:.4f}")

    print(f"\n{'=' * 70}\nVERDICT\n{'=' * 70}")
    t = summary["macro_f1_by_name"]["temporal"]
    print(f"  authoritative temporal macro-F1 (four classes by name): {t:.4f}")
    print(f"  Paper 1 reports 0.8841  -> difference {abs(t - 0.8841):.4f}")
    print(f"  Paper 2 reports 0.8886  -> difference {abs(t - 0.8886):.4f}")
    closer = "Paper 1" if abs(t - 0.8841) < abs(t - 0.8886) else "Paper 2"
    print(f"  closer: {closer}")
    for key, desc in variants[1:]:
        tv = summary[key]["temporal"]
        for paper, val in (("Paper 1", 0.8841), ("Paper 2", 0.8886)):
            if abs(tv - val) < 0.0010:
                print(f"  *** {paper}'s {val} is reproduced by: {desc}")
    print(f"\n  Per-class F1 under temporal partitioning, seed 0:")
    r0 = d[(d.protocol == "temporal") & (d.seed == 0)].iloc[0]
    for n, v in r0["per_class_f1"].items():
        mark = "" if n in COMMON_NAMES else "   <- excluded from macro"
        print(f"    {n:<12} {v:.4f}{mark}")

    with open(os.path.join(out, "reconcile_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nwritten to {out}/")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--cut", type=float, default=0.75)
    a, _ = p.parse_known_args()
    run(csv=a.csv, out=a.out, seeds=list(range(a.seeds)), cut=a.cut)


if __name__ == "__main__":
    main()
