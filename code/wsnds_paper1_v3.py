#!/usr/bin/env python3
"""
wsnds_paper1_v3.py — corrected analysis pipeline for Paper 1.

Addresses, in order:
  E1  protocol comparison, per-model primary + n=6 aggregate (replaces pooled n=60)
  E2  Time ablation on COMMON_CLASSES with balanced evaluator
  E3  cut sensitivity WITH class-composition audit at each cut
  E4  KS drift with bootstrap CIs and pairwise difference CIs (the top-5 is a tie band)
  E5  per-class recall (Table 5)
  E6  per-model transfer gap, so Paper 2's full-feature 0.0889 is traceable

Every reported statistic is written to CSV in --out. Nothing is hard-coded.

Usage
  python wsnds_paper1_v3.py --csv /content/drive/MyDrive/Swapna/WSN-DS_full_374661.csv \
                            --out /content/drive/MyDrive/Swapna/paper1_out_v3
  Add --sample 80000 for a fast structural check before the full run.
  Add --only E3 (repeatable) to run a subset.
"""

import argparse, json, os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ks_2samp

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Rule 3.1 — Flooding (2) is absent from the temporal test partition.
# All cross-protocol macro-F1 is computed over classes present under BOTH.
# ----------------------------------------------------------------------------
COMMON_CLASSES = [0, 1, 3, 4]
ALL_CLASSES    = [0, 1, 2, 3, 4]
CLASS_NAMES    = {0: "Normal", 1: "Blackhole", 2: "Flooding", 3: "Grayhole", 4: "Scheduling"}

# Rule 3.3 — Time is confounded with the temporal partition and is excluded
# as a feature. id / who-CH are simulation bookkeeping.
DROP_ALWAYS = ["id", "who_CH", "Time", "label"]

CANON = {
    "id": "id", "time": "Time", "is_ch": "Is_CH", "who ch": "who_CH", "who_ch": "who_CH",
    "dist_to_ch": "Dist_To_CH", "adv_s": "ADV_S", "adv_r": "ADV_R", "join_s": "JOIN_S",
    "join_r": "JOIN_R", "sch_s": "SCH_S", "sch_r": "SCH_R", "rank": "Rank",
    "data_s": "DATA_S", "data_r": "DATA_R", "data_sent_to_bs": "Data_Sent_To_BS",
    "dist_ch_to_bs": "dist_CH_To_BS", "send_code": "send_code",
    "expaned energy": "Expaned_Energy", "expaned_energy": "Expaned_Energy",
    "expanded_energy": "Expaned_Energy", "attack type": "label", "attack_type": "label",
    "label": "label", "class": "label",
}
LABEL_MAP = {"normal": 0, "blackhole": 1, "grayhole": 3, "flooding": 2,
             "scheduling": 4, "tdma": 4, "blackhole attack": 1, "grayhole attack": 3}

EXPECTED_FEATURES = 15

# Colab defaults, so a bare `%run wsnds_paper1_v3.py` or `run()` works with no args.
DEFAULT_CSV = "/content/drive/MyDrive/Swapna/WSN-DS_full_374661.csv"
DEFAULT_OUT = "/content/drive/MyDrive/Swapna/paper1_out_v3"


# ============================ data ==========================================

def load_data(path, sample=None, seed=0):
    df = pd.read_csv(path)
    df.columns = [CANON.get(c.strip().lower(), c.strip()) for c in df.columns]

    if "label" not in df.columns:
        raise RuntimeError(f"no label column after canonicalisation. Columns: {list(df.columns)}")

    if df["label"].dtype == object:
        df["label"] = (df["label"].astype(str).str.strip().str.lower()
                       .map(LABEL_MAP))
        if df["label"].isna().any():
            raise RuntimeError("unmapped label values. Extend LABEL_MAP.")
    df["label"] = df["label"].astype(int)

    for c in ("Time", "id"):
        if c not in df.columns:
            raise RuntimeError(f"required column '{c}' missing.")

    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=seed).reset_index(drop=True)

    print(f"[data] {len(df):,} rows x {df.shape[1]} cols")
    comp = df["label"].value_counts().sort_index()
    for k, v in comp.items():
        print(f"       {k} {CLASS_NAMES.get(k,k):<11s} {v:>7,}  {100*v/len(df):5.2f}%")
    return df


def feature_matrix(df, include_time=False):
    drop = [c for c in DROP_ALWAYS if c in df.columns]
    if include_time:
        drop = [c for c in drop if c != "Time"]
    X = df.drop(columns=drop)
    X = X.select_dtypes(include=[np.number])
    return X


# ============================ splits ========================================

def split_random(df, seed, test_size=0.25):
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed,
                              stratify=df["label"].values)
    return tr, te


def split_node_disjoint(df, seed, test_size=0.25):
    nodes = df["id"].unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(nodes)
    n_te = max(1, int(round(test_size * len(nodes))))
    te_nodes = set(nodes[:n_te])
    mask = df["id"].isin(te_nodes).values
    return np.where(~mask)[0], np.where(mask)[0]


def split_temporal(df, seed=None, cut=0.75):
    """Deterministic. seed is accepted and ignored — variance across seeds under
    this protocol reflects model stochasticity only. Stated in the manuscript."""
    thr = df["Time"].quantile(cut)
    mask = (df["Time"] > thr).values
    return np.where(~mask)[0], np.where(mask)[0]


SPLITTERS = {"random": split_random,
             "node-disjoint": split_node_disjoint,
             "temporal": split_temporal}


# ============================ models ========================================

def make_models(seed):
    """Six models. Every one is class-balanced (Rule 3.2). RF-balanced is the
    evaluator used in Paper 2 and is named so the two papers are reconcilable."""
    return {
        "RF-balanced": RandomForestClassifier(
            n_estimators=100, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=100, class_weight="balanced",
            n_jobs=-1, random_state=seed),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", random_state=seed),
        "LogReg": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=seed))]),
        "LinearSGD": Pipeline([
            ("sc", StandardScaler()),
            ("clf", SGDClassifier(loss="modified_huber", class_weight="balanced",
                                  max_iter=2000, tol=1e-3, random_state=seed))]),
        # HistGB has no class_weight; balanced sample_weight is passed at fit.
        "HistGB-weighted": HistGradientBoostingClassifier(random_state=seed),
    }


def fit_predict(name, model, Xtr, ytr, Xte):
    if name == "HistGB-weighted":
        sw = compute_sample_weight("balanced", ytr)
        model.fit(Xtr, ytr, sample_weight=sw)
    else:
        model.fit(Xtr, ytr)
    return model.predict(Xte)


def macro_f1_common(y_true, y_pred, classes=COMMON_CLASSES):
    """Macro-F1 restricted to a FIXED class list, so protocols are comparable
    regardless of which classes happen to appear in a given test partition."""
    return f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)


# ============================ statistics ====================================

def wilcoxon_floor(n):
    """Smallest attainable two-sided p at this n, obtained by giving scipy a
    vector in which every paired difference shares a sign. Reporting p at the
    floor means 'all pairs agreed in direction', not 'large effect'."""
    if n < 6:
        return np.nan
    d = np.arange(1, n + 1, dtype=float)
    try:
        return wilcoxon(d, np.zeros(n)).pvalue
    except Exception:
        return np.nan


def paired_test(a, b):
    """a, b paired. Returns dict with p, whether p sits at the floor, and the
    count of same-direction pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
           "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}
    if n < 6 or np.allclose(d, 0):
        out.update(p=np.nan, at_floor=False, floor_p=wilcoxon_floor(n))
        return out
    p = wilcoxon(a, b).pvalue
    fl = wilcoxon_floor(n)
    out.update(p=float(p), floor_p=float(fl),
               at_floor=bool(np.isfinite(fl) and abs(p - fl) < 1e-12))
    return out


def holm(pvals):
    """Holm-Bonferroni step-down. Returns adjusted p in the input order."""
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    adj = np.full_like(p, np.nan)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return adj
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for i, j in enumerate(order):
        val = (m - i) * p[j]
        running = max(running, val)
        adj[j] = min(1.0, running)
    return adj


# ============================ E1 ============================================

def E1_protocols(df, seeds, out):
    """Per-model results are primary. The aggregate test is over per-model mean
    differences (n = number of models), NOT over pooled model x seed pairs:
    seeds recur across models and the models are fitted to the same data, so
    pooled pairs are not independent and inflate power."""
    X = feature_matrix(df)
    assert X.shape[1] == EXPECTED_FEATURES, \
        f"expected {EXPECTED_FEATURES} features, got {X.shape[1]}: {list(X.columns)}"
    y = df["label"].values
    Xv = X.values

    rows, prc = [], []
    for proto, splitter in SPLITTERS.items():
        for seed in seeds:
            tr, te = splitter(df, seed)
            for name, mdl in make_models(seed).items():
                yp = fit_predict(name, mdl, Xv[tr], y[tr], Xv[te])
                rows.append({"protocol": proto, "seed": seed, "model": name,
                             "macro_f1": macro_f1_common(y[te], yp),
                             "n_train": len(tr), "n_test": len(te)})
                # Table 5 is computed here so E5 does not refit the same 180 models.
                rec = recall_score(y[te], yp, labels=COMMON_CLASSES,
                                   average=None, zero_division=0)
                for c, v in zip(COMMON_CLASSES, rec):
                    prc.append({"protocol": proto, "seed": seed, "model": name,
                                "class": c, "class_name": CLASS_NAMES[c], "recall": v})
                print(f"[E1] {proto:<13s} seed={seed:<2d} {name:<16s} "
                      f"{rows[-1]['macro_f1']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e1_raw.csv", index=False)

    prc = pd.DataFrame(prc)
    prc.to_csv(f"{out}/e5_raw.csv", index=False)
    t5 = prc.pivot_table(index=["class", "class_name"], columns="protocol",
                         values="recall", aggfunc="mean")
    t5.to_csv(f"{out}/table5_per_class_recall.csv")
    print("\n[E1] Table 5 — per-class recall by protocol (common classes):")
    print(t5.to_string())

    # ---- Table 4: per-model x protocol ----
    t4 = (res.groupby(["model", "protocol"])["macro_f1"]
             .agg(["mean", "std", "count"]).reset_index()
             .rename(columns={"mean": "macro_f1_mean", "std": "macro_f1_std"}))
    t4.to_csv(f"{out}/table4_per_model.csv", index=False)

    # ---- E6: per-model transfer gap (reconciles with Paper 2) ----
    piv = res.pivot_table(index="model", columns="protocol",
                          values="macro_f1", aggfunc="mean")
    gap = pd.DataFrame({
        "model": piv.index,
        "random": piv.get("random"),
        "node_disjoint": piv.get("node-disjoint"),
        "temporal": piv.get("temporal"),
    }).reset_index(drop=True)
    gap["gap_random_minus_temporal"] = gap["random"] - gap["temporal"]
    gap.to_csv(f"{out}/e6_per_model_transfer_gap.csv", index=False)
    print("\n[E6] per-model transfer gap (Paper 2 uses RF-balanced):")
    print(gap.to_string(index=False))

    # ---- comparisons ----
    pairs = [("random", "node-disjoint"), ("random", "temporal"),
             ("node-disjoint", "temporal")]
    per_model, aggregate = [], []
    for A, B in pairs:
        recs = []
        for name in sorted(res.model.unique()):
            a = (res[(res.protocol == A) & (res.model == name)]
                 .set_index("seed").macro_f1.sort_index())
            b = (res[(res.protocol == B) & (res.model == name)]
                 .set_index("seed").macro_f1.sort_index())
            i = a.index.intersection(b.index)
            r = paired_test(a.loc[i].values, b.loc[i].values)
            r.update(comparison=f"{A} vs {B}", model=name)
            recs.append(r)
        adj = holm([r["p"] for r in recs])
        for r, q in zip(recs, adj):
            r["p_holm"] = q
        per_model += recs

        md = np.array([r["mean_diff"] for r in recs])
        agg = paired_test(md, np.zeros(len(md)))
        agg.update(comparison=f"{A} vs {B}", level="aggregate over models",
                   n_models=len(md))
        aggregate.append(agg)

    pm = pd.DataFrame(per_model)
    ag = pd.DataFrame(aggregate)
    pm.to_csv(f"{out}/e1_per_model_tests.csv", index=False)
    ag.to_csv(f"{out}/e1_aggregate_tests.csv", index=False)

    print("\n[E1] per-model tests (primary):")
    print(pm[["comparison", "model", "mean_diff", "n", "n_positive",
              "p", "p_holm", "at_floor"]].to_string(index=False))
    print("\n[E1] aggregate over per-model means (n = n_models):")
    print(ag[["comparison", "n_models", "mean_diff", "n_positive",
              "p", "floor_p", "at_floor"]].to_string(index=False))
    print(f"\n[E1] NOTE: two-sided signed-rank floor at n={len(seeds)} is "
          f"{wilcoxon_floor(len(seeds)):.2e}; at n={len(res.model.unique())} it is "
          f"{wilcoxon_floor(len(res.model.unique())):.4f}. A p at the floor means "
          f"all pairs shared a sign.")
    return res


# ============================ E2 ============================================

def E2_time_ablation(df, seeds, out, models_subset=("RF-balanced", "ExtraTrees", "HistGB-weighted")):
    """Rule 3.1 + 3.2 applied: common classes and balanced weights in BOTH arms.
    The gap widening only means something if the with-Time and without-Time arms
    are scored identically."""
    y = df["label"].values
    rows = []
    for include_time in (True, False):
        X = feature_matrix(df, include_time=include_time).values
        for proto, splitter in SPLITTERS.items():
            for seed in seeds:
                tr, te = splitter(df, seed)
                for name, mdl in make_models(seed).items():
                    if name not in models_subset:
                        continue
                    yp = fit_predict(name, mdl, X[tr], y[tr], X[te])
                    rows.append({"include_time": include_time, "protocol": proto,
                                 "seed": seed, "model": name,
                                 "macro_f1": macro_f1_common(y[te], yp)})
                    print(f"[E2] time={include_time!s:<5s} {proto:<13s} seed={seed:<2d} "
                          f"{name:<16s} {rows[-1]['macro_f1']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e2_raw.csv", index=False)

    summ = (res.groupby(["include_time", "protocol"])["macro_f1"]
               .agg(["mean", "std"]).reset_index())
    piv = summ.pivot(index="include_time", columns="protocol", values="mean")
    piv["gap_random_minus_temporal"] = piv["random"] - piv["temporal"]
    piv.to_csv(f"{out}/e2_ablation_summary.csv")
    print("\n[E2] ablation summary (common classes, balanced evaluator):")
    print(piv.to_string())

    # per-model test of the random-vs-temporal gap, with vs without Time
    recs = []
    for name in sorted(res.model.unique()):
        g = {}
        for it in (True, False):
            s = res[(res.model == name) & (res.include_time == it)]
            r = s[s.protocol == "random"].set_index("seed").macro_f1.sort_index()
            t = s[s.protocol == "temporal"].set_index("seed").macro_f1.sort_index()
            i = r.index.intersection(t.index)
            g[it] = (r.loc[i] - t.loc[i]).values
        rr = paired_test(g[False], g[True])   # gap without Time vs gap with Time
        rr.update(model=name, quantity="gap(no Time) - gap(with Time)")
        recs.append(rr)
    tests = pd.DataFrame(recs)
    tests["p_holm"] = holm(tests["p"])
    tests.to_csv(f"{out}/e2_gap_tests.csv", index=False)
    print("\n[E2] does removing Time widen the transfer gap? (per model)")
    print(tests[["model", "mean_diff", "n", "n_positive", "p", "p_holm",
                 "at_floor"]].to_string(index=False))
    return res


def E2b_per_class_time(df, seeds, out, model="RF-balanced"):
    """Section 5.4.1 — per-class cost of removing Time under RANDOM partitioning
    only. Five classes here: Flooding is present under random, so the common-class
    restriction does not apply. Stated explicitly so it does not read as an error."""
    y = df["label"].values
    rows = []
    for include_time in (True, False):
        X = feature_matrix(df, include_time=include_time).values
        for seed in seeds:
            tr, te = split_random(df, seed)
            mdl = make_models(seed)[model]
            yp = fit_predict(model, mdl, X[tr], y[tr], X[te])
            rec = recall_score(y[te], yp, labels=ALL_CLASSES, average=None, zero_division=0)
            for c, v in zip(ALL_CLASSES, rec):
                rows.append({"include_time": include_time, "seed": seed,
                             "class": c, "class_name": CLASS_NAMES[c], "recall": v})
            print(f"[E2b] time={include_time!s:<5s} seed={seed:<2d} done")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e2b_per_class_time_raw.csv", index=False)
    piv = res.pivot_table(index=["class", "class_name"], columns="include_time",
                          values="recall", aggfunc="mean")
    piv.columns = ["without_Time", "with_Time"]
    piv["delta"] = piv["with_Time"] - piv["without_Time"]
    piv.to_csv(f"{out}/e2b_per_class_time_summary.csv")
    print("\n[E2b] per-class recall, random protocol, FIVE classes "
          "(Flooding present under random):")
    print(piv.to_string())
    return res


# ============================ E3 ============================================

def E3_cut_sensitivity(df, seeds, out, cuts=(0.60, 0.75, 0.85),
                       model="RF-balanced"):
    """A temporal score above the random-partition score is not possible if the
    partitions are comparable. Audit class composition at every cut BEFORE
    reading the trend as evidence for the drift mechanism."""
    X = feature_matrix(df).values
    y = df["label"].values

    audit = []
    for cut in cuts:
        tr, te = split_temporal(df, cut=cut)
        ytr, yte = y[tr], y[te]
        rec = {"cut": cut, "n_train": len(tr), "n_test": len(te)}
        for c in ALL_CLASSES:
            rec[f"test_n_{CLASS_NAMES[c]}"] = int((yte == c).sum())
            rec[f"train_n_{CLASS_NAMES[c]}"] = int((ytr == c).sum())
        rec["test_normal_share"] = float((yte == 0).mean())
        present = [c for c in COMMON_CLASSES if (yte == c).sum() > 0]
        rec["common_classes_present_in_test"] = len(present)
        rec["all_common_present"] = (len(present) == len(COMMON_CLASSES))
        rec["missing_common"] = ",".join(CLASS_NAMES[c] for c in COMMON_CLASSES
                                         if c not in present) or "none"
        audit.append(rec)
    aud = pd.DataFrame(audit)
    aud.to_csv(f"{out}/e3_class_composition_audit.csv", index=False)
    print("\n[E3] CLASS COMPOSITION AUDIT — read this before the trend:")
    cols = ["cut", "n_train", "n_test", "test_normal_share",
            "common_classes_present_in_test", "all_common_present", "missing_common"]
    print(aud[cols].to_string(index=False))
    for r in audit:
        if not r["all_common_present"]:
            print(f"  ** WARNING cut={r['cut']}: missing {r['missing_common']} from "
                  f"test. Macro-F1 at this cut is NOT comparable to other cuts.")
        if r["test_normal_share"] > 0.95:
            print(f"  ** WARNING cut={r['cut']}: test is {100*r['test_normal_share']:.1f}% "
                  f"Normal. A high macro-F1 here reflects composition, not transfer.")

    rows = []
    for cut in cuts:
        tr, te = split_temporal(df, cut=cut)
        for seed in seeds:
            mdl = make_models(seed)[model]
            yp = fit_predict(model, mdl, X[tr], y[tr], X[te])
            rows.append({"cut": cut, "seed": seed,
                         "macro_f1": macro_f1_common(y[te], yp)})
            print(f"[E3] cut={cut} seed={seed:<2d} {rows[-1]['macro_f1']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e3_raw.csv", index=False)
    summ = res.groupby("cut")["macro_f1"].agg(["mean", "std"]).reset_index()
    summ = summ.merge(aud[["cut", "test_normal_share", "all_common_present"]], on="cut")
    summ.to_csv(f"{out}/e3_cut_summary.csv", index=False)
    print("\n[E3] cut sensitivity, with composition context:")
    print(summ.to_string(index=False))
    return res


# ============================ E4 ============================================

def E4_drift(df, out, cut=0.75, n_boot=200, sub=None, seed=0):
    """KS between early and late rounds, with bootstrap CIs on each statistic and
    on the pairwise differences between the leading features. Point estimates
    0.4456 / 0.4391 / 0.4378 are not a ranking; the CIs are what decide that."""
    rng = np.random.RandomState(seed)
    thr = df["Time"].quantile(cut)
    early = df[df["Time"] <= thr]
    late = df[df["Time"] > thr]
    X = feature_matrix(df)
    feats = list(X.columns)

    point = {}
    for f in feats:
        point[f] = ks_2samp(early[f].values, late[f].values).statistic

    # The KS statistic is biased upward at small n, so the bootstrap must
    # resample at the SAME n as the point estimate or the CI will not contain it.
    ne = len(early) if sub is None else min(sub, len(early))
    nl = len(late) if sub is None else min(sub, len(late))
    if sub is not None:
        print(f"[E4] WARNING: resampling at n=({ne},{nl}) below the full "
              f"({len(early)},{len(late)}). CIs are comparable to each other but "
              f"are on a different scale from the full-data point estimates.")
    boot = {f: np.empty(n_boot) for f in feats}
    for b in range(n_boot):
        ie = rng.randint(0, len(early), ne)
        il = rng.randint(0, len(late), nl)
        e = early.iloc[ie]
        l = late.iloc[il]
        for f in feats:
            boot[f][b] = ks_2samp(e[f].values, l[f].values).statistic
        if (b + 1) % 100 == 0:
            print(f"[E4] bootstrap {b+1}/{n_boot}")

    rows = []
    for f in feats:
        lo, hi = np.percentile(boot[f], [2.5, 97.5])
        rows.append({"feature": f, "ks": point[f], "ks_boot_median": np.median(boot[f]),
                     "ci_lo": lo, "ci_hi": hi,
                     "ci_contains_point": bool(lo <= point[f] <= hi),
                     "early_mean": early[f].mean(), "late_mean": late[f].mean(),
                     "pct_change": (100 * (late[f].mean() - early[f].mean())
                                    / early[f].mean()) if early[f].mean() else np.nan})
    ks = pd.DataFrame(rows).sort_values("ks", ascending=False).reset_index(drop=True)
    ks.to_csv(f"{out}/e4_ks_drift.csv", index=False)
    print("\n[E4] KS drift with 95% bootstrap CI:")
    print(ks.to_string(index=False))

    top = ks.feature.head(5).tolist()
    diffs = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            d = boot[top[i]] - boot[top[j]]
            lo, hi = np.percentile(d, [2.5, 97.5])
            diffs.append({"feature_a": top[i], "feature_b": top[j],
                          "ks_diff": point[top[i]] - point[top[j]],
                          "ci_lo": lo, "ci_hi": hi,
                          "separated": bool(lo > 0 or hi < 0)})
    dd = pd.DataFrame(diffs)
    dd.to_csv(f"{out}/e4_ks_pairwise_diffs.csv", index=False)
    print("\n[E4] pairwise KS differences among the top 5 "
          "('separated'=False means the ordering is not supported):")
    print(dd.to_string(index=False))
    nsep = int(dd.separated.sum())
    print(f"\n[E4] {nsep}/{len(dd)} pairs separated. If most are not, report the "
          f"leading features as a band of comparable drifters, not a ranked list.")
    return ks, dd


# ============================ E5 ============================================

def E5_per_class(res_e1, df, seeds, out):
    """Table 5 is produced inside E1 (same 180 fits). This reads it back."""
    path = f"{out}/e5_raw.csv"
    if not os.path.exists(path):
        print("[E5] e5_raw.csv not found — run E1 first.")
        return None
    res = pd.read_csv(path)
    t5 = res.pivot_table(index=["class", "class_name"], columns="protocol",
                         values="recall", aggfunc="mean")
    t5.to_csv(f"{out}/table5_per_class_recall.csv")
    print("\n[E5] Table 5 — per-class recall by protocol:")
    print(t5.to_string())
    return res


# ============================ figures =======================================

def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t4 = pd.read_csv(f"{out}/table4_per_model.csv")
    order = ["random", "node-disjoint", "temporal"]
    models = sorted(t4.model.unique())
    w = 0.8 / len(order)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, proto in enumerate(order):
        s = t4[t4.protocol == proto].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)) + k * w, s.macro_f1_mean, w,
               yerr=s.macro_f1_std, capsize=3, label=proto)
    ax.set_xticks(np.arange(len(models)) + w)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Macro-F1 (common classes)")
    ax.set_ylim(0, 1.0)
    ax.legend(title="protocol")
    ax.set_title("Figure 1. Macro-F1 by model and partitioning protocol")
    fig.tight_layout()
    fig.savefig(f"{out}/figure1_protocol_by_model.png", dpi=200)
    plt.close(fig)

    gap = pd.read_csv(f"{out}/e6_per_model_transfer_gap.csv")
    gap = gap.sort_values("gap_random_minus_temporal")
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = ["#c44" if m == "RF-balanced" else "#888" for m in gap.model]
    ax.barh(gap.model, gap.gap_random_minus_temporal, color=cols)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Transfer gap (random − temporal), macro-F1")
    ax.set_title("Figure 2. Per-model transfer gap; RF-balanced is the Paper 2 evaluator")
    fig.tight_layout()
    fig.savefig(f"{out}/figure2_transfer_gap_per_model.png", dpi=200)
    plt.close(fig)
    print(f"\n[fig] wrote figure1_protocol_by_model.png, figure2_transfer_gap_per_model.png")


# ============================ main ==========================================

def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10, sample=None,
        boot=200, ks_sub=None, only=None):
    """Notebook entry point.

        from wsnds_paper1_v3 import run
        run(seeds=10)                 # full
        run(sample=80000, seeds=3)    # fast structural check
        run(only=["E3"])              # one experiment
    """
    return _execute(csv, out, list(range(seeds)), sample, boot, ks_sub, only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--ks-sub", type=int, default=None,
                    help="subsample size for the KS bootstrap; default full n")
    ap.add_argument("--only", action="append", default=None,
                    choices=["E1", "E2", "E2b", "E3", "E4", "E5", "FIG"])
    args, _ = ap.parse_known_args()      # Colab injects -f kernel.json
    return _execute(args.csv, args.out, list(range(args.seeds)), args.sample,
                    args.boot, args.ks_sub, args.only)


def _execute(csv, out, seeds, sample, boot, ks_sub, only):
    if not os.path.exists(csv):
        raise RuntimeError(
            f"CSV not found: {csv}\n"
            f"Pass the correct path, e.g. run(csv='/content/drive/MyDrive/...'), "
            f"and check the Drive is mounted with drive.mount('/content/drive').")

    os.makedirs(out, exist_ok=True)
    run_list = only or ["E1", "E2", "E2b", "E3", "E4", "E5", "FIG"]
    print(f"[cfg] csv={csv}\n[cfg] out={out}\n[cfg] seeds={seeds}\n"
          f"[cfg] experiments={run_list}")

    df = load_data(csv, sample=sample)
    json.dump({"csv": csv, "n_rows": int(len(df)), "seeds": seeds,
               "common_classes": COMMON_CLASSES, "sample": sample,
               "sklearn": __import__("sklearn").__version__},
              open(f"{out}/run_config.json", "w"), indent=2)

    res_e1 = None
    if "E1" in run_list:  res_e1 = E1_protocols(df, seeds, out)
    if "E2" in run_list:  E2_time_ablation(df, seeds, out)
    if "E2b" in run_list: E2b_per_class_time(df, seeds, out)
    if "E3" in run_list:  E3_cut_sensitivity(df, seeds, out)
    if "E4" in run_list:  E4_drift(df, out, n_boot=boot, sub=ks_sub)
    if "E5" in run_list:  E5_per_class(res_e1, df, seeds, out)
    if "FIG" in run_list and os.path.exists(f"{out}/table4_per_model.csv"):
        figures(out)

    print(f"\nDone. Outputs in {out}")
    return res_e1


if __name__ == "__main__":
    main()
