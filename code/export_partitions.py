"""Export the exact train/test indices for every protocol and seed.

The archived run cached predictions (results/e8_preds/*.npz) but not the partition
indices themselves, so the indices cannot be recovered from the stored outputs. This
script regenerates them by importing the splitters from wsnds_paper1_v3, which is the
same code the experiments used, so the indices it writes are the ones that were used.

Writes, under <out>/partitions/:
    <protocol>_s<seed>.npz   arrays `train` and `test` (int32 row indices)
    partitions_manifest.csv  one row per protocol and seed, with sizes and a checksum

The checksum is a SHA-256 over the sorted test indices, so two people can confirm they
produced identical partitions without exchanging the files.

Runtime: CPU, standard RAM. Seconds, not minutes — no model is fitted.

Usage:
    python export_partitions.py --csv /path/to/WSN-DS_full_374661.csv --out ./results
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wsnds_paper1_v3 import (  # noqa: E402  - path must be set first
    DEFAULT_CSV, DEFAULT_OUT, SPLITTERS, load_data,
)

PROTOCOLS = ("random", "node-disjoint", "temporal")


def checksum(idx):
    """SHA-256 over the sorted indices, as bytes. Order-independent by construction."""
    a = np.sort(np.asarray(idx, dtype=np.int64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def run(csv=DEFAULT_CSV, out=DEFAULT_OUT, seeds=10):
    if isinstance(seeds, int):
        seeds = list(range(seeds))
    df = load_data(csv)
    n = len(df)
    print(f"loaded {n:,} records from {csv}")

    dest = os.path.join(out, "partitions")
    os.makedirs(dest, exist_ok=True)

    rows = []
    for proto in PROTOCOLS:
        split = SPLITTERS[proto]
        seen = set()
        for seed in seeds:
            tr, te = split(df, seed)
            tr = np.asarray(tr, dtype=np.int32)
            te = np.asarray(te, dtype=np.int32)

            if len(set(tr.tolist()) & set(te.tolist())):
                raise RuntimeError(f"{proto} seed {seed}: train and test overlap")
            if len(tr) + len(te) != n:
                raise RuntimeError(
                    f"{proto} seed {seed}: {len(tr)} + {len(te)} != {n}")

            np.savez_compressed(
                os.path.join(dest, f"{proto.replace('-', '_')}_s{seed}.npz"),
                train=tr, test=te)

            cs = checksum(te)
            seen.add(cs)
            rows.append(dict(protocol=proto, seed=seed,
                             n_train=len(tr), n_test=len(te),
                             test_share=round(len(te) / n, 6),
                             test_checksum=cs))
            print(f"  {proto:<14} seed {seed}: train {len(tr):>7,}  "
                  f"test {len(te):>7,}  ({len(te)/n:.2%})  {cs}")

        if proto == "temporal" and len(seen) != 1:
            raise RuntimeError("temporal split is meant to be deterministic, but the "
                               "partitions differ between seeds")
        if proto == "temporal":
            print("  temporal split is identical across all seeds, as expected: "
                  "seed variance under this protocol is model stochasticity only")

    man = pd.DataFrame(rows)
    man_path = os.path.join(dest, "partitions_manifest.csv")
    man.to_csv(man_path, index=False)
    print(f"\nwrote {len(rows)} partition files and {man_path}")

    print("\ndistinct test partitions per protocol:")
    for proto in PROTOCOLS:
        k = man[man.protocol == proto].test_checksum.nunique()
        print(f"  {proto:<14} {k} distinct of {len(seeds)} seeds")
    return man


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--seeds", type=int, default=10)
    a, _ = p.parse_known_args()
    run(csv=a.csv, out=a.out, seeds=a.seeds)


if __name__ == "__main__":
    main()
