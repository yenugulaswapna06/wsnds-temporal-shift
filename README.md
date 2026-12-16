# Temporal distribution shift in ML intrusion detection for LEACH-based WSNs

Code and results for:

> Y. Swapna, T. Kamalraj and R. Balakrishna, "Detection Survives, Attribution Does
> Not: Temporal Distribution Shift in Machine-Learning Intrusion Detection for
> LEACH-Based Wireless Sensor Networks." [CONFIRM: venue, year, DOI once accepted]

The study evaluates six classifiers on the WSN-DS benchmark under three partitioning
protocols — stratified random, node-disjoint and chronological — over ten seeds, and
decomposes the resulting transfer gap into detection and attribution components.

## What is here

```
code/        the scripts that produced the results, unmodified
results/     every output file the scripts wrote, plus run_config.json
data/        dataset provenance; the dataset itself is NOT redistributed
docs/        mapping from output files to manuscript tables and figures
```

## Reproducing

The dataset is not included (see `data/DATASETS.md`). Obtain WSN-DS, then:

```bash
pip install -r requirements.txt
python code/wsnds_paper1_v3.py --csv /path/to/WSN-DS.csv --out ./results
python code/E7_confusion.py      --csv /path/to/WSN-DS.csv --out ./results
python code/E8_binary.py         --csv /path/to/WSN-DS.csv --out ./results
python code/E9_prevalence_check.py                          --out ./results
python code/E10_cut_and_accuracy.py --csv /path/to/WSN-DS.csv --out ./results
python code/E11_bimodality.py       --csv /path/to/WSN-DS.csv --out ./results
python code/export_partitions.py    --csv /path/to/WSN-DS.csv --out ./results
python code/make_figures.py                                 --out ./results
```

Every script exposes a `run()` entry point and tolerates notebook arguments, so each
can also be called directly from a Colab cell. The default paths in the source are the
Google Drive locations used for the original runs; `--csv` and `--out` override them.
Those defaults have deliberately not been edited, so that the released code is byte-
identical to the code that produced the published results.

Runtime: CPU only. No GPU is used or useful — the models are tree ensembles and linear
classifiers on a 374,661 x 15 matrix, and a GPU would sit idle. `wsnds_paper1_v3.py`
took about 3 hours 50 minutes on a two-core Colab CPU runtime: `run_config.json` is
written immediately after the data loads, and the last output of that script follows
3h50m later. Start times for `E7`, `E8` and `E9` were not recorded, so only their
completion times are known; the whole set of outputs archived here was written across a
single day. Expect the figure to move with the number of cores allocated.

## Recorded environment

`results/run_config.json` records what was captured at run time:

| Field | Value |
|---|---|
| Records | 374,661 |
| Seeds | 0–9 (10 runs) |
| Common classes | [0, 1, 3, 4] (Normal, Blackhole, Grayhole, Scheduling) |
| Subsampling | none |
| scikit-learn | 1.6.1 |

Python, numpy, pandas and scipy versions were **not** recorded at run time, and the
Colab runtime that produced the results has since been reimaged. They are therefore
unknown and are not reconstructed here. See `ENVIRONMENT.md`.

## Known gaps

These are stated plainly rather than papered over.

1. **Only partially re-run in a clean environment.** `E2_time_ablation` was re-executed in
   a fresh Colab session on 16 December 2026 and reproduced five of the six classifiers to
   floating-point precision (max difference 1.1e-16). Logistic regression differed by at
   most 6.9e-04 macro-F1: within either run its temporal score is identical across all ten
   seeds, the temporal partition being deterministic and the objective convex, so the
   residual reflects an iterative solver stopping at a tolerance rather than any
   seed-dependent behaviour. The rest of the pipeline has not been re-run this way. Doing
   so before release remains worthwhile: run on a small `--sample` and compare against
   `results/`.
2. **Environment partially unrecorded**, as above.
3. **Figure 6 is not computed.** Its nine accuracy values are transcribed from Table 13
   into a constant at the top of `fig6()` in `code/make_figures.py`. If Table 13 changes,
   that constant must change with it; nothing in the pipeline enforces the match.

## Licence

The code in this repository is released under the MIT Licence; see `LICENSE`. The
dataset carries its own terms and is not redistributed here; see `data/DATASETS.md`.

## Citation

See `CITATION.cff`.
