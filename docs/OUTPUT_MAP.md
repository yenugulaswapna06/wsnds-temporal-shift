# Which output file backs which table or figure

Verified against `Paper1_Manuscript_Revised_24.docx` and the column headers of each
output file. Items marked **absent** are not in the archived run and must be
regenerated before the repository is cited as complete.

| Manuscript item | Source |
|---|---|
| Table 1 — reporting practice, 33 studies | `data/screening/WSNDS_Table1_Screening_Sheet.xlsx` |
| Table 2 — class distribution | computed from the dataset |
| Table 3 — protocol comparisons | `results/e1_aggregate_tests.csv` |
| Table 4 — macro-F1 by classifier | `results/table4_per_model.csv`, `results/e1_per_model_tests.csv` |
| Figure 1 — macro-F1 by classifier and protocol | `results/figures/fig1_protocol_by_model.{png,svg}` ← `e1_raw.csv` |
| Figure 2 — transfer gap by classifier | `results/figures/fig2_transfer_gap.{png,svg}` ← `e6_per_model_transfer_gap.csv` |
| Table 5 — detection/attribution decomposition | `results/e8_gap_decomposition.csv`, `results/e8_summary.csv` |
| Figure 3 — detection versus attribution | `results/figures/fig3_decomposition.{png,svg}` ← `e8_raw.csv` |
| Table 6 — per-class recall by protocol | `results/table5_per_class_recall.csv`, `results/e5_raw.csv` |
| Table 7 — Blackhole temporal recall by classifier | `results/e5_raw.csv` |
| Figure 4 — per-class recall and confusion | `results/figures/fig4_perclass_confusion.{png,svg}` ← `e5_raw.csv`, `e7_per_class_prf.csv` |
| Table 8a — confusion, random | `results/e7_confusion_random.csv` |
| Table 8b — confusion, temporal | `results/e7_confusion_temporal.csv` |
| Table 9 — Time ablation | `results/e2_ablation_summary.csv`, `results/e2_gap_tests.csv` |
| Table 10 — cut sensitivity | `results/e3_cut_summary.csv` for macro-F1 and class composition. **Macro-recall column absent** — produced by `E10_cut_and_accuracy.py`, not archived |
| Table 11 — per-class recall by cut | **absent** — `E10_cut_and_accuracy.py`, not archived |
| Table 12 — distributional shifts | `results/e4_ks_drift.csv`, `results/e4_ks_pairwise_diffs.csv` |
| Figure 5 — KS statistic and mean change | **source file absent** ← `e4_ks_drift.csv` |
| Table 13 — published results comparison | literature values from the screening sheet. **Accuracy column for the present study absent** — `E10_cut_and_accuracy.py` Part A |
| Figure 6 — reported accuracy across studies | **source file absent** ← Table 13 |

## Supporting outputs cited in the text but not tabulated

| File | Supports |
|---|---|
| `e9_gap_by_metric.csv` | Section 5.2 — balanced accuracy, gap +0.0010, p = 0.0039 |
| `e9_prevalence_check_{raw,summary}.csv` | Section 5.2 — prevalence invariance, MCC |
| `e8_attack_flagged_rate.csv` | Section 5.2 — residual Scheduling detection loss |
| `e7_flow_shift.csv`, `e7_misclassification_flows.csv` | Sections 5.3 and 5.6 — where Blackhole records go |
| `e7_prf_raw.csv` | Per-class precision/recall/F1 per seed; also the file that identified the companion-study class-list discrepancy |
| `e2b_per_class_time_{raw,summary}.csv` | Section 5.5 — per-class effect of removing Time |
| `e3_raw.csv`, `e3_class_composition_audit.csv` | Section 5.6 — cut sensitivity and its confound with class prevalence |
| `e8_preds/*.npz` | Cached `y_true`/`y_pred` for the balanced random forest, so Section 5.2 can be recomputed without refitting |

## Missing before release

1. Run `E10_cut_and_accuracy.py` and archive its outputs (Tables 10, 11, 13).
2. Regenerate Figures 5 and 6, and archive the PNG and vector pair.
3. Run `export_partitions.py` to produce the partition indices.
