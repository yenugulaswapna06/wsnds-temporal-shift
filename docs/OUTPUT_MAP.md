# Which output file backs which table or figure

Verified against `Paper1_Manuscript_Revised_38.docx` and the column headers of each
output file. Every manuscript table and figure now has an archived source; the one
exception is noted in the Figure 6 row, whose values are transcribed rather than read
from a file.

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
| Table 6 — attribution and detection loss, all six classifiers | `results/e8_gap_decomposition.csv` (attribution column), `results/e8b_binary_gap_by_model.csv` (detection column and p) |
| Table 7 — per-class recall by protocol | `results/table5_per_class_recall.csv`, `results/e5_raw.csv` |
| Table 8 — Blackhole temporal recall by classifier | `results/e5_raw.csv` |
| Figure 4 — per-class recall and confusion | `results/figures/fig4_perclass_confusion.{png,svg}` ← `e5_raw.csv`, `e7_per_class_prf.csv` |
| Table 9a — confusion, random | `results/e7_confusion_random.csv` |
| Table 9b — confusion, temporal | `results/e7_confusion_temporal.csv` |
| Table 10 — Time ablation | `results/e2_ablation_summary.csv`, `results/e2_gap_tests.csv` |
| Table 11 — cut sensitivity | `results/e3_cut_summary.csv` (macro-F1, class composition), `results/e10_cut_summary.csv` (macro-recall), `results/e10_cut_raw.csv` (per seed) |
| Table 12 — per-class recall by cut | `results/e10_cut_per_class_summary.csv`, `results/e10_cut_per_class_raw.csv` |
| Table 13 — distributional shifts | `results/e4_ks_drift.csv`, `results/e4_ks_pairwise_diffs.csv` |
| Figure 5 — KS statistic and mean change | `results/figures/fig5_feature_drift.{png,svg}` ← `e4_ks_drift.csv` |
| Table 14 — published results comparison | literature values from the screening sheet; accuracy for the present study from `results/e10_accuracy_summary.csv` and `results/e10_accuracy_raw.csv` |
| Figure 6 — reported accuracy across studies | `results/figures/fig6_published_accuracy.{png,svg}`. Values are **transcribed from Table 14** into a constant in `fig6()`, not read from a file |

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
| `e8_preds/*.npz` | Cached `y_true`/`y_pred` for all six classifiers under every protocol and seed, 180 files, so Section 5.2 can be recomputed without refitting |
| `e8b_binary_balacc_raw.csv` | Section 5.2 — binary balanced accuracy and MCC per model, protocol and seed, computed from the cached predictions |
| `partitions/*.npz`, `partitions/partitions_manifest.csv` | Exact train/test indices for every protocol and seed, with per-partition checksums; the temporal partition is identical across all ten seeds |
| `e11_cut060_per_seed.csv`, `e11_cut060_blackhole_flow.csv` | Section 5.6 — the two-mode behaviour at cut 0.60, and where Blackhole records go in each mode |
| `e11_time_temporal_per_seed.csv`, `e11_time_blackhole_flow.csv` | Section 5.5 — Blackhole recall with and without Time, and the variance that including Time introduces |
| `e12_forwarding_distributions.csv`, `e12_class_separability.csv`, `e12_forwarding_histograms.csv` | Section 5.7 — the direct test of the convergence account. Forwarding ratio r = Data_Sent_To_BS / DATA_R for Blackhole and Grayhole either side of the cut, with KS distance and Bhattacharyya coefficient per period |
| `e12b_attribution_locus_{raw,summary}.csv` | Section 5.7 — Blackhole recall split by whether the record carries a forwarding observation, computed from `e8_preds/` and `partitions/` without refitting |
| `e13_prevalence_reweight_{raw,summary}.csv`, `e13_prevalence_tests.csv` | Section 5.2 — the temporal test partition reweighted to the random partition's class proportions, separating the label-prior shift from the feature shift |

## Missing before release

1. A clean-room re-run on a small `--sample` to confirm the released code reproduces
   the archived outputs.
2. Venue, year and DOI in `README.md` and `CITATION.cff` once the paper is accepted.
3. Wall-clock runtime of the original full run, in `README.md`.
