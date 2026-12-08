# Implementation status

This repository is an initial implementation based on the supplied HistoScale-BRCA
research specification. Code is written but runtime validation is intentionally
deferred. There are no trained weights, benchmark results, or completed experiments.

| Component | Implemented | Remaining validation/integration |
|---|---|---|
| Data contracts | Case grouping, manifest validation, deterministic splits | Full source curation, official split reconciliation |
| Preprocessing | QC, tiling, H&E stain normalization function | Train-only reference fit integration and resolution experiments |
| Tissue | Attention U-Net, context branch, CE + Dice, semantic WSI inference | True wider-field loader, FM-conditioned training, external baseline |
| Nuclei | Foreground/distance/type heads, masked loss, watershed, field PQ/count metrics | Raw NuCLS conversion, matched type metrics, cross-tile merging |
| Foundation/MIL | UNI/Virchow adapters, feature sidecars, gated/mean aggregation | Gated access, tested API versions, curated labels, patient aggregation |
| HER2 | Separate four-class CNN, ordinal loss, agreement metrics | Verified specimen mapping, calibration and specimen aggregation |
| HPC | DDP, BF16, checkpoints, CPU workers, SLURM arrays, scaling summary | Cluster runs, exact RNG recovery, performance measurements |
| Tests | Leakage, metrics, tiling/stitching, models, stain guards | All tests await execution |
| Documentation | Architecture, datasets, protocol, runbook | Update with measured evidence after execution |

Scope not implemented: omics extension, a graphical reviewer dashboard, complete
full-slide nucleus deduplication, calibrated clinical uncertainty, and external
baseline packages. These are explicit follow-up work, not hidden finished features.
