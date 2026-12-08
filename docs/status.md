# Implementation status

This repository is an initial implementation based on the supplied HistoScale-BRCA
research specification. Code is written but runtime validation is intentionally
deferred. There are no trained weights, benchmark results, or completed experiments.

| Component | Implemented | Remaining validation/integration |
|---|---|---|
| Data contracts | Case grouping, manifest validation, dataset audits, bounded archive extraction, BCSS pairing | Full source curation, official split reconciliation |
| Preprocessing | Paired ROI tiling, WSI QC, registered context, frozen training-only stain references | Physical-scale and stain robustness validation |
| Tissue | Attention U-Net, wider-context and cached-vector training, CE + Dice, semantic WSI inference | Foundation-conditioned WSI encoder integration, external baseline |
| Nuclei | Explicit channel converter, masked training, watershed, field PQ, matched type F1, slide overlap reconciliation | Verify release-specific channel mapping and coverage; validate merge heuristic |
| Foundation/MIL | Encoder adapters, cached features, label joins, tile-vector export, attention export, patient aggregation | Gated access, tested API versions, curated labels |
| HER2 | Four-class CNN, ordinal loss, validation-only calibration, specimen aggregation and review flags | Verified specimen mapping; fit and validate actual calibration/aggregation |
| HPC | DDP, BF16, atomic checkpoints, per-rank RNG restore, CPU arrays, scaling summary | Cluster runs, deterministic recovery checks, performance measurements |
| Reporting | Static HTML evidence reports and semantic overlays | Render and inspect outputs after execution |
| Tests | Leakage, metrics, stitching, model inputs, conversion, archive safety, calibration, RNG, report escaping | All tests await execution |
| Documentation | Architecture, datasets, protocol, expanded execution guide | Update with measured evidence after execution |

Scope not implemented: optional omics extension, an interactive reviewer dashboard,
external baseline packages, clinical validation, and guaranteed exact full-slide
nucleus identity. Slide merging is an auditable overlap heuristic; calibration
code alone does not establish reliable clinical uncertainty. These remain explicit
follow-up work, not hidden finished features.
