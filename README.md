# HistoScale-BRCA

**Multi-scale breast pathology research with reproducible data handling and GPU-cluster execution.**

HistoScale-BRCA connects H&E tissue segmentation, nuclei instance analysis,
whole-slide multiple-instance learning, and a separate HER2 immunohistochemistry
branch. It is organized around patient-held-out experiments and traceable artifacts.

**Status:** initial implementation; code and tests are written but have not been
executed. No trained models or measured performance claims are included. This is
research software, not a clinical diagnostic system.

## Research tracks

| Track | Model | Outputs |
|---|---|---|
| Tissue | Four-scale Attention U-Net with optional context | Semantic masks, class Dice and IoU |
| Nuclei | Foreground, distance, and type heads | Watershed instances, field PQ and counts |
| Whole slide | UNI or Virchow features with gated attention MIL | Slide probabilities and aggregation weights |
| HER2 IHC | CNN with categorical and ordinal objectives | Four score categories, exact agreement and weighted kappa |
| Systems | CPU tiling, DDP, BF16, SLURM arrays | Provenance, timing and scaling summaries |

H&E and HER2 IHC are separate input contracts. An H&E prediction is not a measured
IHC score. The HER2 2+ category is equivocal; predictions do not establish treatment
eligibility. Patient identity is audited across BCSS and NuCLS to prevent shared
TCGA cases crossing evaluation partitions.

## Architecture

```mermaid
flowchart LR
  A[Images + source labels] --> B[Case registry / immutable splits]
  B --> C[QC / resolution-aware tiling]
  C --> D[H&E tissue network]
  C --> E[H&E nuclei network]
  C --> F[H&E foundation features + MIL]
  C --> G[Separate HER2 IHC network]
  D --> H[Masks / instances / probabilities]
  E --> H
  F --> H
  G --> H
  H --> I[Held-out metrics + provenance + timing]
```

See [architecture](docs/architecture.md) for tensor contracts, context limitations,
disk requirements, and distributed execution details.

## Repository map

```text
configs/                 Baseline settings and ablation plan
src/histoscale/           Data contracts, models, losses, metrics, DDP, stitching
scripts/                 Downloads, manifests, tiling, features, nuclei evaluation
slurm/                   CPU arrays, DDP training, slide inference arrays
tests/                   Prepared correctness tests; not yet run
docs/                    Architecture, datasets, protocol, status and runbook
data/sources/            Public source metadata and acquisition receipts
data/raw/                Local datasets; excluded from Git
reports/                 Evidence ledger template
train.py                 Config-driven training
evaluate.py              Frozen-checkpoint held-out evaluation
infer_wsi.py             Streaming semantic whole-slide inference
```

## Start here when ready to run

Python 3.11–3.12 is recommended. Review the [runbook](docs/runbook.md) before execution.
All commands below are provided for the later run session; they have not been run.

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -e '.[dev,wsi,foundation,download]'
python -m pytest -q
```

Download and curate source datasets using [the data guide](docs/data.md). Construct
and freeze manifests with real patient identifiers and verified labels. The sample
images are inspection examples, not a training or evaluation cohort.

```bash
python scripts/prepare_manifest.py --inventory data/curated_inventory.csv --output data/manifests/combined_v1.csv
python train.py --config configs/bcss.yaml
python evaluate.py --checkpoint runs/bcss_attention/best.pt --manifest data/manifests/bcss.csv --output runs/bcss_attention/test.json
```

Update the paths in configs to your curated per-task manifests. For a compatible
four-GPU Linux machine:

```bash
torchrun --standalone --nproc-per-node=4 train.py --config configs/bcss.yaml
```

The configured batch size is **per GPU**. Hold the global batch fixed when comparing
strong scaling. SLURM templates are examples requiring cluster-specific settings.

## Data and models

- [BCSS](https://github.com/PathologyDataScience/BCSS): original semantic labels;
  class 0 is ignored outside-ROI tissue.
- [NuCLS](https://sites.google.com/view/nucls/single-rater): nuclei annotations;
  annotation validity and quality tiers must be preserved.
- [HER2-IHC-40x](https://zenodo.org/records/15179608): stain-specific dataset;
  source record and verified acquisition receipts are retained locally.
- [TCGA/GDC](https://portal.gdc.cancer.gov/): optional curated whole-slide cohort
  with independently verified slide targets.
- [UNI](https://github.com/mahmoodlab/UNI) and
  [Virchow](https://huggingface.co/paige-ai/Virchow): optional gated feature backbones,
  subject to their own terms and access approval.

Raw datasets and model weights are not redistributed in this repository. Dataset
licenses are independent of project code. Source attribution is retained.
Both HER2 archives (3.16 GB combined) are downloaded locally and verified against
source checksums. BCSS and NuCLS currently contain two paired samples each, not
the full collections. See [acquisition status](data/sources/download_status.json).

## Reproducibility and evidence

Runs capture config, Git SHA, manifest hash, seed, device, effective batch, SLURM job
ID, epoch losses and checkpoints. Evaluation exports prediction records and hashes.
The [experiment protocol](docs/experiments.md) specifies patient-clustered uncertainty,
baseline comparisons, and consistent timing scopes.

The [extended pipeline guide](docs/extended_pipeline.md) covers paired ROI tiling,
registered wider-field context, cached foundation fusion, explicit nuclei annotation
conversion, overlap reconciliation, specimen aggregation, temperature calibration,
and HTML evidence reports. The [status matrix](docs/status.md) distinguishes written
implementations from source-data curation and validation still required. Dependency
ranges are supplied; a tested lockfile will be generated after environment validation.
GitHub Actions is manual-only and does not execute on push.

No numerical improvement from the planning report is presented as an achieved result.
Populate the [evidence ledger](reports/evidence_ledger.csv) only from saved evaluations
and raw timing logs. Contributions should include a precise task, a reproducible
configuration, and tests or documented validation appropriate to the change.

Original project code is released under the [MIT license](LICENSE). Third-party
data and pretrained models retain their own licenses.
