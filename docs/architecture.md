# Architecture

HistoScale-BRCA keeps tissue, nuclei, slide-label, and IHC supervision separate. Every
input is linked to a source dataset, patient, slide, stain, and immutable split.

```mermaid
flowchart TD
  A[Source images and verified labels] --> B[Canonical case registry and split audit]
  B --> C[QC and resolution-aware tiling]
  C --> D[H&E tiles]
  C --> E[HER2 IHC images]
  D --> F[Four-scale Attention U-Net]
  D --> G[Foreground + distance + nucleus type heads]
  D --> H[Frozen UNI or Virchow embeddings]
  H --> I[Gated attention or mean MIL]
  E --> J[CNN with categorical and ordinal loss]
  F --> K[Disk-backed semantic masks]
  G --> L[Watershed instances and field counts]
  I --> M[Slide probabilities]
  J --> N[0 / 1+ / 2+ / 3+ probabilities]
  K --> O[Evaluation and provenance JSON]
  L --> O
  M --> O
  N --> O
```

## Data contracts

`manifest.py` is the boundary between acquisition and modeling. BCSS and NuCLS
share TCGA patients, so TCGA case identifiers are canonical across dataset names.
Other identifiers are namespaced by source. Audit combined manifests before
separating tasks. Prescribed source splits take precedence over generated splits.

`datasets.py` uses nearest-neighbor mask resizing and synchronized horizontal
flips. It does not infer patient identity or a target label from directory order.
Nuclei supervision requires an explicit validity mask for incomplete annotations.

## Model design

The segmentation network has five encoder stages, four attention-gated decoder
stages, and an optional low-resolution context branch. The default context is a
downsampled view of the same field. A truly wider physical context requires a
registered crop supplied to `forward`; the default training loader does not yet
supply it. Tile-vector conditioning is implemented in the model, but requires an
extended loader/training call before the foundation-fusion ablation can run.

The nuclei reference is a distance-head network, not an implementation of HoVer-Net
or StarDist. Watershed separates touching objects. Type labels are supervised only
on known nuclei. Full-slide border merging and matched nucleus-type evaluation
remain integration work; current nuclei evaluation is by completely annotated field.

MIL consumes `[tiles, features]` arrays, with one slide per batch. UNI uses a
1024-dimensional vector; the original Virchow concatenates class token and mean
patch token into 2560 dimensions. Set the MIL configuration accordingly. Attention
weights describe model aggregation and are not validated causal explanations.

The HER2 CNN outputs four categories and uses an ordinal penalty alongside cross
entropy. A patch prediction is not automatically a specimen score. Specimen
aggregation needs verified specimen IDs and an independently evaluated protocol.

## Distributed execution

One process per GPU uses DDP; training uses a distributed sampler. Validation is
sharded without padding, evaluates the underlying module, and reduces loss totals.
Checkpoint writes occur on rank zero. Current resume restores epoch, weights,
optimizer and scheduler, but not each rank's random-number state; it is an epoch
restart, not bitwise recovery. Whole-slide semantic inference partitions complete
slides through job arrays and uses disk-backed probability blending.

The stitcher needs approximately `4 * (classes + 1) * width * height` bytes of
scratch space. Choose a suitable pyramid level and storage allocation. Pixels
without accepted tile coverage use 255, not a tissue class.
