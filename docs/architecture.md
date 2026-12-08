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
registered crop supplied through `context_path` and `context_factor` in the manifest.
The loader and training/evaluation paths now accept these crops. Tile-vector
conditioning accepts a `tile_embedding_path` for each image. Cached vectors require
augmentation to be disabled so the vector corresponds to the actual input field.
Use `tile_regions.py` to preserve the native resolution of large annotated ROIs.

The nuclei reference is a distance-head network, not an implementation of HoVer-Net
or StarDist. Watershed separates touching objects. Type labels are supervised only
on known nuclei. Field evaluation includes type macro-F1 on IoU-matched objects;
missed objects are accounted for separately by detection/PQ metrics. Slide inference
uses one-to-one overlap matching, tracks ambiguous candidates, and preserves earlier
pixel ownership in conflicts. This heuristic needs visual and quantitative border
validation; it cannot guarantee that every biological nucleus has exactly one ID.

MIL consumes `[tiles, features]` arrays, with one slide per batch. UNI uses a
1024-dimensional vector; the original Virchow concatenates class token and mean
patch token into 2560 dimensions. Set the MIL configuration accordingly. Attention
weights describe model aggregation and are not validated causal explanations.

The HER2 CNN outputs four categories and uses an ordinal penalty alongside cross
entropy. A patch prediction is not automatically a specimen score. Specimen
aggregation uses an explicit mean-probability baseline and requires verified specimen
IDs and consistent within-specimen labels. Temperature scaling is fitted only on
validation exports and refuses patient overlap with test cases. Report calibration
again after aggregation; patch calibration does not imply specimen calibration.

## Distributed execution

One process per GPU uses DDP; training uses a distributed sampler. Validation is
sharded without padding, evaluates the underlying module, and reduces loss totals.
Checkpoint writes occur on rank zero. Current resume restores epoch, weights,
optimizer, scheduler, and each rank's Python/NumPy/PyTorch/CUDA random-number state.
Resume checks the original world size and manifest hash. This supports epoch-boundary
recovery; bitwise GPU determinism and mid-epoch restart are not guaranteed. Whole-slide semantic inference partitions complete
slides through job arrays and uses disk-backed probability blending.

The stitcher needs approximately `4 * (classes + 1) * width * height` bytes of
scratch space. Choose a suitable pyramid level and storage allocation. Pixels
without accepted tile coverage use 255, not a tissue class.
