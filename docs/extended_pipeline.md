# Extended pipeline: commands for the later execution session

All commands here are prepared, not executed. Replace example paths with verified
source paths. Start with tests and a small cohort before allocating cluster jobs.

## 1. Extract and curate source records

```bash
python scripts/extract_archive.py --archive data/raw/her2-ihc-40x-patch.zip --output data/processed/her2_outer
python scripts/build_bcss_inventory.py --images data/raw/bcss/rgbs_colorNormalized --masks data/raw/bcss/masks --output data/bcss_inventory.csv
```

HER2 extraction leaves nested train/test ZIPs intact. Extract them separately into
new directories and preserve the published partition. Do not infer specimen IDs
from class folder names. The BCSS inventory deliberately has no inferred split;
join the official case partition, or use grouped split assignment only when the
experimental protocol permits it. The downloaded BCSS images are already normalized,
so obtain raw imagery before claiming a raw-versus-normalized experiment.

```bash
python scripts/prepare_manifest.py --inventory data/bcss_inventory_with_splits.csv --output data/manifests/bcss_rois.csv
python scripts/tile_regions.py --manifest data/manifests/bcss_rois.csv --output data/processed/bcss_tiles --size 256 --overlap 32
python scripts/audit_dataset.py --manifests data/processed/bcss_tiles/manifest.csv --output reports/bcss_audit.json --check-hashes
```

Set `configs/bcss.yaml`'s manifest to the generated tile manifest. Tiling preserves
the original pixel resolution instead of shrinking an entire large ROI to one
256-pixel sample. Source case/split metadata is copied to every tile. Audit the
combined cross-dataset case registry before training separate tasks.

For a stain-normalization experiment, fit a reference against the **exact final
manifest used for training**:

```bash
python scripts/fit_stain_reference.py --manifest data/processed/bcss_tiles/manifest.csv --image data/processed/bcss_tiles/CHOSEN_TRAIN_TILE.png --output configs/stain_reference.json
```

Add `preprocessing: {stain_reference: configs/stain_reference.json}` to the run
config. The reference file includes source hashes and training membership. Its
values are embedded into checkpoints so evaluation can reproduce preprocessing.
Do not fit a reference using validation/test images.

## 2. Wider-field segmentation and foundation fusion

```bash
python scripts/tile_regions.py --manifest data/manifests/bcss_rois.csv --output data/processed/bcss_context --size 256 --overlap 32 --context-factor 2
python train.py --config configs/bcss_context.yaml
```

Context tiles must lie completely inside the source ROI; edge candidates without
real wider tissue are excluded. WSI tiling also supports `--context-factor 2` and
uses white compositing outside slide bounds. The config's context factor must match
the manifest. Do not compare ablations on different test samples without explicitly
reporting that difference; use the shared eligible subset.

For foundation fusion, extract features from the same tiles that will be supplied
to the segmentation model, then export each slide's vectors:

```bash
python scripts/extract_features.py --manifest data/manifests/he_tiles.csv --encoder uni --revision UPSTREAM_COMMIT_SHA --output data/cache/uni
python scripts/export_tile_features.py --sidecar data/cache/uni/SLIDE_KEY.json --output data/cache/uni_tiles/SLIDE_KEY
```

Join the resulting `tile_features.csv` to the segmentation manifest on the exact
`image_path`, requiring one-to-one matches. Set `tile_embedding_path` in the final
manifest and use `configs/bcss_uni.yaml`. Cached features require `augment: false`.
Keep foundation preprocessing, input image content, and stain experiments consistent;
rebuild embeddings if source images change. There is no trained foundation-fusion
result yet. Full-slide semantic inference currently refuses conditioned checkpoints
because an online per-tile encoder integration remains outstanding.

## 3. Explicit nuclei annotation conversion

The converter does not guess NuCLS mask channels. Review the source release's
encoding and supply a JSON layout with these fields:

```json
{
  "semantic_channel": 0,
  "instance_channels": [{"index": 1, "multiplier": 1}],
  "type_map": {"4": 0},
  "ignore_semantic_codes": []
}
```

**This is a synthetic schema example, not an asserted NuCLS encoding or taxonomy.**
Replace all values with the reviewed source definitions. If IDs span multiple
channels, specify their actual integer multipliers. The input inventory includes
`source_mask_path`, `coverage_path`, and normal case/image/split fields. Coverage is
an independently reviewed 2D map: positive means annotated, zero means unknown.
Objects touching unknown coverage are excluded from supervised pixels as a whole.
Do not make an all-positive coverage image unless the field is fully annotated.

```bash
python scripts/convert_nuclei_masks.py --inventory data/nucls_reviewed_inventory.csv --layout configs/nucls_reviewed_layout.json --output data/processed/nucls_converted
python scripts/audit_dataset.py --manifests data/processed/nucls_converted/manifest.csv --output reports/nucls_audit.json
python train.py --config configs/nucls.yaml
```

Update the nuclei config's manifest and `model.types` to the saved mapping. Field
evaluation requires complete coverage and reports PQ/count error plus type macro-F1
on matched nuclei. Matched type F1 is not an end-to-end detection-and-type score.

```bash
python infer_nuclei_wsi.py --slide data/raw/example.svs --checkpoint runs/nucls_distance/best.pt --output runs/nuclei_slide --device cuda
```

Outputs include a disk-backed instance map, coverage mask, centroids, types, merge
counts, and density only when physical scale is available. Coordinates are in the
selected pyramid level. Match resolution to training and validate tile-border cases.
Overlap matching uses strict IoU and a minimum intersection; ambiguous matches are
audited. Earlier pixel ownership wins conflicts. This can undercount or duplicate
objects in difficult borders and must be evaluated before scientific claims.

## 4. MIL and classification aggregation

```bash
python scripts/build_mil_manifest.py --labels data/curated_slide_labels.csv --features data/cache/uni --output data/manifests/mil.csv
python train.py --config configs/mil.yaml
python scripts/export_mil_attention.py --checkpoint runs/mil_uni/best.pt --sidecar data/cache/uni/SLIDE_KEY.json --output runs/mil_uni/attention.json
```

The label table needs the standard manifest fields and a real `label`, with one row
per dataset/slide. Feature joins require an exact one-to-one match and one encoder
revision/preprocessing fingerprint. Attention export preserves the deterministic
evaluation subsample's tile indices and paths. These weights are explanatory aids,
not proof of causal tissue relevance.

Evaluation writes logits and probabilities. Fit temperature on validation exports,
then apply only to disjoint test cases from the same checkpoint and task:

```bash
python evaluate.py --checkpoint runs/her2_cnn/best.pt --manifest data/manifests/her2.csv --split val --output runs/her2_cnn/val.json
python scripts/calibrate.py --evaluation runs/her2_cnn/val.json --fit --output runs/her2_cnn/temperature.json
python evaluate.py --checkpoint runs/her2_cnn/best.pt --manifest data/manifests/her2.csv --split test --output runs/her2_cnn/test.json
python scripts/calibrate.py --evaluation runs/her2_cnn/test.json --calibrator runs/her2_cnn/temperature.json --output runs/her2_cnn/test_calibrated.json
python scripts/aggregate_predictions.py --evaluation runs/her2_cnn/test_calibrated.json --unit specimen_id --output runs/her2_cnn/specimens.json
```

`specimen_id` must be present and verified in the evaluation manifest. Conflicting
within-specimen labels cause an error. Mean probability is an explicit research
baseline, not a validated clinical scoring rule. The output includes patient-clustered
accuracy intervals, Brier/ECE measures and configurable review flags. The default
0.7 review threshold is a starting setting, not a validated operating point. Category
2 is always flagged for review in the HER2 aggregation output. Reassess calibration
at the final aggregation unit; patch calibration does not transfer automatically.

## 5. Evidence reports and overlays

```bash
python scripts/render_report.py --evaluations runs/bcss_attention/test.json runs/her2_cnn/specimens.json --output reports/experiment.html
python scripts/render_overlay.py --image data/example_region.png --mask data/example_mask.npy --output reports/overlay.png
```

The HTML report is a local static artifact generated solely from supplied evaluation
JSON. It escapes labels and does not upload data or depend on external scripts.
Overlay input must have the same pixel geometry as the mask. Inspect rendered outputs
before publication. No reports or overlays have been generated in this setup session.

## Recovery and compatibility

New checkpoints include per-rank RNG states and the training manifest hash. Resume
requires the same config, world size, and frozen manifest. Old initial-format
checkpoints without this metadata cannot resume; they can be loaded as weights in a
separately configured experiment. Mid-epoch recovery and bitwise GPU determinism are
not promised. All existing CLI entry points remain, with stronger checks for invalid
inputs and accidental overwrites.
