# Dataset acquisition and preparation

Raw archives, images, labels, patient manifests, and model weights are excluded
from Git. Local download state is recorded in `data/sources/`.

| Dataset | Role | Official source | Preparation status |
|---|---|---|---|
| BCSS | H&E semantic masks | [BCSS](https://github.com/PathologyDataScience/BCSS) | Metadata and paired samples acquired; full collection still required |
| NuCLS corrected single-rater | Nuclei supervision | [NuCLS](https://sites.google.com/view/nucls/single-rater) | Paired samples acquired; full collection and annotation conversion required |
| HER2-IHC-40x | Separate IHC task | [Zenodo record 15179608](https://zenodo.org/records/15179608) | See download receipt for archive completion |
| TCGA-BRCA | Whole-slide MIL | [GDC](https://portal.gdc.cancer.gov/) | Curated slide/label cohort not yet selected |
| Warwick HER2 | External IHC benchmark | [Challenge source](https://warwick.ac.uk/fac/cross_fac/tia/data/her2contest/) | Access and terms require review |

The Zenodo source record declares CC BY-SA 4.0. The NuCLS dataset site declares
CC0 1.0. BCSS repository code uses MIT; do not assume its code license licenses all
underlying TCGA imagery. Preserve source attribution and data-use conditions.
The original BCSS downloadable folder includes color-normalized RGB images. Those
images cannot serve as an untreated raw-stain control in a normalization ablation.

## Download commands for later

```bash
python scripts/download_data.py her2 --output data/raw
python scripts/download_data.py bcss --output data/raw/bcss
python scripts/download_data.py nucls --output data/raw/nucls
```

HER2 acquisition verifies the source MD5 and file size before renaming a partial
archive. The Drive helper stops on folder listing limits or access errors; a
partial folder must never be treated as the full release. Use official browser
downloads when Drive limits automated enumeration. No archive is extracted by
the download command. Confirm archive paths are safe before extracting.
The downloaded HER2 archives contain nested ZIP files with published `train` and
`test` partitions. Preserve those partitions; derive validation only from the
training partition using verified specimen IDs. Do not replace the source test
partition with a random split.

## Manifest contract

One row per patch for patch tasks; one row per slide for MIL/WSI tasks. Paths are
relative to repository root, and commands must run from that root.

| Column | Meaning |
|---|---|
| dataset | Stable source identifier |
| patient_id | Real case ID, never a random per-patch surrogate |
| slide_id | Source slide or specimen image ID |
| image_path | Existing image file path |
| stain | `HE` or `HER2_IHC` |
| split | `train`, `val`, or `test` |
| mask_path | Integer semantic mask for BCSS |
| instance_path | Single-channel instance IDs; background 0 |
| type_path | Single-channel type IDs 0..K-1; unknown 255 |
| valid_path | 0 for unknown supervision, positive for annotated pixels |
| label | Class index for HER2 or an explicitly defined MIL task |
| embedding_path | `.npy` tile-feature matrix for MIL |
| context_path, context_factor | Registered wider-field crop and its physical field ratio |
| tile_embedding_path | Single tile-vector `.npy` for foundation-conditioned segmentation |
| specimen_id | Verified specimen identifier for IHC aggregation |
| mpp_x, mpp_y | Physical scale, when verified |
| sha256 | Source image checksum, recommended |

BCSS retains original IDs 0..21. Zero is outside ROI and is ignored. Do not
silently turn it into background. NuCLS raw multi-channel masks must be interpreted
using the release's documentation and annotation quality tier before converting
to these three single-channel masks. The project does not guess that encoding.
The four nucleus types in the example configuration are a configurable experiment
choice, not an asserted official NuCLS taxonomy; define and save your mapping.

HER2 labels map `0, 1+, 2+, 3+` to integers `0, 1, 2, 3`. Obtain actual case IDs
and label units from source metadata before assigning partitions. Do not randomly
split patches belonging to the same specimen. MIL labels must be joined from
verified case metadata; H&E imagery does not supply an IHC score.

Validate the combined case registry before saving per-task files:

```bash
python scripts/prepare_manifest.py --inventory data/curated_inventory.csv --output data/manifests/combined_v1.csv
```

Use `--assign-splits` only for datasets without a required predefined split. Hash
splitting is stable and grouped, but not stratified and may yield an empty class
or partition in small cohorts. Review counts and site distributions before freezing.
