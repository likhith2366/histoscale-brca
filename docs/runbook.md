# Runbook for the later execution session

Nothing in this setup has trained a model, executed inference, installed dependencies,
or run tests. GitHub validation is manual-only, so publishing does not start jobs.

## Environment

Use Python 3.11 or 3.12. Install a compatible PyTorch/CUDA build for the target
machine, then install this package. Dependency ranges are declared in
`pyproject.toml`; there is no tested lockfile yet. Resolve and freeze exact versions
after checking the environment, rather than treating an invented lockfile as tested.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,wsi,foundation,download]'
python -m pytest -q
python -m pip freeze > requirements.lock
```

Windows is suitable for data preparation and single-device work. Prefer the Linux
cluster for NCCL DDP. The OpenSlide binary must support the source slide format.
Gated UNI/Virchow checkpoints need approved Hugging Face access; accept source
terms yourself and keep credentials outside the repository.

## Preparation and training

Complete the steps in [data.md](data.md). Update each config with verified manifest
paths, class counts, workers, and hardware settings. Use `amp: none` on unsupported
devices. Start with one epoch and a separate output directory for a smoke run.

```bash
python train.py --config configs/bcss.yaml
python train.py --config configs/nucls.yaml
python train.py --config configs/her2.yaml
python scripts/extract_features.py --manifest data/manifests/he_tiles.csv --encoder uni --revision UPSTREAM_COMMIT_SHA --output data/cache/uni
# Curate the one-row-per-slide MIL manifest from the generated sidecars first.
python train.py --config configs/mil.yaml
```

For Virchow, use `--encoder virchow`, a pinned revision, and `embedding_dim: 2560`.
`UPSTREAM_COMMIT_SHA` is intentionally a placeholder to replace with a verified
model revision. No model access or revision has been fabricated.

```bash
python evaluate.py --checkpoint runs/bcss_attention/best.pt --manifest data/manifests/bcss.csv --output runs/bcss_attention/test.json
python scripts/evaluate_nuclei.py --checkpoint runs/nucls_distance/best.pt --manifest data/manifests/nucls.csv --output runs/nucls_distance/test.json
python infer_wsi.py --slide data/raw/example.svs --checkpoint runs/bcss_attention/best.pt --output runs/slide_example --device cuda
```

## Cluster jobs

Create `logs/` before submitting. Adapt partition/account, resource syntax, CUDA
modules, and paths to cluster policy. No jobs have been submitted.

```bash
mkdir -p logs
sbatch slurm/prepare_array.sbatch
sbatch slurm/train_ddp.sbatch
sbatch slurm/infer_array.sbatch
```

Set array bounds and shard counts to the actual workload. Request only resources
you have. WSI inference currently restarts the slide after failure; epoch training
resume restores optimizer/scheduler and per-rank random state at epoch boundaries;
bitwise GPU reproducibility is not yet validated. Reuse neither
partial inference outputs nor stale embeddings without validating their provenance.

The [extended pipeline guide](extended_pipeline.md) documents the new preparation,
context/fusion, nuclei slide inference, calibration, and reporting commands.
