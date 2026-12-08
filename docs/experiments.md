# Experimental protocol

No measured accuracy, Dice, speedup, or clinical performance is reported yet.
The supplied implementation report's example numbers are hypotheses, not results.

1. Download complete source releases, confirm licenses, and inspect annotations.
2. Freeze a combined case registry; audit shared TCGA identities across tasks.
3. Freeze label maps, sample units, physical resolution, and train/val/test manifests.
4. Run the prepared tests and a small train/validation smoke experiment.
5. Tune each baseline on training/validation data only. Freeze the selected model.
6. Evaluate once on the patient-held-out test set and export row-level predictions.
7. Repeat seeds and compute patient-clustered confidence intervals.
8. Run hardware comparisons with identical work and report quality alongside time.

`configs/experiments.yaml` tracks A1–A8 and systems comparisons. External nnU-Net,
HoVer-Net, StarDist and ResNet comparisons require their own reviewed integrations.
Do not claim those baselines ran merely because they appear in the experiment plan.

## Evidence requirements

Each run records config, seed, Git SHA, manifest hash, model parameter count, device,
PyTorch version, world size, effective batch, and SLURM job identifier. Evaluation
records checkpoint and manifest hashes. Supplement these with source release and
license IDs, normalization reference, checkpoint revision, cluster/network details,
driver versions, and raw `sacct`/GPU monitoring logs.

Tissue reporting excludes outside-ROI class 0 and classes absent from the union of
prediction and truth. Report per-class scores and the averaging convention. Nuclei
PQ uses strict IoU > 0.5 and requires fully annotated evaluation fields. Classification
AUROC is null when the cohort cannot support it. HER2 exact agreement and accuracy
are identical for identical samples and labels; do not report them as different
achievements. Patch-level metrics do not establish specimen-level performance.

## Systems experiments

For strong scaling, keep global batch, epochs, dataset, model, and optimizer schedule
fixed. Change the per-GPU batch when GPU count changes; ensure divisibility. Current
training drops incomplete batches, so verify equal sample counts across comparisons.
For weak scaling, retain per-GPU batch and explicitly report increased global work.
Record at least three repetitions, median and variation. Separate tiling, embedding,
training-plus-validation, and complete slide inference scopes.

The scaling CLI expects `scope,workload_hash,gpus,seconds,units`; the workload hash
must identify the common scientific workload, not a hardware-specific config file.
Run logs are written under `runs/`; publish curated, de-identified summaries only.
