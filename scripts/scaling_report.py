"""Compare like-for-like benchmark records; refuse incompatible workloads."""
import argparse
import pandas as pd
from histoscale.io import atomic_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="scope,workload_hash,gpus,seconds,units")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    required = {"scope", "workload_hash", "gpus", "seconds", "units"}
    if not required.issubset(frame) or frame.empty:
        raise ValueError("Missing benchmark fields")
    if len(frame.groupby(["scope", "workload_hash", "units"])) != 1:
        raise ValueError("Strong scaling requires identical scope, work fingerprint, and unit count")
    if (frame[["gpus", "seconds", "units"]] <= 0).any().any():
        raise ValueError("Benchmark values must be positive")
    medians = frame.groupby("gpus").seconds.median()
    if 1 not in medians:
        raise ValueError("One-GPU baseline required")
    rows = [{"gpus": int(gpus), "median_seconds": float(seconds),
             "speedup": float(medians[1]/seconds), "efficiency": float(medians[1]/seconds/gpus),
             "gpu_hours": float(gpus*seconds/3600), "units_per_second": float(frame.units.iloc[0]/seconds),
             "repetitions": int((frame.gpus == gpus).sum())} for gpus, seconds in medians.items()]
    atomic_json(args.output, {"scope": str(frame.scope.iloc[0]), "workload_hash": str(frame.workload_hash.iloc[0]), "runs": rows})
