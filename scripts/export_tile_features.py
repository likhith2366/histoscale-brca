"""Split cached slide features into indexed tile vectors for segmentation fusion."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from histoscale.io import sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.sidecar)
    with path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    matrix_path = path.with_suffix(".npy")
    if sha256(matrix_path) != metadata["embedding_sha256"]:
        raise ValueError("Feature checksum mismatch")
    features = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    if len(features) != len(metadata["tiles"]):
        raise ValueError("Tile/embedding index mismatch")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    rows = []
    for index, (tile, vector) in enumerate(zip(metadata["tiles"], features)):
        target = output/f"{index:08d}.npy"
        np.save(target, vector, allow_pickle=False)
        rows.append({"image_path": tile, "tile_embedding_path": target.as_posix(),
                     "encoder": metadata["encoder"], "revision": metadata["revision"]})
    pd.DataFrame(rows).to_csv(output/"tile_features.csv", index=False)
