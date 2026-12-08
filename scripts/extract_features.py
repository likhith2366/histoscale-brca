import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from histoscale.foundation import encode, load_encoder
from histoscale.io import atomic_json, sha256
from histoscale.manifest import read_manifest


def main(args):
    frame = read_manifest(args.manifest)
    if not (frame.stain == "HE").all():
        raise ValueError("Foundation feature pipeline requires H&E tiles")
    model, transform = load_encoder(args.encoder, args.revision, args.device)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    for (dataset, slide), rows in frame.groupby(["dataset", "slide_id"], sort=True):
        import hashlib
        key = hashlib.sha256(f"{dataset}:{slide}".encode()).hexdigest()[:24]
        target = output/f"{key}.npy"
        if target.exists():
            raise FileExistsError(f"Refusing stale cache reuse: {target}")
        batches = []
        for start in range(0, len(rows), args.batch_size):
            images = []
            for path in rows.iloc[start:start+args.batch_size].image_path:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            batches.append(encode(model, torch.stack(images).to(args.device), args.encoder).cpu().numpy())
        temporary = target.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.save(stream, np.concatenate(batches), allow_pickle=False)
        temporary.replace(target)
        atomic_json(target.with_suffix(".json"), {"dataset": dataset, "slide_id": slide,
                    "encoder": args.encoder, "revision": args.revision, "transform": str(transform),
                    "manifest_sha256": sha256(args.manifest), "embedding_sha256": sha256(target),
                    "tiles": rows.image_path.tolist(), "shape": list(np.load(target, mmap_mode="r").shape)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--encoder", choices=["uni", "virchow"], required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
