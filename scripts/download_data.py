"""Download official Zenodo files with size/hash checks, or public Drive folders."""
import argparse
import hashlib
import os
from pathlib import Path
import requests
from histoscale.io import atomic_json

DRIVE = {"bcss": "1zqbdkQF8i5cEmZOGmbdQm-EP8dRYtvss", "nucls": "1eGlF9Dgu3WMEik4fqj0wJ13LKVufsfZ0"}


def zenodo(output):
    response = requests.get("https://zenodo.org/api/records/15179608", timeout=60)
    response.raise_for_status()
    record = response.json()
    atomic_json(output/"source_record.json", record)
    for item in record["files"]:
        filename = item["key"]
        if Path(filename).name != filename:
            raise ValueError("Unsafe remote filename")
        destination = output/filename
        algorithm, expected = item["checksum"].split(":", 1)
        if destination.exists():
            with destination.open("rb") as stream:
                actual = hashlib.file_digest(stream, algorithm).hexdigest()
            if destination.stat().st_size == item["size"] and actual == expected:
                continue
            raise ValueError(f"Existing corrupt archive: {destination}")
        temporary = destination.with_suffix(destination.suffix+".partial")
        digest = hashlib.new(algorithm)
        with requests.get(item["links"]["self"], stream=True, timeout=(30, 180)) as download:
            download.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in download.iter_content(1024*1024):
                    stream.write(chunk); digest.update(chunk)
        if temporary.stat().st_size != item["size"] or digest.hexdigest() != expected:
            raise ValueError(f"Archive integrity failed: {filename}")
        os.replace(temporary, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["her2", "bcss", "nucls"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    if args.dataset == "her2":
        zenodo(output)
    else:
        import gdown
        result = gdown.download_folder(id=DRIVE[args.dataset], output=str(output), quiet=False,
                                        remaining_ok=False)
        if result is None:
            raise RuntimeError("Drive transfer failed; use official browser download and preserve folder structure")
