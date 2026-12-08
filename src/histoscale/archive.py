"""Bounded ZIP extraction with path traversal and symlink rejection."""
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def extract_zip(source, destination, max_bytes=50*1024**3):
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Extract into an empty destination")
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if sum(item.file_size for item in entries) > max_bytes:
            raise ValueError("Archive exceeds the configured expanded size limit")
        seen = set()
        for item in entries:
            raw = item.filename.replace("\\", "/")
            path = PurePosixPath(raw)
            if path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
                raise ValueError("Unsafe archive path")
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError("Archive symlinks are not permitted")
            target = (destination / Path(*path.parts)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Archive path escapes destination")
            key = str(target).casefold()
            if key in seen:
                raise ValueError("Duplicate or case-colliding archive paths")
            seen.add(key)
        destination.mkdir(parents=True, exist_ok=True)
        for item in entries:
            target = destination / Path(*PurePosixPath(item.filename.replace("\\", "/")).parts)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source_stream, target.open("xb") as sink:
                shutil.copyfileobj(source_stream, sink, length=1024*1024)
    return [str(destination / item.filename) for item in entries if not item.is_dir()]
