"""Conservative overlap matching for tiled nucleus instances.

    This is a research heuristic, not a proof of biological identity. Ambiguous
    overlaps remain separate and are counted in the audit rather than silently
    joining several nearby nuclei.
"""
from pathlib import Path
import numpy as np


class InstanceMerger:
    def __init__(self, directory, width, height, iou_threshold=.5, min_intersection=5):
        if not .5 <= iou_threshold < 1 or min_intersection < 1:
            raise ValueError("Invalid overlap matching thresholds")
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        self.canvas = np.lib.format.open_memmap(directory/"instances.npy", mode="w+", dtype="int32", shape=(height, width))
        self.coverage = np.lib.format.open_memmap(directory/"nuclei_coverage.npy", mode="w+", dtype="uint8", shape=(height, width))
        self.canvas[:] = 0; self.coverage[:] = 0
        self.next_id, self.votes = 1, {}
        self.threshold, self.minimum = iou_threshold, min_intersection
        self.matched, self.ambiguous = 0, 0

    def add(self, x, y, instances, type_probabilities=None):
        instances = np.asarray(instances)
        h, w = instances.shape
        if x < 0 or y < 0 or y+h > self.canvas.shape[0] or x+w > self.canvas.shape[1]:
            raise ValueError("Tile outside canvas")
        existing = self.canvas[y:y+h, x:x+w]
        overlap = self.coverage[y:y+h, x:x+w] > 0
        ids = np.unique(instances); ids = ids[ids > 0]
        candidates = []
        for local_id in ids:
            local = instances == local_id
            for global_id in np.unique(existing[local & overlap]):
                if global_id == 0:
                    continue
                old = existing == global_id
                intersection = np.count_nonzero(local & old & overlap)
                union = np.count_nonzero((local | old) & overlap)
                if intersection >= self.minimum and intersection/union > self.threshold:
                    candidates.append((intersection/union, int(local_id), int(global_id)))
        # Enforce unique matches in both directions; reject ambiguous candidates.
        mapping = {}
        for _, local_id, global_id in candidates:
            local_count = sum(c[1] == local_id for c in candidates)
            global_count = sum(c[2] == global_id for c in candidates)
            if local_count == global_count == 1:
                mapping[local_id] = global_id
            else:
                self.ambiguous += 1
        self.matched += len(mapping)
        for local_id in ids:
            local = instances == local_id
            global_id = mapping.get(int(local_id))
            if global_id is None:
                global_id = self.next_id; self.next_id += 1
            # Keep established ownership in conflicts, extend matching objects into gaps.
            writable = local & ((existing == 0) | (existing == global_id))
            existing[writable] = global_id
            if type_probabilities is not None and writable.any():
                votes = np.asarray(type_probabilities)[:, writable].sum(axis=1)
                self.votes[global_id] = self.votes.get(global_id, np.zeros_like(votes)) + votes
        self.coverage[y:y+h, x:x+w] = 1

    def finish(self, strip_height=256):
        """Stream geometry reduction without loading the slide mask into RAM."""
        stats = {}
        for y in range(0, self.canvas.shape[0], strip_height):
            strip = np.asarray(self.canvas[y:y+strip_height])
            yy, xx = np.nonzero(strip)
            if not len(xx):
                continue
            ids, inverse = np.unique(strip[yy, xx], return_inverse=True)
            counts = np.bincount(inverse)
            xs = np.bincount(inverse, weights=xx)
            ys = np.bincount(inverse, weights=yy+y)
            for index, object_id in enumerate(ids):
                values = stats.setdefault(int(object_id), [0., 0., 0.])
                values[0] += counts[index]; values[1] += xs[index]; values[2] += ys[index]
        records = []
        for object_id, (area, xs, ys) in sorted(stats.items()):
            votes = self.votes.get(object_id)
            records.append({"instance_id": object_id, "area_pixels": int(area),
                            "centroid_x": xs/area, "centroid_y": ys/area,
                            "type": int(votes.argmax()) if votes is not None else None})
        self.canvas.flush(); self.coverage.flush()
        return records, {"matched_overlaps": self.matched, "ambiguous_candidates": self.ambiguous,
                         "instance_count": len(records), "match_iou_threshold": self.threshold}
