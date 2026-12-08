"""Instance targets and watershed postprocessing for explicitly annotated pixels."""
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def distance_targets(instances):
    result = np.zeros(instances.shape, dtype=np.float32)
    for instance in np.unique(instances):
        if instance == 0:
            continue
        mask = instances == instance
        distance = distance_transform_edt(mask)
        result[mask] = distance[mask] / max(float(distance.max()), 1)
    return result


def separate(foreground, distance, threshold=0.5, min_distance=4, min_area=10):
    mask = foreground >= threshold
    peaks = peak_local_max(distance, labels=mask, min_distance=min_distance, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for index, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = index
    # Ensure every connected foreground component has a marker.
    connected, count = label(mask)
    for component in range(1, count+1):
        region = connected == component
        if not np.any(markers[region]):
            y, x = np.unravel_index(np.argmax(np.where(region, distance, -1)), mask.shape)
            markers[y, x] = markers.max() + 1
    result = watershed(-distance, markers, mask=mask)
    for instance in np.unique(result):
        if instance and np.sum(result == instance) < min_area:
            result[result == instance] = 0
    return result.astype(np.int32)


def counts_and_density(instances, mpp_x=None, mpp_y=None):
    count = int(np.count_nonzero(np.unique(instances)))
    area = None
    if mpp_x is not None and mpp_y is not None:
        if min(mpp_x, mpp_y) <= 0:
            raise ValueError("MPP must be positive")
        area = instances.size * mpp_x * mpp_y / 1e6
    return {"count": count, "field_area_mm2": area, "density_per_mm2": count/area if area else None}
