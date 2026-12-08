"""Deterministic edge-covering tile coordinates in level pixels."""
def starts(length, size, overlap):
    if length <= 0 or size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid dimension, tile size, or overlap")
    values = list(range(0, max(1, length - size + 1), size - overlap))
    end = max(0, length - size)
    if values[-1] != end:
        values.append(end)
    return values


def coordinates(width, height, size=512, overlap=64):
    for y in starts(height, size, overlap):
        for x in starts(width, size, overlap):
            yield x, y, min(size, width - x), min(size, height - y)


def slide_shard(slides, rank, world_size):
    if not 0 <= rank < world_size:
        raise ValueError("Invalid shard")
    return sorted(slides)[rank::world_size]
