"""Serialize RNG state using weights_only-compatible values."""
import random
import numpy as np
import torch
import torch.distributed as dist


def capture():
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [numpy_state[0], numpy_state[1].tolist(),
            int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def gather():
    state = capture()
    if not dist.is_initialized():
        return [state]
    states = [None]*dist.get_world_size()
    dist.all_gather_object(states, state)
    return states


def restore(states, rank, world):
    if len(states) != world:
        raise ValueError("RNG resume requires the original world size")
    state = states[rank]
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("Cannot restore GPU RNG on CPU")
        torch.cuda.set_rng_state(state["cuda"].cpu())
