"""Validate one pinned official HDF5 before running the policy or simulator."""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_SIZE = 508779600
EXPECTED_SHA256 = "ff6f26121653c77280eb40a38773a74141c11a8509f3466058cb56dd2cc60ead"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path):
    if path.stat().st_size != EXPECTED_SIZE or file_hash(path) != EXPECTED_SHA256:
        raise ValueError("input does not match the pinned LIBERO-Spatial task 0 demonstration")
    metadata = inspect_hdf5(path)
    return {"type": "validated_offline_demonstration", "file_sha256": EXPECTED_SHA256, **metadata}


def inspect_hdf5(path):
    import h5py
    import numpy as np
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        demo = data["demo_0"]
        actions = demo["actions"]
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < 10:
            raise ValueError("expected a full demonstration with seven-dimensional actions")
        sample = actions[:10]
        if not np.isfinite(sample).all():
            raise ValueError("nonfinite action in the first history window")
        obs = demo["obs"]
        shapes = {}
        for key in ("agentview_rgb", "eye_in_hand_rgb", "joint_states", "gripper_states"):
            array = obs[key]
            if len(array) != len(actions):
                raise ValueError("observation length mismatch: " + key)
            if key.endswith("_rgb") and (array.shape[1:] != (128, 128, 3) or array.dtype != np.uint8):
                raise ValueError("unexpected RGB size or type: " + key)
            shapes[key] = {"shape": list(array.shape), "dtype": str(array.dtype)}
        return {"demos_in_file": len([k for k in data if k.startswith("demo_")]), "demo": "demo_0",
                "action_shape": list(actions.shape), "action_dtype": str(actions.dtype), "observations": shapes,
                "first_action_sequence_sha256": hashlib.sha256(sample.tobytes(order="C")).hexdigest(),
                "contains_sim_states": "states" in demo, "observation_keys": sorted(obs.keys())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    print(json.dumps(inspect(parser.parse_args().file), indent=2))
