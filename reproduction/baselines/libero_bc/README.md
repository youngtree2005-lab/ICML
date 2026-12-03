# LIBERO BC-Transformer

## Gate 1 results

The native multitask BC-Transformer ran on physical GPU 5 using two real RGB inputs and proprioception. CPU llvmpipe rendered the simulation. The policy used seeded action weights and a pretrained BERT language encoder. Across 7 technical rollouts it issued 4,200 actions. All three paired reset states had identical action traces and initial camera records. Trained-policy success rate is unavailable.

[Run summary](runs/gate1-20261203-a/summary.json) · [Per-step actions and camera calibrations](runs/gate1-20261203-a/results/) · [Environment and run logs](runs/gate1-20261203-a/logs/)

## Preflight snapshot before Gate 1

The selected control is the native multitask BC-Transformer on LIBERO-Spatial, order 0, task 0. The recorded acquisition audit links the official source task to its pinned HDF5 SHA-256. The GPU 5 integer-add probe failed with the installed PyTorch wheel. A matching trained policy checkpoint is unverified.

| File | Content |
|---|---|
| inputs_manifest.json | Ten task file entries, dataset revision, selected task and Git LFS hashes |
| preflight_result.json | Measured compatibility and input accessibility |
| smoke_config.json | Planned subset, policy inputs, seed and physical device |

[Official source](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [Pinned demonstration files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial)
