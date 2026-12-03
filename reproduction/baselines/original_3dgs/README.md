# Original 3D Gaussian Splatting

## Gate 1 results

The native CUDA renderer on physical GPU 4 loaded 1,026,508 Gaussians from the authors’ 30K Train checkpoint. The first three held-out views at half resolution averaged 23.3938 dB PSNR, 0.879695 SSIM and 0.110453 VGG LPIPS. All three pairs of rendered PNGs matched across independent processes.

[Per-view measurements](runs/gate1-20261203-a/results/subset-1/metrics.json) · [Full run evidence](runs/gate1-20261203-a/) · [Independent CPU pixel check](cpu_pixel_check_gate1-20261203-a.json)

## Preflight snapshot before Gate 1

The selected geometry baseline renders held-out views of the Tanks & Temples Train scene using the authors’ iteration-30000 PLY. Both archive indexes were read using bounded HTTP ranges. The GPU 4 integer-add probe failed with the installed PyTorch wheel. The integrated renderer has not run.

| File | Content |
|---|---|
| archive_index.json | Official ZIP sizes, selected scene members and compressed PLY CRC-32 |
| preflight_result.json | Measured GPU compatibility and archive index reads |
| smoke_config.json | Planned camera subset, resolution, physical device and source revision |

[Official source](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [Official scene assets and models](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
