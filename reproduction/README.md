# ICML 2027 baseline reproduction records

## 单任务训练和同前缀试验

原始 3DGS 达到单场景 R2。LIBERO BC 在单任务达到 R3；训练 50 轮，20 个固定初态成功 16 个。 [结果、轨迹与预算](reports/libero-task0-50e-20261203-b.md)

## Gate 1 results

Both native smoke tests completed on 3 December 2026. Each baseline has its own run folder containing version locks, configuration, logs, raw numeric records and a SHA-256 manifest.

| Baseline | Result |
|---|---|
| Original 3DGS, GPU 4 | R2. Author-trained 30K checkpoint, three unique held-out views and an independent repeat. [Measurements](baselines/original_3dgs/runs/gate1-20261203-a/summary.json) |
| LIBERO BC, GPU 5 | R1. Seeded native policy, seven technical rollouts and 4,200 actions. A trained policy success rate requires matching action weights. [Measurements](baselines/libero_bc/runs/gate1-20261203-a/summary.json) |

[Smoke report](06_smoke_test_report.md) · [Results table](07_reproduction_results.csv) · [Gate 2 budget](09_compute_budget_and_schedule.md) · [Evidence checks](reports/gate1-20261203-a/RUNBOOK.md)

## Preflight snapshot before Gate 1

| Baseline | Measured records | Implemented model evaluation |
|---|---|---|
| [LIBERO BC-Transformer](baselines/libero_bc/) | Physical GPU 5 kernel probe; official task and demonstration index | Pending |
| [Original 3D Gaussian Splatting](baselines/original_3dgs/) | Physical GPU 4 kernel probe; official input and model archive indexes | Pending |

Each baseline has a pinned source, input manifest, measured preflight record and proposed smoke configuration. A completed rollout or rendering result will have its own run ID. No policy or rendering metric has been measured in this snapshot.
