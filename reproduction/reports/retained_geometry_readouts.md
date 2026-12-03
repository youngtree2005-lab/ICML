# 从首次留存的 RGB-D 几何复算读出覆盖率

对 3 个初态、2 个相机位置条件、2 路相机平均。覆盖率是有至少一个可见基元贡献的像素比例。

| 归档大小 | 单像素点 | 各向同性 Gaussian |
|---|---:|---:|
| 5 KiB | 1.53% | 48.01% |
| 10 KiB | 2.99% | 71.95% |
| 20 KiB | 5.77% | 89.74% |

在相同字节数下，两种已实现读出送给冻结策略的可见像素比例相差很大。用于归因 Gaussian 几何之前，应加入屏幕空间覆盖相匹配的点圆盘，并保持相同的深度测试与颜色合成。完整输入下的第二目标也需先通过闭环正对照。[逐视角点读出](../baselines/points/runs/libero-task0-50e-20261203-a/retained_geometry_readouts.csv) · [逐视角 Gaussian 读出](../baselines/static_gaussian/runs/libero-task0-50e-20261203-a/retained_geometry_readouts.csv)
