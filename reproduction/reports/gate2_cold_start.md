# Gate 2 冷启动预算

2026-12-03 北京时间 18:38 起重新登录核查时，原运行目录 `~/icml-reproduction/gate1-20261203-a` 在当前实例不可见。两次 SSH 连接均确认当前 home 中没有原项目目录，另在 GPU 文档指定的个人共享目录中检查了同名路径。未检出本次小试的模型进程。当前登录解释器为 Python 3.8.10、torch 2.3.1，两个已验证的 Python 3.10 隔离环境均不可见。GPU 手册记载了空闲实例回收机制，本次核查未取得实例回收日志，具体原因未证实。

GitHub 结果分支可正常读取，Gate 1 的配置、结果及逐样本日志仍可追溯。以下预算取代此前以缓存已就绪为条件的预算。实验范围、独立环境、显卡分配和单项运行时间上限沿用原方案。[Gate 1 归档](https://github.com/youngtree2005-lab/ICML/tree/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction) · [Gate 2 输入参数](https://github.com/youngtree2005-lab/ICML/blob/901d7e2f84f80eb46386c746789ef6e538f360c0/reproduction/reports/gate2_parameters.md)

| 待批准项目 | 已识别的冷启动传输载荷 | 建议传输上限 | 运行目录总临时盘上限 | 指定卡进程时间上限 |
|---|---:|---:|---:|---|
| 3DGS，Train 全部 38 个留出视角，980×545 | 4.63 GiB | 8 GiB | 24 GiB | 物理 GPU 4，0.5 小时 |
| LIBERO BC，现有单任务最多 100 个优化器更新，测步时与显存 | 5.18 GiB | 9 GiB | 24 GiB | 物理 GPU 5，0.5 小时 |
| 同次实例运行以上两项，共用下载缓存，分别安装 | 6.19 GiB | 12 GiB | 40 GiB | 两卡各 0.5 小时 |

**核算依据。** Gate 1 记录的共享 torch wheel 缓存为 3,877,662,943 字节。3DGS 另计 Python 包 51,143,058、官方场景与模型选定区间 403,888,297、感知指标权重 553,441,170、CUDA 构建归档 81,298,228 字节。LIBERO 另计 Python 包 488,101,901、源码归档 243,454,641、用户态 OSMesa 3,054,136 字节。本机已重验 HDF5 与 BERT 模型 SHA-256，五个 BERT 文件和演示共 945,208,623 字节，可作为固定输入向服务器发送一次。合跑时 torch 下载按一次计费。[Gate 1 分项载荷](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/reports/gate1-20261203-a/resources.json) · [LIBERO 输入登记](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/libero_bc/inputs_manifest.json)

已识别载荷是文件级小计。传输上限额外覆盖 Git、Python 引导包、依赖索引、重试及传输开销。磁盘上限包含环境、下载缓存、编译临时文件与新产物。Gate 1 双环境结项时工作目录实测占用 24.04 GiB，历史峰值未连续采样。上次从 Python 环境开始搭建到 LIBERO 依赖安装完成历时约 34 分钟，到 3DGS 场景校验完毕约 53 分钟，两个过程有重叠。冷启动墙钟时间受网络和实例存续影响。[3DGS 时间记录](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/original_3dgs/runs/gate1-20261203-a/logs/jobs.json) · [LIBERO 时间记录](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/libero_bc/runs/gate1-20261203-a/logs/jobs.json)

本预算等待 Gate 2 明确批准。执行后仍由服务器把新日志和结果按基线直接推送至目标仓库。
