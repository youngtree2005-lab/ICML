# 独立接手复核

复核者从运行手册独立确定验证命令。其 SSH 批处理公钥认证未通过，主会话在已登录的服务器上代执行，复核者检查了退出码、现场读数和归档对照。两项基线均通过本次接手验收。

- 核对 3DGS 主提交及三个原生扩展提交、LIBERO 主提交和两个工作树的已跟踪源码。现场 Python 分发版本分别为 37 和 115 项，两份冻结清单分别与 Gate 1 完全一致。两卡各执行一次单设备 CUDA 加法，结果均为 36。[初次环境检查](handoff_environment.log) · [GPU 5 复查](handoff_bc_runtime.log)
- 首次按原始包元数据逐字比较时发现 thop 的版本写法差异。原始 METADATA 为 `0.1.1-2209072238`，pip 记为 `0.1.1.post2209072238`。复核者用 PEP 440 核验两个值等价。[原始差项](handoff_bc_metadata.log)
- 从磁盘重新读取了 308 个 3DGS 文件、一个 HDF5 和五个 BERT 文件，逐个与 Gate 1 登记的哈希匹配。[输入复核输出](handoff_inputs.log) · [复核程序](verify_current_inputs.py)
- 独立检出逐字执行了运行手册的第一个 Bash 代码块，退出码为 0。三份 SHA256SUMS 通过，原始渲染与前向重算的两份 comparison 与归档逐字段相同。[运行手册输出](handoff_runbook.log)
