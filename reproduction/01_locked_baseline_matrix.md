# 最小复现矩阵

## 实际执行范围

原生几何和策略分别达到单场景 R2 与单任务 R3。同前缀的 XYZRGB 点和各向同性 RGB-D Gaussian 已完成三档预算读出。阶段 E 的完整输入双目标闭环用于检查控制器适用性。[实测范围](reports/libero-task0-50e-20261203-b.md)

第一批只运行两个独立上游项目。原生 3DGS 给出几何及指定视角的渲染锚点，LIBERO BC-Transformer 给出具身策略锚点。原生几何使用其作者场景，进入控制主表的 Gaussian 必须另用当前 LIBERO 前缀建立。两者原生分数各自解释。[Graphdeco 固定源](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [LIBERO 固定源](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)

| 组 | 第一批实际运行对象 | 纳入依据与边界 |
|---|---|---|
| 原生几何 | 原始 3DGS，Tanks & Temples 的 train 场景，作者 iteration_30000 | 验证 rasterizer、位姿、测试视角重渲染、像素误差，首批无需拟合 |
| 原生策略 | LIBERO BC-Transformer，LIBERO-Spatial，task order 0，task 0 | 唯一共同动作头；两路 RGB、关节和夹爪输入。已训练 BC 权重获取仍须验证。随机初始化只能检验推理、接口和仿真循环 |
| 表示对照 | 同策略的 RGB、RGB-D、由同一深度构成的 XYZ 点、同前缀静态 Gaussian | RGB 是对视觉模态的命名，本体在所有主表条件相同。以同信息/同读出/同字节的点与 Gaussian 归因几何差异；适配器后续另行批准 |
| 写入对照 | 满后停写、FIFO、当前动作敏感度、跨目标动作代理 | 归档含近期窗和跨步缓存。共享策略先冻结，新写入器单独训练。均为拟建实验 |
| 扩展 | LangSplat（语义，d70edb86df0fcbda19dc0d9739a3e5140a5e65fc）、ManiGaussian（具身，7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa） | 前者需要逐场景语言特征，后者是 RLBench 且原权重失效；推迟至原生锚点通过 |
| 备用策略 | OpenVLA-LIBERO，c8f03f48af692657d3060c19588038c7220e9af9 | 有公开权重，可核验另一个策略；资源和额外预训练会改变主比较。第一批不下载 |
| 论文机制对照 | GaussMemory、ActPrune、ReuseMem、D&R | 复用第一阶段的公开材料审计；作者实现未确认的算法只能标记为独立移植 |

每个对象的配置、证据与结果放在 `baselines/<baseline>/`。共用的审计、协议和工具放在上一级。首次原生策略与几何运行都通过后，才评估跨视角 2D 掩码 / 共享 3D 掩码诊断。不同模拟器的 close_box、open_drawer 不引入这条 LIBERO 主线。
