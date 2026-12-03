# ICML 2027 官方投稿核查

核查于 2026-12-02，以下政策均取自 ICML **2027** 官网页面。会址为巴西里约，正式主会 2027 年 8 月 2–4 日。摘要与全文截止已经公布。[大会](https://icml.cc/Conferences/2027) · [日期表](https://icml.cc/Conferences/2027/Dates)

## 投稿时钟

| 事项 | 官方时间 | 北京时间或说明 |
|---|---|---|
| 建议创建 OpenReview 账号 | 2026-12-31 AoE | 全体作者须有账号，非机构邮箱的激活可能需两周 |
| 系统开放 | 2027-01-08 | 官方未在 CFP 指定开站时刻 |
| 摘要与完整作者名单 | 2027-01-14 23:59 AoE | **1 月 15 日 19:59**，其后可调整署名顺序，不能增删作者 |
| 全文与补充材料 | 2027-01-22 23:59 AoE | **1 月 23 日 19:59**，同一截止 |
| 第一轮直接拒稿通知 | 2027-02-23 | 由 AC 提议，SAC 确认并附简短理由 |
| 最终决定 | 2027-05-03 | 以上日期未注明时刻者不自行换算 |

AoE 按 UTC−12、北京按 UTC+8 换算，均以 CFP 的 23:59 为基准。占位摘要大幅重写有被移除的风险。系统使用 OpenReview。[CFP 的 Important Dates、Policies](https://icml.cc/Conferences/2027/CallForPapers) · [投稿入口](https://openreview.net/group?id=ICML.cc/2027/Conference) · [官方日期](https://icml.cc/Conferences/2027/Dates)

## Contribution Type

每篇投稿必须选择 **一项**最能代表主要科学贡献的类型。评审按作者所选类型阅读相应指导，分配 AC/审稿人时可考虑此项；表单可以随类型变化。共同维度包括技术可靠性、表述、意义及原创性。各类的证据要求随中心主张而变。[类型与评审指导](https://icml.cc/Conferences/2027/ContributionTypes) · [Reviewer Instructions](https://icml.cc/Conferences/2027/ReviewerInstructions)

| 官方名称（列举项） | 定义要点，中文转述 |
|---|---|
| General | 按通常的机器学习标准评价的方法、算法、发现、概念或系统等 |
| Theory | 主要价值来自分析、证明或理论框架，充分自洽的结果可以独立成立 |
| Application-driven | 实际用途或用户需要实质影响问题、约束、方法、数据或评价 |
| Concept and Feasibility | 高原创性且影响可能广泛、单篇难以验证全部范围的概念，仍须证明核心可行性 |
| Negative Results | 有严格证据且改变领域理解的否定性发现 |
| Datasets, Evaluations, and Benchmarks | 资源、指标、方法或审计推动对 ML 系统的可靠评价 |
| Position papers | 为领域应采取的立场提供论证，按主赛道中的 Position Paper 选项提交 |

本项目的**建议为 General**。可检验的产出是受限记忆的写入算法及其何时能保住控制价值的实验证据。若主要成果实际成为揭示系统性失效的评测协议，可转 Datasets, Evaluations, and Benchmarks。若最后贡献由特定平台的部署约束和实机需求主导，则应重审 Application-driven 的适配性。这是本项目的判断。[官方定义](https://icml.cc/Conferences/2027/ContributionTypes)

## Topic Areas

CFP 公布的非穷尽主题为 general machine learning、deep learning、evaluation、theory of machine learning、machine learning systems、optimization、probabilistic methods、reinforcement learning、trustworthy machine learning、application-driven machine learning。项目首选 reinforcement learning（decision and control、robotics），其次可考虑 deep learning、evaluation。完整 OpenReview 表单的细分 subject-area 下拉选项与可选数量尚未从所查公开材料核实；勿把上述十项当作提交系统的完整 taxonomy。[CFP 的 Topics of interest](https://icml.cc/Conferences/2027/CallForPapers)

## 格式、补充与伦理

- 初稿正文最多 8 页，参考文献和附录页数不限，同一 PDF，文件上限 50 MB。录用定稿正文可多一页、文件上限 20 MB。使用 2027 LaTeX 样式；核心证据放正文，审稿人可自行决定是否看补充材料。[Author Instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [样稿](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)
- 可另交匿名补充论文、代码和有权提供的数据。代码可用 ZIP/PDF，匿名仓库链接放进 ZIP 内的文本文件，分支在截止后冻结。正文及附件均双盲，投稿不含致谢/基金编号，自引按第三人称。可以公开预印本，评审期间禁止宣传“投了 ICML”。[作者说明](https://icml.cc/Conferences/2027/AuthorInstructions) · [CFP](https://icml.cc/Conferences/2027/CallForPapers)
- 必须有不计正文页数的 Impact Statement 和 AI Disclosure Statement。生成式 AI 政策允许 disclosure 在参考文献前或后；作者格式说明要求无编号一节、在参考文献前。两页表述均予记录，本项目采用参考文献前。实质性文献综合、选题与设计需披露用途、核验方式及其对复现的影响，作者对引文和结果负责。录用后需交公众可读的 lay summary。[AI 作者政策](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) · [格式位置](https://icml.cc/Conferences/2027/AuthorInstructions) · [影响声明及 lay summary](https://icml.cc/Conferences/2027/CallForPapers)
- 遵守双投、研究及评审伦理规则；禁止抄袭、串通和向评审模型注入提示。进行真机或采集人类示范时，按实际数据授权和参与者安排报告。评审者使用 LLM 的规则单列，作者披露见上项。[CFP](https://icml.cc/Conferences/2027/CallForPapers) · [研究伦理](https://icml.cc/Conferences/2027/ResearchEthics) · [评审用 LLM](https://icml.cc/Conferences/2027/LLM-Policy)
- 每位作者最多 20 投稿；全员均不符合互审资格的投稿每人最多参与 1 篇。原则上每篇摘要注册时指定符合资格的作者，每人可为至多 6 篇担任 reciprocal reviewer。3 篇及以上的作者须服务于程序委员会。作者资历例外和资格场所按官方清单。2027 引入分两阶段审稿。[配额与互审](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas) · [程序主席公告](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)
