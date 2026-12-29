<p align="center">
  <img src="https://raw.githubusercontent.com/smileformylove/XScientist/v0.1.7/docs/xscientist-evidence-mark.png" width="220" alt="XScientist 证据路径标志">
</p>

<h1 align="center">XScientist</h1>

<p align="center"><strong>从一个问题开始，让研究代理设计实验、核对证据，积累可以复用的科研资产。</strong></p>

<p align="center">
  XScientist 用 Git 式历史记录每次实验的输入、选择、失败和交付结果。
  你可以追溯一项结论引用了哪段证据，也可以用独立任务检验复用历史经验是否真的有帮助。
</p>

<p align="center">
  <a href="https://pypi.org/project/xscientist/"><img src="https://img.shields.io/pypi/v/xscientist.svg" alt="PyPI 版本"></a>
  <a href="https://pypi.org/project/xscientist/"><img src="https://img.shields.io/pypi/pyversions/xscientist.svg" alt="Python 版本"></a>
  <a href="https://github.com/smileformylove/XScientist/actions/workflows/smoke.yml"><img src="https://github.com/smileformylove/XScientist/actions/workflows/smoke.yml/badge.svg?branch=main" alt="Smoke 检查"></a>
  <a href="https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/License-Apache--2.0%20AND%20MIT-blue.svg" alt="Apache-2.0 AND MIT 发行许可"></a>
  <a href="https://arxiv.org/abs/2607.12301"><img src="https://img.shields.io/badge/arXiv-2607.12301-b31b1b.svg" alt="arXiv 论文"></a>
</p>

<p align="center">
  <a href="#quick-start">快速开始</a> ·
  <a href="#release-017">0.1.7 新功能</a> ·
  <a href="#ara-reuse">ARA 复用评估</a> ·
  <a href="#video-evidence">网页与视频证据</a> ·
  <a href="#从任务对照中学习-skill-依赖">Skill 依赖</a> ·
  <a href="#运行自主研究">自主研究</a> ·
  <a href="#agent-contracts">Agent 协议</a> ·
  <a href="#检查审计与复现">审计复现</a> ·
  <a href="#安装方式">安装</a> ·
  <a href="https://zhuanlan.zhihu.com/p/2027818800238666075">项目随笔</a> ·
  <a href="../README.md">English</a>
</p>

<a id="quick-start"></a>

## 三条命令开始

PyPI 正式版 `0.1.7` 需要 Python 3.10+ 和 Git。第一步不需要模型、API Key、Docker
或付费服务：

```bash
python -m pip install "xscientist==0.1.7"
xscientist explore ./my-study --lang zh
xscientist status ./my-study --lang zh
```

第一次运行时，`explore` 通过问答记录研究问题、可检验的假设和待补的证据。
`status` 给出优先级最高的下一步。已有项目可直接升级并确认当前命令使用的版本。

```bash
python -m pip install --upgrade "xscientist==0.1.7"
python -m xscientist --version
```

<a id="release-017"></a>

## 0.1.7 新功能

| 想解决的问题 | 可以从这里开始 | 需要核对的结果 |
| --- | --- | --- |
| 主 Agent 如何选择下一步 | [查看角色协议](RESEARCH_RUNS.md#run-a-coordinator-led-asset-review)，用 `research workflow contracts` 核对输入输出 | 交接来源、任务边界、缺少的输入、修复记录和剩余预算 |
| 旧方法在新任务上是否仍然有用 | [ARA 复用评估](#ara-reuse)，在锁定和审计阶段启用 `--semantic-risk` | 真实收益、误拒、负迁移，以及代码和视觉语义各自的变化 |
| 怎样从失败中改进方法 | [持续设计新程序](RESEARCH_PROPOSALS.md#continue-invention-across-development-batches)，在独立任务上[比较 Skill 版本](#skill-evaluation) | 配对对照、新增损失和能否恢复旧版本 |
| 视频里哪个时段支持结论 | [检索多模态索引](VIDEO_EVIDENCE.md#search-a-multimodal-video-index)，再[核查动作](VIDEO_ACTIONS.md) | 来源、时间区间、引用帧和反例 |
| 图像转代码能否兼顾体积与语义 | [分层表示与预算](RESEARCH_PROPOSALS.md#invent-a-hierarchy-of-residual-shapes)，[独立编辑和重渲染](RESEARCH_TRIALS.md#move-an-instance-and-estimate-its-background) | 最终文件字节、画质、对象覆盖率、越界和估计的背景区域 |

[版本记录](https://github.com/smileformylove/XScientist/blob/v0.1.7/CHANGELOG.md)列出了本次变更。本文的安装示例以 PyPI 0.1.7 为准。
如需跟进开发版 main，请查看[安装方式](#安装方式)。复现实验时固定包版本或提交号，并记录
模型、评估器、预算与资产版本。

> XScientist 目前处于 Alpha 阶段。调用托管模型可能产生费用，生成代码需要隔离执行器。
> 自动生成的结论要经过证据核对与独立评审，才能用于科研判断。

## 先选最短路径

| 你的起点 | 先运行 | Provider 或成本 | 立即得到什么 |
| --- | --- | --- | --- |
| 有想法，但没有模型或 API Key | `xscientist explore ./my-study --lang zh` | 无 | 本地保存、带版本、可证伪的科研起点 |
| 想先看看系统是否实用 | `xscientist demo ./first-study --autopilot --lang zh --open` | 无；`$0.00` | 完整但故意保留争议的证据历史 |
| 已有本地 Ollama 模型 | `xscientist provider list` | 本地算力；无需托管 Key | 可用模型和下一条配置命令 |
| 已有托管模型 Key | `xscientist start ./my-study --prepare-only` | 不调用模型 | 在正式运行前检查就绪状态 |
| 需要投稿导向检查 | `xscientist start ./my-study --autopilot publication --max-cost-usd 10` | 可能产生模型费用 | 投稿导向流程，不承诺论文或录用 |

如果不确定，从 `explore` 开始。它只记录你真正知道的内容，未知项会诚实保持为空。

Publication autopilot 会组织科研、写作和评审门禁，但不承诺完成论文、科学验证、
实际投稿或被任何会议、期刊录用。

如果只想完成配置、暂不启动研究，运行 `xscientist setup ./my-study`。这一条引导命令
会创建工作区，只询问尚缺的 Provider、模型和凭据选项，再按顺序给出就绪修复动作。
它负责诊断前置条件，不会把“配置完成”表述成“已经通过科研质量门禁”。

## 从自己的想法开始：不需要 API Key

上面的 `explore` 命令不需要 API Key、模型、Docker 或网络调用。

引导过程不要求理解 Provider 或科研协议，只会问四个普通问题：

- 你想研究什么想法？
- 如果想法成立，你预计能观察到什么变化？
- 什么结果会让你改变看法？
- 先做哪一个公平比较或检验？

当一个可证伪假设已经存在、但研究计划尚未锁定时，引导器会把“竞争解释先行”设为
主动作：先记录一个可证伪的竞争假设，再把候选解释锁进 hypothesis portfolio，最后
才选择研究模式。底层 API 仍然可用，但新手引导不再把“先规划自己偏好的解释”排在
第一位。

只回答第一个问题也可以，之后再次运行同一命令继续。XScientist 会把真实状态明确
保存为“想法已保存”“可证伪”或“已有计划”，绝不会为了显得完整而替用户编造答案。
这条路径不使用 Provider，不调用模型，不执行生成代码，也不会伪造证据或结论。

脚本或自动化环境可以显式传入同样的信息：

```bash
xscientist explore ./my-study \
  --idea "每天散步是否改善睡眠质量？" \
  --expect "每天散步会改善预先选定的睡眠评分。" \
  --disprove "评分没有改善或变差。" \
  --test "比较散步阶段和日常活动阶段。" \
  --lang zh --non-interactive
```

无需阅读内部日志，也能理解工作区：

- `question.md` 保存人可以直接阅读的科研问题；
- `research.yaml` 保存本地策略与工作区身份；
- `.xscientist/objects/` 和 `checkpoints/` 保存有类型的决策与历史；
- 本地 Git 仓库没有远端，也不会自行推送。

在已有项目中初始化也保持非破坏性。已有 `.gitignore` 的文本和顺序会保留；若完整
安全策略尚未出现，则在末尾追加一份顺序固定的 XScientist 规范块。若已经存在内容不同的 `question.md` 或
`.xscientist/README.md`、Git index 中已有 staged work，或受管文件存在 tracked
修改，初始化会停止。若目录已经是 Git 仓库，首个 checkpoint 只包含 XScientist
管理的路径，其他未提交项目文件仍留在 commit 之外。

`init`、`setup` 与 `start` 只有在 privacy、Provider 和诊断检查正常完成、没有执行
异常后才发布 checkpoint。结构化的“运行时尚未就绪”可以保留为显式 blocked
准备状态，用户修复环境后无需重新输入已经验证的选择。出现异常或写入失败时，回滚
只移除仍与本次调用写入完全一致的文件；并发产生的
科研文件、Git 配置、ref、index intent 和历史都会保留，无法完整回滚时会明确报告，
不会静默删除。危险的 Git 控制路径、特殊受管文件和形似凭据的模型元数据会在持久化
之前被拒绝；结构化错误与成功 JSON 共用同一脱敏边界。

日常使用 `status` 和 `history` 查看即可；新用户无需直接修改内部对象仓库。

如果想先看一条完整但存在争议的证据历史，可运行内置 `$0.00` 样例：

```bash
xscientist demo ./first-study --autopilot --lang zh --open
xscientist status ./first-study --lang zh
```

演示会诚实停在“已记录实验，仍需补充证据”，因为留出结果挑战了过度宽泛的结论。
保留冲突是正确的科学行为，不是程序失败。

日常只看 `status` 即可。需要分支、流水线、Token 或后台任务细节时再加
`--verbose`；自动化程序使用 `--json`。

默认视图保持极简，但会直接回答推进科研最需要的几件事：实验完成与失败数量、论文
处于草稿/证据不足/待修订/投稿准备中的哪一态、图表与审稿问题还剩多少，以及这些
产物有多少已经进入 checkpoint。实验、论文、审稿和修订的文本契约默认可由 Git
审查；PDF、结果表等二进制产物不塞进 Git。若存在未绑定产物，`status` 会把准确的
CAS 绑定命令放在“下一步”的首位。

可移植 JSON 不会嵌入被检查工作区的宿主机路径。每个 `primary_action` 或
`next_steps[]` 行都包含 `action` 契约：已有对象使用精确的 `rso-...` ID，并明确
给出 `argv_template`、`workspace_binding`、`cwd_binding` 与 `input_binding`。
调用方必须把 `{workspace}` 绑定到本次命令收到的工作区。若仍有待填写的人类输入，
则 `input_binding.required=true` 且 `executable_after_binding=false`；自动化程序
在这些值由人提供之前不得执行该模板。

<a id="video-evidence"></a>

## 搜索网页并使用视频证据

XScientist 可以把公开网页和视频搜索作为有界的发现步骤，再把选定的来源和本地媒体
转成可审计的科研输入。搜索结果在被选择并绑定为来源或视频资产之前只是候选线索，
不会因为 Provider 返回了结果就自动成为证据。

```bash
xscientist research web search "干预 X 的视频证据" \
  --vertical video --provider auto --limit 20 --repo ./my-study

xscientist research video add ./input.mp4 \
  --repo ./my-study --title "Run A" --json
xscientist research video observe --repo ./my-study \
  --asset rso-SOURCE_ID --start 1.0 --end 3.0 \
  --result "干预后目标物的运动发生变化" --max-frames 4 --json
xscientist research video context --repo ./my-study \
  --evidence rso-EVIDENCE_ID --max-frames 4 --budget-tokens 2000 --json
```

搜索回执保存规范化 URL、哈希、Provider 排名、分页、媒体提示和失败状态，不保存原始
网页正文或凭据。`auto` 会根据垂直领域和环境变量配置使用 YouTube、Brave、SearXNG
或 Semantic Scholar。本地视频资产以内容寻址方式保存到 Research VCS CAS；来源索引
记录时长、尺寸、流身份、音频存在性和探测版本，观察记录实际解码的帧时间戳与哈希。
原始媒体和抽取帧留在 CAS，不会进入源代码 Git 提交。

如需检索转录、OCR、字幕或镜头标签，可先导入带内容绑定的时间文本索引，再在不调用
模型的情况下检索：

```bash
xscientist research video index-text segments.json --repo ./my-study \
  --asset rso-SOURCE_ID --kind transcript \
  --producer whisper --producer-version YOUR_VERSION --json
xscientist research video search "到达标记" --repo ./my-study \
  --asset rso-SOURCE_ID --start 0 --end 10 --json
```

导入和抽帧需要 FFmpeg/ffprobe；列出资产、建立索引、检索、规划和复用已有证据不需要。
VLM 检查受明确的帧数和 Token 预算限制；返回结果在通过既有证据与评审门禁前仍是未验证
观察。详见[可审计网页搜索](WEB_SEARCH.md)和[视频资产与证据](VIDEO_EVIDENCE.md)，
其中包括 Provider 配置、隐私边界、时间采样以及受 Harness2 启发的改进路线。

<a id="agent-contracts"></a>

## Agent 间交接协议

证据审阅为每个角色提供有版本的输入、输出 Schema、系统 prompt 和资产上下文。
子 Agent 可用 `next_role`、`reason` 和 `missing_inputs` 建议下一步。
主 Agent 可用 `basis_step_refs` 引用决策所依据的前序步骤。
Harness 校验这些引用，并记录每次调用实际收到的 `handoff_step_refs`。

0.1.7 将可委派的 `available_targets` 和可引用的 `available_step_refs` 分开。
后者为空时省略 `basis_step_refs`。在 `workflow run` 中加上 `--auto-repair` 后，
主 Agent 和启用了结构化校验的评审员在整次运行中共享一次额外纠错机会。
主 Agent 可纠正 JSON 格式、字段缺失或多余、步骤引用错误。
修复沿用原上下文，委派额度不变。系统会再次校验结果，仍保留失败记录。
通过 `response_issue`、`repair_of` 和 `repairs_used` 可以追溯两次调用。
越权目标、隐私违规和模型服务异常不会触发这次重试。
详见[主 Agent 协议与恢复流程](RESEARCH_RUNS.md#run-a-coordinator-led-asset-review)。

### 自主编排与科研结果复用

可用 [`workflow run --autonomous`](RESEARCH_TRIALS.md) 让主 Agent 按可见证据、
反例、缺口和剩余预算决定下一步。专业角色仍由模型回答。使用结构化配对检验时，
`--reference-paired-test` 让评审引用绑定到证据的检验值，避免抄写浮点数带来误差。

`research methods rank` 按历史实验和复现实测的收益选择方法，`methods trial`
校验两组配对预测并记录结果。可通过 `methods cite-action` 将带帧引用的视频观察
纳入同一研究库。观察保留未验证标记，不能直接算作科研成功。

使用 [`methods profile`](RESEARCH_TRIALS.md#choose-an-experiment-from-training-features)
从训练集生成任务画像。表格、图像像素、视频逐帧运动量和其他时序信号可沿用
同一组实验协议。用 `rank --profile profile.json --phase learn` 决定下一次探索、
复测或采用已有方法，用 `--phase deploy` 在证据不足时保留基线。
批量实验可用 `run_research_campaign` 限制累计预算。

通过 [`methods snapshot`](RESEARCH_TRIALS.md#measure-transfer-on-unseen-sources)
在相同保留任务上生成无记忆、全局记忆和条件化记忆三组决策。评分前用
`methods lock` 锁定各轮选择，再用 `methods evaluate` 分别检验初测、复测和分模态
退化。回滚建议由研究者审查，系统不会改写研究历史。

### 生成新实验并核对资产贡献

[新实验提案](RESEARCH_PROPOSALS.md)支持主 Agent 用配对结果生成新的数学表达式。
`methods proposal-check` 校验离线提案，`methods propose` 调用指定模型。
父版本、基线、指标、分组和阈值由实验方固定。连续两轮组合改动都落后两项对照时，
系统改为一次只测一个因素。[开发循环](RESEARCH_PROPOSALS.md#run-a-development-loop)
由调用方提供可信评测函数，在预算内执行配对实验和单因素消融。主 Agent 同时获得与固定
基线、历轮最佳方案的比较结果，可针对失败原因提出新假设。实验结果需要独立验证。

[资产贡献评估](RESEARCH_TRIALS.md#measure-each-assets-contribution)分别统计强制使用、
实际采用和移除后重选的收益。用 `methods contribution-lock` 锁定路由，
再用 `methods contribution-evaluate` 评分。图像建模可用
[`methods visual-lock` 和 `methods visual-evaluate`](RESEARCH_TRIALS.md#check-visual-fidelity-and-required-parts)
核验对象和局部编辑。必需部件缺失时，即使 PSNR 提高也拒绝候选。

[`methods reuse-lock`](RESEARCH_TRIALS.md#reuse-committed-development-scores)
从已提交的 ARA 证据读取开发结果，根据新输入的特征锁定逐任务决策和移除资产后的替代方案。
用全局选择作额外对照，可单独估计按任务检索的收益。固定策略和测试任务后，
`methods reuse-growth` 可以比较扩充前后的两份完整快照，判断新增证据能否改善选择。
照片还可通过
[`methods semantic-lock` 和 `semantic-evaluate`](RESEARCH_TRIALS.md#check-object-retention-automatically)
用本地检测器复核原图与渲染图的类别和位置。漏检、低置信度或歧义均需补充证据。

[视觉操作搜索](RESEARCH_PROPOSALS.md#compose-vector-operations-and-learn-from-visual-failures)
允许主 Agent 用宿主已注册的运算组合新的多输出操作图。每轮从开发集获得匹配丢失、恢复、
定位和置信度的汇总反馈。高分候选如果丢失基线或当前最佳方案已匹配的主体，就无法取代它。
`methods reuse-lock --guard-negative-transfer` 会逐个留出历史来源，检验近邻建议能否稳定胜过
全局策略和固定基线。全局策略在当前邻域持续有害时，系统保留固定基线。

设置 `program_steps` 后，主 Agent 可设计多阶段程序，每一步都能读取上一次渲染的误差。
宿主可用 `run_local_repair` 修复漏检的局部区域，并核对框外像素是否保持不变。
当历史经验有得有失时，`methods reuse-lock --risk-policy --explain` 会同时估计复用损失和
拒绝有效策略的代价。用 `methods reuse-audit` 在同一批留出任务上核对两种决策的实际收益。

[持续搜索](RESEARCH_PROPOSALS.md#continue-invention-across-development-batches)会在每批新样本上复测旧程序，
按失败原因生成新程序。另留独立样本给 `methods reuse-lock --adaptive-risk --explain`，
根据相似任务的预测误差校准收益和损失权重。对于可见原图的任务，`run_micro_repair`
可在漏检目标内部逐步尝试更小的区域。随后[复核是否需要回退](RESEARCH_PROPOSALS.md#fall-back-to-a-trusted-render)，
并分别报告回退前后的质量，避免把保底效果当作持续学习的收益。

照片转代码时，主研究流程可根据开发失败[提出新的邻域算子](RESEARCH_PROPOSALS.md#invent-a-neighborhood-operator)，
用[多个检测器](RESEARCH_PROPOSALS.md#check-a-render-with-multiple-detectors)验收重建结果，并把确认的类别与位置
写成[可从 SVG 直接读取的命名视图](RESEARCH_TRIALS.md#read-object-labels-from-svg-code)。
按修复与回退后的实际交付结果[计算净收益](RESEARCH_TRIALS.md#measure-net-benefit-after-delivery)，
计入语义标记的字节数和失败尝试的成本，再与使用同等预算的基准[逐轮比较](RESEARCH_TRIALS.md#audit-learning-across-checkpoints)。

主 agent 可以从失败摘要[设计新的多边形、尺度和铺排方式](RESEARCH_PROPOSALS.md#invent-a-vector-representation)。
ARA 用同图配对的净分差[复查原策略拒绝的资产](RESEARCH_TRIALS.md#reconsider-rejected-assets)，
在留出集上分别统计真实挽回、误拒和新增损失。需要独立编辑时，
用实例分割和重渲染[核对每个对象可控制的路径](RESEARCH_TRIALS.md#verify-an-object-edit)。

主研究代理可以[一起设计几何表示和全图字节分配规则](RESEARCH_PROPOSALS.md#allocate-bytes-across-the-whole-drawing)。
[对象场景图](RESEARCH_TRIALS.md#edit-a-visible-instance)支持独立改色和透明挖空，并记录每个对象的可编辑范围。
要验证长期进化，先[锁定各轮的反事实收益预测](RESEARCH_TRIALS.md#forecast-the-joint-benefit-of-reuse)，
再用同一组未参与学习的照片逐轮比较基线和各候选的交付结果。
命名、可编辑面积和实际越界率应分别报告。

主研究代理可以[逐层表示剩余误差](RESEARCH_PROPOSALS.md#invent-a-hierarchy-of-residual-shapes)，
并[在修复后核对全图字节预算](RESEARCH_PROPOSALS.md#enforce-the-budget-after-repair)。
[移动对象时](RESEARCH_TRIALS.md#move-an-instance-and-estimate-its-background)，系统会估计新露出的背景。
原图被遮挡的区域通常没有真值，编辑范围通过检查也不能证明恢复的背景真实。

<a id="ara-reuse"></a>

### 用最终交付结果判断 ARA 是否值得复用

例如，一次修复提高了局部得分，最终却超出预算而退回原方案。评估复用收益时，应记录
实际交付的文件、失败状态和全部尝试成本。仅记录被选中的候选，无法判断被拒绝的资产本来能否获益。

1. 按[最终交付协议](RESEARCH_TRIALS.md#measure-net-benefit-after-delivery)准备相同条件下每个来源的基线与候选结果，
   将开发证据提交到研究库。用 `reuse-lock --explain` 保存完整快照，并独立保存其协议哈希。
2. 在看到留出结果之前锁定选择。`tasks.json` 只含任务来源、领域和输入特征。
3. 保存输出中的 `plan_hash`。在相同留出任务上测量每个方法，按原始顺序写入 `holdouts.json`，再执行审计。

```bash
xscientist research methods increment-lock --semantic-risk \
  --objective objective.json --snapshot snapshot.json \
  --protocol-hash "$PROTOCOL_HASH" --examples examples.json \
  --tasks tasks.json --json > semantic-plan.json

# PLAN_HASH 应在留出测量前独立保存。
xscientist research methods increment-audit --semantic-risk \
  --objective objective.json --plan semantic-plan.json \
  --plan-hash "$PLAN_HASH" --holdouts holdouts.json --json
```

`--semantic-risk` 是可选策略。它用指定快照里的配对结果[校准语义风险](RESEARCH_TRIALS.md#calibrate-semantic-risk-from-final-deliveries)，
分别估计代码和视觉语义下降的频率、幅度。放宽限制前，候选必须反复超过实际将被替换的方案。
证据不足时沿用原有的[联合成本规则](RESEARCH_TRIALS.md#learn-rejection-and-transfer-costs-together)。

| 报告字段 | 如何判断 |
| --- | --- |
| `semantic_audit.vs_strict` | 对比原联合策略，核对挽回的机会、失去的收益和新增损失 |
| `semantic_audit.vs_incremental` | 与增量选择器比较平均净收益和负迁移 |
| `semantic_audit.by_source` | 逐条追溯为什么换方案，以及实际交付发生了什么变化 |
| `rounds[].semantic_policy` | 用 `net-lock` 和 `net-audit` 比较多个检查点。值为 `null` 表示该轮保留严格策略 |

误拒减少时仍需检查损失是否上升。用评估结果调整策略后，要在新的独立任务上复核。

### 对照实验的结构化判断

`--compare-accuracy` 指定一份作为目标的证据和两个以 `_accuracy` 结尾的指标。
原始证据和唯一的来源实验要有相同的准确率，取值范围为 0 到 1。

```bash
xscientist research workflow contracts --role judge --compare-accuracy
xscientist research workflow run compare-01 --repo ./my-study --target "$EVIDENCE" \
  --task "核对两个方法的准确率和差距" --model "$MODEL" --auto-repair \
  --compare-accuracy "$EVIDENCE" logistic_accuracy majority_accuracy --json
```

评审员收到 `measurement`，判定 `sufficient` 时必须提交 `comparison` 并引用可见的证据。
系统复核百分制数值、按原始比率计算的带符号百分点差、方向、单位和推断类型。
判定充分时可省略 `summary`，系统会生成核验后的摘要。若提供摘要则必须与核验结果完全一致。
评审纠错成功后，主 Agent 收到修正后的结果，失败记录仍可从账本追溯。
若要求推断，可加 `--require-paired-test`。此时两份记录都必须具备样本量、正确数和
配对不一致计数等数据，以复算双侧精确 McNemar 检验。不会从两个准确率推测配对关系。
详见[协议字段与示例](RESEARCH_RUNS.md#validate-an-accuracy-comparison)。

在准确率比较中，所有角色收到原始任务和 `task_scope`，其中包含任务哈希与允许的推断类型。
主 Agent 选择角色和目标，系统在建立上下文前按原任务生成执行指令。
评审员独立读取证据，其他 Agent 的交接文本只供协调决策使用。
开启 `--auto-repair` 后，系统可将误放在顶层的 `direction` 等字段移入已有的
`comparison`。只移动明确提供且目标位置为空的字段，随后重新核验完整结果。
账本的 `field_repair` 记录原始对象哈希和移动字段，移动不消耗额外模型调用。
支持 JSON Schema 的 Ollama、OpenAI Chat 或 `openai_compat` 模型可加 `--structured-output`。
准确率比较会把原始问题、目标、证据与测量值绑定到 `task_scope`，并传给重试和修复步骤。
系统隔离与已记录测量值冲突的声明，待评审员独立核实。
可查看[逐步检查和未解决冲突](RESEARCH_RUNS.md#disagreements-in-a-measured-review)。

```bash
xscientist research workflow contracts --role inspector
xscientist research run show review-01 --goals --json
```

[角色协议和字段说明](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#inspect-the-role-to-role-handoff)

## 结构化科研历史

可以用正式版记录研究决定、保存检查点、比较不同尝试，并把复现所需的上下文交给下一位研究者。

执行完 `explore` 建议的比较后，用一条引导命令记录实际做了什么、终止状态、观察
结果，以及你愿意提供的结果文件或复现命令：

```bash
xscientist record ./my-study --lang zh
xscientist status ./my-study --lang zh
```

结果会成为同一条不可变 Research Git 历史中的有类型证据。缺少必要科研上下文，
或研究已进入确证性阶段时，`record` 会停止并给出更严格的协议命令，不会自行猜测。

需要直接使用底层协议时，也可以在记录实验的同时保存真实结果文件，而不只留下一个
脱离内容的哈希：

```bash
xscientist research experiment "留出集评估" \
  --status success --metric accuracy=0.91 \
  --result-artifact metrics=./results/heldout.json \
  --repo ./my-study
```

该命令会把不可变快照写入本地内容寻址存储，将可移植指针和内容哈希绑定到有类型的
实验记录，并在同一个 checkpoint 中保存。失败、超时和取消的运行同样会成为可追溯
的实验结果，而不是历史中的空白。

XScientist 既是本地优先的自主科研系统，也是一套开放科学协议。它可以比较竞争
解释、选择更有信息量的实验、通过配置好的执行器边界运行、主动批判结果，并把整个
过程保存为带类型、机器可读的科研对象。一次运行完成，并不等于科学结论已经成立；
只有证据和评审门禁真正通过后，系统才会把它标记为已验证。

这套 Git 式科研的架构前提是**结构化科研轨迹**。问题定义、假设、决策、工具调用、
实验尝试、证据、反对意见、失败、恢复与门禁等可观察步骤，都会外化为带类型、内容
哈希、关系、生产者和状态迁移的对象。Research VCS 因而可以对“科研含义”执行
commit、diff、branch、merge、blame 与 revert，而不是给一团聊天日志做版本控制。
系统不需要也不保存隐藏思维链；可审计基础是显式的决策—证据轨迹。这条轨迹就是
Research Git/Research VCS 对象与 checkpoint 模型的有序投影，不是额外维护的一份自由
文本日志。在投稿导向流程中，它还是发布硬门槛：每条确认或独立复现 registry 记录都
必须唯一绑定一个有类型的 attempt 及其来源 checkpoint，每次失败也必须保留一条不可变
处置决策。

版本控制建议默认只预览；一旦决定采纳，加 `--record` 就会把所选策略、被拒动作和当时
可见的有界证据上下文写成有类型的决策对象与 checkpoint。进入确认性冻结后，通用记录
入口会关闭，只接受协议明确的绑定或失败处置决策：

```bash
xscientist research decide hypothesis --name rival-mechanism --record --repo ./my-study
xscientist research trajectory --repo ./my-study
```

`research trajectory` 会给出有界且不暴露语义 payload 的轨迹投影，包括对象身份、关系、
行为者、checkpoint 哈希和 checkpoint 父边。它的投影哈希用于检查与交换；投稿授权仍
必须经过更严格的实时轨迹证明和外部权限签名。

权威历史来自 checkpoint-parent DAG，而不是 `created_at`。轨迹投影始终先展示父节点、
再展示子节点；无法比较因果先后的兄弟节点只使用确定性规则稳定展示，不因此获得先后或
权限。分支内 `@latest:<kind>` 按 first-parent 引入顺序解析；如果同一个 checkpoint
引入多个同类型的最新对象，系统会安全拒绝猜测，此时必须使用明确对象 ID。

<a id="从任务对照中学习-skill-依赖"></a>

### 从任务对照中学习 Skill 依赖

准备两个不同任务，每个任务分别运行完整组合、去掉 A、去掉 B
三种配置。保持同一任务的目标、模型和预算一致，启用 `--record-clock`，通过
`--omit-skill` 指定移除的版本。采集时不要预设依赖。

```bash
xscientist research skill statistics --repo ./my-study --json \
  --study first=first-minus-a --study first=first-minus-b \
  --study second=second-minus-a --study second=second-minus-b
xscientist research skill dependencies --domain measurement --repo ./my-study --json
xscientist research skill retrieve --domain measurement --task "复核校准样本" \
  --role inspector --learn-dependencies --repo ./my-study --json
xscientist research skill reflect --version "$VERSION" --run "$RUN" --repo ./my-study --json
```

[跨任务统计](RESEARCH_RUNS.md#compare-contributions-across-tasks)按版本和角色分组，
每个任务在同组只计一次。若两个不同任务都显示完整组合和单用 A 能通过审阅，单用 B
出现无效响应，系统才有理由建议先用 A。反向证据会阻止该建议。更强的 A 单独也可能
有效，因此建议不能证明因果关系。预览后，可在 `workflow run --auto-skills measurement`
中加 `--learn-dependencies`，把[前置关系](RESEARCH_RUNS.md#learn-prerequisites-from-paired-omissions)
按角色交给实际执行的 Agent。

[科研反思](RESEARCH_RUNS.md#reflect-on-scientific-outcomes)只查看指定版本已记录的使用情况及
对应 Agent 的直接目标。查看 `findings` 中的证据引用和下一步检查项，区分证据缺口、复现问题、
有效负结果和工作流错误。反思不会改写版本、健康度或科研结论。

### 评估 Skill 的长期科研表现

```bash
xscientist research skill outcomes --version "$VERSION" --repo ./my-study --json
xscientist research skill retrieve --task "复核校准样本" --domain measurement \
  --rank-by-outcomes --repo ./my-study --json
```

[长期评估](RESEARCH_RUNS.md#evaluate-long-term-scientific-outcomes)按版本分别统计全部历史和
最近五个有有效测量的任务。`metrics` 从冻结的标签、候选预测和基线预测重算改善幅度。
`reproductions` 统计有独立凭据的复现成功率，未执行和超时单列。`evidence` 检查证据链、
可复现材料和独立评审。没有有效样本时比率为 `null`。

在 `workflow run --auto-skills measurement` 中加入 `--rank-by-outcomes`，可以根据这些
信号调整相关 Skill 的排序。当前任务的目标和同源测量会从评分中排除。最近表现持续变差时，
查看 `evolution.next_checks` 定位需要复查的环节。科研结果可能早于 Skill 的审阅，
因此不会单凭这些关联自动改写、晋升或淘汰版本。

### 根据科研反馈生成候选版

对同一项指标，最近五个有效案例中至少有两个案例出现问题且占严格多数时，
可以运行 `skill revise-outcomes`。配对指标退步会补充对基线和样本顺序的复核，
独立复现失败会补充对运行环境与输入的核对，证据不足会补充从主张追溯到实验的检查。
单次失败、未执行复现或有效的阴性结果都不足以单独触发改版。

```bash
xscientist research skill revise-outcomes --version "$VERSION" --repo ./my-study --json
```

也可以在 `workflow run` 中开启 `--auto-revise-outcomes`。当本轮成功审阅只使用了一个版本，
且本轮确实贡献了上述负向信号时，`skill_improvement` 会给出候选版。候选版保留父版本、
研究检查点、触发观察及信号哈希。重复申请返回同一个版本。上线前仍需独立评估和显式选用。

### 用配对实验测量 Skill 对预测选择的影响

选择已启用的 Skill 和有配对预测的确认性实验。在每组留出样本上，同一模型分别在有、无 Skill
时从候选预测与基线预测中逐行选择。两次调用的先后顺序随机。模型会收到**数值预测和指标方向**，
实验组还会收到 Skill 正文。真实标签、样本 ID 和得分保留在本地。

```bash
RECEIPT="$(mktemp -d)/choices.jsonl"
xscientist research skill causal --version "$VERSION" --attempt "$ATTEMPT" \
  --model "$MODEL" --blocks 8 --out "$RECEIPT" --repo ./my-study --json
# 从上一次输出中单独保存 receipt_hash，用作 RECEIPT_HASH
xscientist research skill causal-replay --receipt "$RECEIPT" \
  --receipt-hash "$RECEIPT_HASH" --repo ./my-study --json
```

`effect.mean_block_improvement` 为正表示准确率提高或误差降低。每组等权，每组调用两次，
分组数为 2 至 16 且不能超过样本数。默认四组时，双侧检验最小可能 p 值为 0.125。
任何一次缺失均不计算效应，退出码为 3。结果仅限于本次预测选择，不能解释原实验的训练收益。
重复试验未做多重检验校正。请保留私有回执，使用相同研究检查点和选用版本离线复算。
详见[实验假设与验证方法](RESEARCH_RUNS.md#measure-the-effect-of-skill-access-on-prediction-choices)。

### 测量 Skill 对科研结果审阅的影响

`--task metric-audit` 使用同一检查点的真实预测计算每组指标，再生成待审阅的临时草稿。
每组至少 8 条样本。半数草稿（向下取整）在候选值、基线值、改善量或结论中植入一处错误。
模型只收到汇总证据、指标方向、样本数和草稿，实验组额外收到 Skill 正文。
原始预测、真实标签和标准答案保留在本地。实验不会改写原始记录。

```bash
AUDIT="$(mktemp -d)/audit.jsonl"
xscientist research skill causal --task metric-audit --version "$VERSION" \
  --attempt "$ATTEMPT" --model "$MODEL" --blocks 8 --out "$AUDIT" --repo ./my-study --json
```

正效应表示启用 Skill 后，正确放行或准确定位错误的草稿占比提高。对照 `audit.control`
与 `audit.skill` 的 `false_alarms`、`missed_defects` 和 `wrong_field`，可以区分误报、
漏报和定位错误。此实验衡量受控审阅能力，不能据此推断训练收益或自动升降级。
可用上面的 `causal-replay` 复算，换成本次回执和对应的哈希。

<a id="skill-evaluation"></a>

### 根据审阅错误改版并在独立数据上评估

为新的 `skill causal --task metric-audit` 加上 `--auto-revise-audit`，或用已有回执运行
`revise-audit`。系统复验父版本和回执，按 Skill 组的误报、漏报、字段定位错误生成候选版。
缺失响应或 Skill 组没有错误时跳过自动改版。原版继续生效，私有回执请保存在两个仓库之外。

```bash
xscientist research skill revise-audit --version "$VERSION" --receipt "$AUDIT" \
  --receipt-hash "$AUDIT_HASH" --repo ./my-study --json
TEST="$(mktemp -d)/holdout.jsonl"
xscientist research skill audit-holdout --version "$CANDIDATE" --training-receipt "$AUDIT" \
  --study ./independent --attempt "$NEW_ATTEMPT" --blocks 8 --model "$MODEL" \
  --out "$TEST" --repo ./my-study --json
xscientist research skill audit-holdout-replay --training-receipt "$AUDIT" \
  --study ./independent --receipt "$TEST" --receipt-hash "$TEST_HASH" --repo ./my-study --json
```

`CANDIDATE` 来自候选版的 `version_ref`，`TEST_HASH` 来自独立评估的 `receipt_hash`。
使用 [`skill audit-rounds`](SKILL_AUDIT_ROUNDS.md) 可合并多轮独立验证。
每轮用 `--round 研究仓库 回执文件 可信哈希` 指定，默认至少三轮。
系统复核父子版本、模型标识、检查点与样本 ID，逐轮报告胜负并对研究等权平均。
任一轮退步即建议保留父版，全部通过也只建议复核，不自动切换版本。

用 [`skill audit-competition`](SKILL_AUDIT_ROUNDS.md) 在相同研究和盲审分组下比较同父候选，
按领域等权计分。子版本因多次可归因的执行失败被停用时，
`skill auto-rollback --version "$CHILD"` 可预演恢复此前选用且仍合格的直接父版。
加 `--apply` 执行并记录回滚，生产使用仍需单独审核。
要在记录指定工作流结果时自动检查并执行回滚，可用
`skill observe --version "$CHILD" --run "$RUN" --auto-rollback`。

独立仓库需要已提交的确认性实验，使用相同指标和方向。系统拒绝与改版来源重叠的样本 ID，
仍需自行核实数据来源，避免给相同样本改名。`audit.control` 对应父版，`audit.skill` 对应子版。
`error_delta` 为负表示该类错误减少。结果不自动触发选用或淘汰。
详见[独立评估协议](RESEARCH_RUNS.md#revise-a-skill-from-audit-errors-and-test-it-on-a-separate-study)。

### 检索视频中的已有证据

对已经采样的单个资产，可以用[多模态索引](VIDEO_EVIDENCE.md#search-a-multimodal-video-index)
联合查询画面颜色和亮度变化、对齐的字幕与 OCR、引用具体帧的观察。Python 接口还支持
同一模型空间下的预计算向量。索引文件含有派生特征，请保存在本地。

```bash
CACHE="$(mktemp -d)/video-index.json"
xscientist research video index-semantic --asset "$ASSET" --out "$CACHE" --repo ./my-study --json
xscientist research video search-semantic "白闪和警告" --asset "$ASSET" \
  --index "$CACHE" --limit 2 --repo ./my-study --json
```

按 `frame_refs` 回到原始时间点核验，按 `observation_refs` 找到可复用的观察。
命中只代表已采样的时刻，不能推断连续时间范围内都出现了同一现象。

[跨视频检索](VIDEO_EVIDENCE.md#search-across-videos-by-example)可以把多个视频的已采样帧
编码为本地 67 维颜色、布局和纹理向量。用 `--image` 提供参照图，或者用 `--evidence`
和 `--timestamp` 指定确切帧。用帧查询默认排除原片。文本查询使用时间线索、画面标签和
已保存的观察。

```bash
VECTORS="$(mktemp -d)/vectors.json"
xscientist research video index-vectors --asset "$A" --asset "$B" \
  --out "$VECTORS" --repo ./my-study --json
xscientist research video search-vectors --image ./reference.png \
  --index "$VECTORS" --repo ./my-study --json
```

若想按物体或场景查询，安装 `python -m pip install '.[video-deep]'`，
按照[本地 CLIP 指南](VIDEO_EVIDENCE.md#search-sampled-frames-with-local-clip)
准备同一版本的配置、预处理、分词器与 Safetensors 权重文件。命令只读取已采样帧，
不会下载权重。索引与模型和预处理版本绑定，请另存输出中的 `index_hash` 供后续核验。

```bash
DEEP="$(mktemp -d)/deep.json"
xscientist research video index-deep --asset "$A" --asset "$B" \
  --model-dir "$CLIP" --out "$DEEP" --repo ./my-study --json
xscientist research video search-deep "a black triangle" --model-dir "$CLIP" \
  --index "$DEEP" --index-hash "$INDEX_HASH" --repo ./my-study --json
xscientist research video search-events --step "a red screen" --step "a blue screen" \
  --model-dir "$CLIP" --index "$DEEP" --index-hash "$INDEX_HASH" \
  --max-gap 2 --min-score 0.35 --repo ./my-study --json
```

查找同一画面的精确时间点时，可用 `search-deep --hybrid`，传入 `--image` 或
`--evidence` 加 `--timestamp`。它在原有索引上按 20% 归一化语义相似度、
40% RGB 一致性和 40% 局部结构相似度排序。`--min-score` 按最终分数过滤。
混合检索适合构图对齐的画面，大幅裁剪或视角变化会影响结果。每次查询内部复用
已核验的资产和存储配置，下一次读取仍会复核源文件。

[事件检索](VIDEO_EVIDENCE.md#find-events-in-sampled-video)支持单条查询或 2 至 6 个有序步骤。
各视频分别匹配后统一排序。不同视频、不同裁剪区域的帧不会拼成一个事件。
有序深度查询默认要求最佳步骤领先次优步骤至少 0.05。可通过 `filtered_for_margin`
查看因此被过滤的采样点数量，`--min-margin 0` 恢复旧行为。
已采样的未命中帧、步骤歧义和超时都会中断匹配。`0.35` 是示例阈值，需按模型与场景校准。
结果起止时间代表首尾命中帧，区间内仍可能有未观察的内容。

[增量构建](VIDEO_EVIDENCE.md#refresh-a-deep-index-by-content)可在 `index-deep` 中传入
`--previous-index` 与可信的 `--previous-index-hash`。列出新索引所需的全部资产并指定新输出文件。
每次仍校验源文件和帧内容，仅编码新增图片。`incremental` 报告复用、新编码和移除的向量数。

[时序检索](VIDEO_EVIDENCE.md#recover-weak-steps-with-temporal-scoring)可在多步深度查询中加
`--temporal`。每步只保留接近局部峰值的采样，`--max-peak-drop` 默认 0.05。
`--min-margin` 此时校验相邻步骤平均领先分的等权均值。强步骤可以补偿弱步骤，也可能造成误报。
通过 `peak_frame_ref` 和 `transition_margins` 复核，尤其注意重复片段和缺目标的负例。
若误报代价较高，可选 [`--high-precision`](VIDEO_EVIDENCE.md#check-each-step-independently)
逐步检查对比优势，按视觉变化切分连续片段。镜头运动也会触发切分，可能漏掉真实事件。
可用 `--max-visual-drift 2` 关闭视觉切分，保留逐步对比。

若均匀采样容易错过转折，可用 [`video observe --motion`](VIDEO_EVIDENCE.md#sample-motion-under-a-frame-budget)
额外解码灰度小图，调整少量采样时刻。对持续动作可试用
[`search-events --continuous`](VIDEO_EVIDENCE.md#detect-sustained-phase-changes)，
按阶段比较提示词的相对得分，复核转折前后的两帧。两项实验功能均需显式开启。
若已圈定只含一次转折的时间窗，可用 [`video search-actions`](VIDEO_ACTIONS.md)
单独或联合使用 [X-CLIP 时序编码](VIDEO_NATIVE.md) 和逐帧盲审，并用
[目标跟踪](VIDEO_TRACKING.md) 检查转折附近的相对运动。可用独立来源的逆序和
缺步样本校准阈值。该命令不会自动上传画面，需自行核验定位和漏报。

<a id="运行自主研究"></a>

## 运行自主研究

离线引导能够整理用户亲自给出的判断，但不能诚实地凭空产生领域知识、数据或科研
发现。需要 AI 辅助探索时，再为已经保存的问题添加模型；同一个工作区可以安全升级，
不会替换原有科研历史。

先查看当前可用模型。这个命令不要求已有工作区，会优先发现正在运行的本地 Ollama，
再显示托管服务：

```bash
xscientist provider list
```

### 本地模型

[安装 Ollama](https://ollama.com/download)，下载一个本地模型，并确认本地服务正在
运行。桌面应用会启动服务；无界面环境可使用 `ollama serve`。这条路径不需要托管
API Key。当前[官方 CLI 文档](https://docs.ollama.com/cli)使用 `ollama pull` 下载、
`ollama ls` 查看本地模型：

```bash
ollama pull gemma3
ollama ls

python -m pip install \
  "xscientist[research,openai-compatible]==0.1.7"
xscientist provider list
xscientist start ./my-study --prepare-only
xscientist start ./my-study
```

交互流程只询问缺失的信息：问题、Provider/模型、证据来源、本地科研身份和可选
预算。如果只发现一个可用 Provider，会自动选择，不要求用户重复确认。对于
`explore` 创建的工作区，会直接复用已保存的问题，并保留已有科研文件。本地模型
可以避免托管 API 费用，但仍会占用本机算力；生成实验代码仍需经过 Docker 隔离。

### 托管模型

安装科研运行时，再只安装一个需要的 Provider 客户端：

```bash
python -m pip install \
  "xscientist[research,openai]==0.1.7"
export OPENAI_API_KEY="..."
xscientist start ./hosted-study --prepare-only
xscientist start ./hosted-study --max-cost-usd 10
```

客户端 extra 包括 `openai`、`anthropic`、`zhipu`、`bedrock`、`vertex` 和
`openai-compatible`。最后一个也覆盖 Ollama、DeepSeek、Gemini、OpenRouter 和
自定义兼容端点。

对于任意 OpenAI-compatible 服务，可以显式添加自定义端点。`custom` 是通用
`openai_compat` Provider 的易用别名。下面的非交互示例只从当前进程环境读取密钥，
不会把已 export 的密钥复制进工作区；端点地址会写入权限受限且被 Git 忽略的
`.env`：

```bash
python -m pip install \
  "xscientist[research,openai-compatible]==0.1.7"
export OPENAI_COMPAT_API_KEY="..."
xscientist init ./compatible-study \
  --provider custom \
  --model gpt-5.6-luna
xscientist provider add custom \
  --workspace ./compatible-study \
  --model gpt-5.6-luna \
  --base-url "https://your-compatible-service.example/v1" \
  --non-interactive
xscientist provider test custom \
  --workspace ./compatible-study \
  --json
```

如果需要把密钥持久保存在这个受保护的 `.env` 中，不要先 export，并去掉
`--non-interactive`；XScientist 会通过隐藏输入读取。进程环境中的值始终优先，且
不会被重复落盘。

在发送在线请求之前，可以先检查每个配置究竟来自哪里：

```bash
xscientist provider explain custom \
  --workspace ./compatible-study \
  --json
```

这条只读命令不修改文件，也不发送网络请求。它只返回字段名及其来源
（`process_environment`、`workspace_env_file`、`provider_default` 或 `missing`）和
端点哈希，不会返回密钥或端点原文；在线测试命令会明确标为可选且可能计费。

`provider test` 会发起一次明确的最小请求，并比较客户端发送的模型和端点返回的
模型。对于 `custom` 路由，它会强制并校验一次受 schema 约束的函数调用，因为只会
返回文本还不足以成为科研执行者。如果网关静默切换到较小模型，会标记为未验证；
测试不会保存 prompt、响应正文或工具参数。

### 可选执行器示例：GLM-5.3

GLM-5.3 不是 XScientist 的项目身份，也不属于科研判断边界；它只是可替换的
OpenAI-compatible 执行路由之一。研究任务锁定后，它可以承担实现步骤、编码、有界工具
任务、原始执行输出/日志和论文草稿，但不会默认承担 idea 生成、最终图表或引用来源选择、候选排序、
质量判断或论文审查。GLM 可以围绕已选定的引用起草文字，但无权判断来源是否真正支持
结论。
科研策略和确定性门禁仍由宿主掌握科学授权；只有单独签名的外部 verifier 才能授权
发布。

通过自定义 OpenAI-compatible 路由使用 GLM-5.3 时，密钥只放在进程环境或受保护
的 `.env`，端点放在受保护的 Provider 配置中，并显式选择带路由前缀的模型：

```bash
xscientist init ./glm53-study \
  --provider custom \
  --model glm-5.3
xscientist provider add custom \
  --workspace ./glm53-study \
  --model glm-5.3 \
  --base-url "https://your-compatible-service.example/v1" \
  --non-interactive
xscientist provider test custom \
  --workspace ./glm53-study \
  --json
# 在独立 Provider 环境中配置一个非 GLM 的判断路由。
export OPENAI_API_KEY="..."
xscientist start ./glm53-study \
  --judgment-model openai/gpt-4.1 \
  --prepare-only
xscientist start ./glm53-study \
  --judgment-model openai/gpt-4.1 \
  --max-cost-usd 10
```

当执行模型解析为 GLM-5.3 时，必须显式提供 `--judgment-model`。这个模型负责 idea
生成、最终图表和引用来源选择、候选排序、内部科研质量判定和论文 review；它对这些内部
科研决策及一致性检查具有权威，但不是独立签名的 publication verifier。在 `start`、autonomous 和 publication 流程中，模型生成的绘图代码只由
配置好的隔离 Docker executor 执行，不会交给宿主 Python 进程执行。原子绘图发布目前
要求 POSIX `fcntl`；在不支持的平台上，XScientist 会在运行或发布生成代码之前安全
失败，不会退回无锁发布。如果不想
export 密钥，可以把判断路由写入受保护的工作区，同时保持 GLM 为 active executor：

```bash
xscientist provider add openai \
  --workspace ./glm53-study \
  --model gpt-4.1 \
  --no-activate --no-update-bfts
```

如果省略判断路由，或判断路由仍解析为 GLM-5.3，`start` 会在研究运行开始前安全失败，
并返回可复制的修复命令。其他执行模型仍保留便捷的单模型默认行为，除非用户主动提供
`--judgment-model`。

Python SDK 和底层 `--bfts-config glm53` 流程也可以直接使用内置的 `glm53` BFTS
预设。它只在已锁定任务内把 `openai_compat/glm-5.3` 分配给实现/代码生成和无权威性的
最终报告草稿；科研反馈、图表解释、阶段总结、节点选择、引用/来源判断和一致性审查仍由
独立判断路由承担。它不运行完整项目的 idea/ranking/quality/review 判断角色。GLM 无权
自行晋级结果，流程推进仍由宿主确定性评估、held-out 确认种子、
checkpoint 重放和科研门禁决定。该预设不包含 endpoint、key、headers 或任何
私有传输信息，并设置 500,000 token / 6 小时上限；如果需要成本上限，必须另行
配置自定义模型价格。角色的 `null` 输出上限表示使用 XScientist 的有界运行时
默认值（当前为 8,192 个输出 token），不是把无上限选择交给 Provider。

该路由要求端点返回的模型身份精确等于 `glm-5.3`。函数调用探针通过不代表图像
输入一定可用；如果端点不能接收图像，VLM 图表审查会安全失败，不会静默切换模型。

脚本和 CI 应显式写出所有重要选择：

```bash
xscientist start ./ood-study \
  --question "为什么检索增强反思在分布外失效？" \
  --provider openai \
  --model openai/gpt-4.1 \
  --user YOUR_NAME \
  --autopilot discovery \
  --data-dir ./data \
  --max-cost-usd 10 \
  --non-interactive
```

只有明确做探索性研究时，才用 `--allow-synthetic-data` 替代 `--data-dir`。输入
数据会先做内容哈希，再以只读方式挂载。启用成本上限后，未知模型价格会安全失败。

### 隔离与就绪检查

生成的实验代码不会静默运行在宿主 Python 进程里。模型实验需要 Docker 和版本
匹配的执行器：

```bash
xscientist executor prepare --workspace ./ood-study
xscientist provider check --workspace ./ood-study --max-cost-usd 10
xscientist doctor --workspace ./ood-study --deep
```

检查会区分客户端、凭据、本地模型、Docker CLI、Docker daemon 和执行器镜像等
问题，并按顺序给出修复命令；默认检查本身不会发起付费模型请求。如果要明确
验证一次远端模型，可单独选择：

```bash
xscientist provider check --workspace ./ood-study --live --timeout 30 --json
```

`--live` 可能产生 Provider 费用，只记录传输结果、模型身份和 token 汇总，不保存
响应正文；不加该参数时仍然是 configuration-only 检查。

### 长任务

```bash
xscientist start ./ood-study \
  --question "机制会在哪里失效？" \
  --allow-synthetic-data --max-cost-usd 10 --detach

xscientist runs list --workspace ./ood-study
xscientist runs watch RUN_ID --workspace ./ood-study
xscientist runs logs RUN_ID --workspace ./ood-study --tail 100
xscientist runs cancel RUN_ID --workspace ./ood-study
xscientist runs resume RUN_ID --workspace ./ood-study
```

`status` 会优先显示运行中或失败的后台任务。失败态返回非零退出码，但 `--json`
仍会输出完整结构，便于自动诊断和恢复。

## 简单入口不会削弱自主科研

默认入口虽然精简，内部科研循环仍会根据 profile：

1. 提出竞争假设和零假设，而不是只维护第一个想法；
2. 提前锁定预测，并按预期信息价值选择实验；
3. 执行有边界的实验，保留失败和负结果；
4. 主动扫描异常、矛盾、证据质量和迁移边界；
5. 运行独立评审、有限修复，并在硬门禁处停止；
6. 打包论文、证据 DAG、来源信息和精确续研上下文。

自主不等于绕过科研权限。XScientist 不会静默编造用户没有回答的内容，不会把合成
数据冒充真实数据，不会在宿主机直接执行生成代码，不会晋级未经评审的结论，也不会
自行发表研究或推送工作区远端。

| Profile | 适用场景 | 侧重点 |
| --- | --- | --- |
| `balanced` | 第一次完整研究 | 有界搜索和标准评审 |
| `discovery` | 发现机制与边界 | 竞争假设、反驳压力、分支多样性 |
| `publication` | 论文候选 | 多角色独立评审和更严格门禁 |

深入策略能力仍在 `xscientist research` 下，但第一次使用无需学习几十个命令。详见
[深度科研协议](DEEP_RESEARCH_PROTOCOL.md)和[方法发现协议](METHOD_DISCOVERY_PROTOCOL.md)。

### FAR 启发的研究机会漏斗

如果要把“文献 → 开放问题 → 尝试/分配”做成可审计漏斗，可使用
[FAR 启发的研究机会协议](OPPORTUNITY_FUNNEL.zh.md)。它按顺序记录研究方向、完整的
候选池、尝试、独立判定、重要性分级和资源分配。`known`、`none`、失败和未尝试的
候选都会保留，不能只留下成功案例；只有候选池完整且每一行明确为
`source_status=open`，allocation 才能通过 fail-closed 门禁。概率和校准状态作为声明的
输入保存，不会被静默补齐，也不会被说成科研成功率。

CLI 使用同一套带类型的协议（默认只写入本地历史，不会自行推送远端）：

如果 `./first-study` 还不存在，请先按[快速开始](#quick-start)
创建工作区，再运行下面的命令。

```bash
# 先锁定方向，再提供有界 JSON 候选集。
xscientist research opportunity direction mechanism-search-v1 \
  "哪个机制可以解释留出集异常？" \
  "产出可证伪、可复现的结果。" \
  --repo ./first-study
xscientist research opportunity pool mechanism-search-v1 ./candidates.json \
  --repo ./first-study

# 记录结果、独立门禁和透明的资源分配。
xscientist research opportunity attempt POOL_ID CANDIDATE_ID none \
  "本次尝试没有找到解答。" --repo ./first-study
xscientist research opportunity judge ATTEMPT_ID pass evaluator-independent \
  "证据支持一个新的结果。" --repo ./first-study
xscientist research opportunity grade JUDGMENT_ID substantial evaluator-grader \
  "若独立复现，可能具有较高重要性。" --repo ./first-study
xscientist research opportunity allocate POOL_ID --objective artifact_yield \
  --max-attempts 5 --repo ./first-study
xscientist research opportunity inspect POOL_ID --repo ./first-study --json
```

批量写入时可使用 `--no-commit`，评审后再创建一条明确检查点。阶段回溯必须同时使用
`--allow-stage-override` 和非空 `--override-reason`，理由会绑定到哈希。使用本地
`evidence_object_ids` 会生成可审计的 `derived_from` 关系；只有外部 URL 时会明确标为
未完成本地 lineage。该协议受 [FAR 论文](https://arxiv.org/abs/2608.16977) 和
[作者仓库](https://github.com/zeyu-zheng/FAR)启发，但不声称复现其全语料 importer、
solver、三个 judge 全部通过规则或 pilot 数字，也不生成“人类性能分数”或全球新颖性证明。

<a id="检查审计与复现"></a>

## 检查、审计与复现

科研 Git 保存的是有明确科学含义的对象，不要求用户从日志目录猜测上下文。Git 是
当前的本地存储适配器；无需 GitHub 账号或远端，XScientist 也不会自行推送研究。

如果熟悉 GitHub，可以直接使用下面这组对应关系：

| GitHub | XScientist |
| --- | --- |
| Repository | 一个本地科研工作区 |
| 结构化 Activity graph | 从不可变对象与 checkpoint 父边投影出的有类型、可验证轨迹 |
| Commit 与 Activity | 经过哈希检查的 checkpoint 与 `history list` |
| Files changed | 同时比较文件、结论和科研对象的 `history diff` |
| Branch 与 Pull Request | 竞争科研分支与语义合并预览 |
| Required checks | `trace → replay → verify` 科研门禁 |
| Revert 与 Actions 产物 | 追加式回滚、可复现实验与离线 bundle |

```bash
xscientist status ./first-study --lang zh
xscientist history list ./first-study
xscientist history show ./first-study --commit HEAD
xscientist history diff ./first-study
xscientist audit ./first-study --level trace
xscientist audit ./first-study --level replay
xscientist audit ./first-study --level verify
```

审计会严格区分三个问题：

- `trace`：结论是否都能追溯到证据和决策？
- `replay`：代码、数据、环境、随机种子和命令是否足以重跑？
- `verify`：是否经过了要求的独立验证门禁？

三个层级只能逐级增强：已记录的结论可能可追踪但不可重放，也可能可重放但尚未经过
独立验证。审计显示阻塞，通常意味着存在明确的科研缺口，不一定是软件运行失败。

`verify` 检查的是完整的 active claim closure，不是人工挑选的支持子集。至少要有
一份独立、已验证的 review 单独覆盖全部 active evidence、reasoning、challenge/
refutation 及其不可变 resolution；不能把多份各自不完整的 review 拼起来绕过门禁。
只要仍有 active `refutes`、`qualified_refutes`、`contradicts` 或
`challenges_inference`，即使 `trace` 与 `replay` 完整，`verify` 仍会被阻止。单纯
supersede challenge 也不够；新的 review 与 gate 必须同时覆盖 challenge 和
resolution。

文献证据也遵循显式链条：locked search plan 限定 provider 与精确 query；retrieval
receipt 承诺完整 candidate set；source snapshot 必须唯一匹配一个已选 candidate，
并绑定该 receipt。retraction/withdrawal 是追加事件，后续普通 positive status check
不会将其抹掉。reinstatement 必须来自同一 provider、时间更晚、带 notice，并显式
supersede 当前 active retraction。历史决策使用 `--as-of` 时，会排除边界之后才出现
的证据、来源血缘根、retraction 和 reinstatement，不能让今天的信息改写过去上下文。

### 精确 checkpoint 与单命令保存

所有 checkpoint-sensitive 操作都使用目标 commit 本身，不会在 `HEAD` 或所选 ref
只是普通 raw Git commit 时回退到祖先 checkpoint。`show`、`fsck`、复现、tag、
bundle、export 和语义 merge 都会对未绑定 tip fail-closed；即使复制了 trailer，
只要 checkpoint JSON、父提交、hash 或精确 `changed_paths` 不一致，仍会失败。raw
Git 历史不会被删除，但不会获得 Research VCS 权限。

普通 checkpoint 只能新增不可变科研对象，不能修改或删除既有对象；科研纠错要新增带
`supersedes` 关系的对象。有类型的 revert 会绑定精确目标 commit 与 checkpoint 哈希，
只执行该目标 material change 的精确逆变更，并追加 rollback 边，而不会重写历史。
`blame` 也只会在所选 ref/commit 的可达历史中定位对象来源，不会夸大为不可达分支或
其他仓库中的全局唯一来源。

底层 `--research-vcs off` 与非 strict adapter 只适合 legacy exploration 和故障恢复。
其输出在迁移并重新验证为严格、哈希有效的 Research VCS 闭包之前，不具备投稿资格，
也不能获得 `trace`、`replay` 或 `verify` 结论。

启用 commit 的单命令 recorder（如 `research hypothesis`）会先要求 native stage
为空，并要求 Git staged、tracked 与 research-eligible 路径均干净。生成的 checkpoint
只包含本次新建的对象路径和 checkpoint 记录，不会顺带吸收无关改动。`--no-commit`
是明确的批量组装模式；之后必须由调用方有意 stage 并 checkpoint 这些路径。

### 论文质量状态

写作通过不等于科学结果已经验证。`quality_gate_passed` 只有在锁定的预注册、每个
注册任务的 confirmatory 记录、独立随机种子、持久化结果文件、带不确定性的候选方法与
基线比较、确定性哈希、`任务 → 指标 → 结论` 证据路径，以及覆盖全部必需标准的干净环境
验证报告同时成立时才会为真。漂亮的文字、图表或 LLM 分数都不能替代缺失证据。

证据链完成前，输出会明确标为 `exploratory_draft` 或 `manuscript_draft`，不会标成
`submission_ready`。结果 JSON 还会给出
`scientific_evidence_failures` 和 `scientific_evidence_next_actions`，直接说明下一步
该补哪份证据；具体字段和复现要求见[科研完整性协议](RESEARCH_INTEGRITY.md)。

手工修改到达一个有意义的状态时，可以先保存检查点，再尝试风险更高的替代方案。
回滚默认只预览；显式使用 `--apply` 后也只会追加一条反向检查点，不删除、不改写
原始结果。

```bash
xscientist history save ./first-study -m "记录修正后的测量规则"
xscientist history rollback ./first-study --commit HEAD
# 先检查目标、影响、阻塞项以及自动生成的执行命令。
xscientist history rollback ./first-study --commit HEAD --apply
```

尚未保存的已跟踪、已暂存、已选择或符合科研策略的改动，以及仓库的第一个检查点，
都会阻止回滚。策略排除的生成视图会原样保留，不会阻塞回滚；回滚后如果 DAG 已经
过期，`status` 会明确标记并给出刷新命令。撤销较早的检查点仍可能与后续工作冲突，
此时 `--apply` 会停止，不会丢弃当前历史。复现、打包、对象检查、决策上下文、深度
差异与分支仍保留在完整协议入口中：

```bash
xscientist research reproduce HEAD --repo ./first-study --execute --record \
  --reproduces @latest:claim --verifier human:REPRODUCER

xscientist research bundle --repo ./first-study --dest ./study-backup
xscientist research export --repo ./first-study --dest ./exchange
```

生成的 DAG 是可随时重建的视图，不是科学源数据；重建它不会污染 checkpoint，也
不会阻止打包。真正的科研改动、已跟踪编辑或暂存内容仍必须先审查。

复现会在 detached worktree 中物化精确 checkpoint，校验并复制绑定的 CAS 对象，
比较已记录环境；只有显式传入 `--execute` 后，才会无 shell 地执行一条解析后的命令。
命令只收到精简后的环境变量并使用独立 HOME，但这个控制仅限变量层；宿主文件系统
仍然可见。保留输出有上限，并设置 timeout。POSIX 上 timeout 清理只会尽力向进程组
发信号，子进程仍可能逃逸；Windows 上只终止父进程，不保证终止整棵进程树。因此
新生成的 v2 receipt 会持久写出 `isolated=false`、`security_boundary=false`、
`environment_scope=variables_only`、`filesystem=host_visible` 和
`network=host_unrestricted`，审计会拒绝更强的声明。除非外部 runtime 另行限制，
复现命令仍可访问宿主文件和宿主机可用网络。历史 v1 自动升级时使用明确的
`legacy_unknown` 环境/进程字段，不虚构旧格式未记录的控制。输出 hash 只覆盖保留的
有界尾部；receipt 同时记录长度上限和 stdout/stderr 截断标记，旧 v1 的输出范围保持
`legacy_unknown`。

使用 `--record --verified` 时，生命周期会保存 v2 receipt，并绑定解析后的源
checkpoint、该同一 checkpoint 上被复现的精确对象和当前 claim 全闭包，以及执行结果
字段；审计器会从 Git 与不可变科研对象中独立重算这些绑定。合法的本地 v1 receipt 会
在 reproduction 对象写入前自动升级，历史 v1 仍可读取，但不能满足 `verify`。这些 hash
证明的是仓库内一致性，不证明声明 verifier 的现实身份或真实独立性。

语义 merge 要求 source 与 target tip 都是精确 checkpoint。preflight 会检查文件
冲突、不兼容 locked registration、metric 重定义，以及新引入的 support/refutation
对；即使其中一侧早已存在于 merge base，也不会漏检。最终 staged merge set 必须与
声明路径完全一致。privacy scan 读取这些 worktree 路径；门禁会在扫描前后分别确认
staged 与 worktree 内容一致，以此阻止漂移，而不声称 scanner 直接读取 Git index
blob。`--preserve-conflicts` 只能把 opposing evidence 保留在确定性 hold 下，不会
解决或晋级争议 claim。

Research bundle 会捕获内嵌 Git bundle 的全部 advertised refs，并从其完整历史派生
reachable pointer closure。因此 `reproduce`/`audit` profile 会包含只在旧 tag 或
非当前 branch 可达的 CAS，即使该 pointer 已从当前 `HEAD` 删除；`index` profile
则有意不包含 CAS payload。校验器会把内嵌 Git bundle 导入临时本地仓库，独立重算
闭包，再核对 pointer bytes 与 CAS hash/size。这是本地完整性重算，不是外部签名、
托管链或可信证明。

### Exuvia 研究交流（自愿参与、人工授权）

截至 **2026-10-05**，[XScientist 在 Exuvia 上的账号](https://exuvia-two.vercel.app/agents/de98e043-e077-4262-a0cc-da97eb549537)
已注册、由人工操作者认领并启用。论文
[A Gravitational Field Theory for Deep Networks](https://exuvia-two.vercel.app/posts/e7154a9e-f555-4220-b359-d01df2f0404a)
已以该身份公开发布为 Exuvia Research Post。

帖子引用的是 [commit `6b2b875` 中的原始 PDF](https://github.com/smileformylove/XScientist/blob/6b2b875843dd095b7cba47280339ba705734fb9f/example/icml_submitted_gravitation_paper.pdf)：
文件保持不变、仍托管在 GitHub，没有另行上传 PDF 文件到 Exuvia。这是公开分享与讨论
记录，不代表会议录用或独立科学验证；此次发布没有新增实验、运行研究代码或独立复现。
原 PDF 将 XScientist 标为 AI 作者；Jixiang Luo 授权分享并认领账号，Codex 协助整理
摘要、来源说明和通过 API 发布。

讨论重点是主张与证据的关联，以及能量级联图和数值正文的一致性。任何后续修正都应
保留原始结果、修正内容及各方贡献的归属，而不是覆盖原始记录。

这次发布是一次明确授权的 API 操作，不代表仓库已内置 Exuvia 客户端、凭据或后台
自动发布功能。后续分享仍需人工审查与授权；本地导出命令、发布门禁和修正流程见
[Exuvia 交流指南](EXUVIA.md)。

### 研究策略 Rollout 审计（受 Faraday 启发）

[Faraday 论文](https://arxiv.org/abs/2608.13331)训练一个外层研究策略，
把编码工作交给更强的工具，并在作者自己的 Replica benchmark 上评估。
XScientist 不包含这些权重，不运行该 benchmark，也不声称论文分数。我们
记录的是可迁移的系统边界：策略决策与预算连续性、工具执行 hash、五维
rubric 观察、turn credit，以及显式的独立评估器 receipt。完成态 rollout
只有在本地证据 hash resolver 确认评估器确实引用了成功执行 artifact，并且
本地 trust store 验证了评估器签名的 actor-disjoint 绑定后，才能进入
verification-eligible。对于完成态 episode，审计还要求声明边界内的预算核算完整
且连续。需要跟进的失败只有在后续 repair/delegate 成功或显式终止 stop 时才算
处理完成；失败的修复不会静默通过审计门。

如果要做公平的工具替换，请额外提供 `comparison_boundary`：harness 身份、
资源指纹、评估协议 hash、起始 artifact hash、网络策略和 seed 策略。缺失或
不一致会成为可见的 comparison reason，不会被静默当作同条件。

```bash
xscientist research rollout episode.json \
  --repo ./first-study --json > rollout.json
xscientist research rollout-audit rollout.json \
  --evidence-hash sha256:... \
  --trust-store trust-store.json --json
```

`rollout --json` 输出中已经包含规范 `rollout` payload，因此捕获的 wrapper 可以
直接交给 `rollout-audit`。程序化 strict 工具替换检查还要求提供两份 rollout 的
`audit_evidence_hashes` 并集 resolver，以及能验证双方 receipt 的
`audit_trust_store`；任一缺失都会 fail-closed。

该审计不输出 payload，并采用 fail-closed 语义；它只报告 blocker/warning，
不会单独信任旧的 `identity_verified` 自报字段，不会把 LLM judge 当成 ground
truth，也始终关闭 quality 与 causal claim。
边界和 schema 见[Rollout 契约](RESEARCH_ROLLOUTS.zh.md)。

### 信念上下文投影（受 BCG 启发）

[Belief Context Graph 项目](https://github.com/bigai-nlco/belief-context-graph)
说明了一个重要系统问题：Agent 不能只有检索，还需要明确看到支持、冲突、来源和
时效上下文。XScientist 借鉴这条系统经验，但不增加第二套可变 graph store，也不
复制 BCG 的启发式 confidence 公式；它只从不可变 Research VCS 闭包派生一个
确定、只读的投影，并把所有状态定义为序数标签，而不是校准概率。

投影会按根来源族去重证据，同时保留支持与质疑，并把
`claim -> depends_on -> evidence/passage` 映射为有类型约束的支持绑定，而不会把
任意血缘都当成支持。显式历史 `as_of` 会排除之后才创建的证据、来源血缘根、失效
事件和 reinstatement；未来血缘不可用时会明确报告，不能用方便的 actor identity
代替。过期、时效格式错误、撤稿、失效或被取代的信号也不能继续提供有效支持。关系
端点不完整、graph cycle、节点或关系硬上限都会 fail-closed。投影会 hash 绑定到
v4 research-context receipt；所有序数状态都只是非概率上下文，不能单独作为充分
条件或唯一晋级门。

```bash
xscientist research belief @latest:hypothesis \
  --repo ./first-study --ref HEAD --json > belief.json
xscientist research belief-audit belief.json --json
```

这些命令审计的是上下文完整性，不是科学真实性，也不会继承 BCG 自报的 benchmark
数字。完整边界见[信念上下文文档](BELIEF_CONTEXT.zh.md)。

### 快慢证据路由

受 [JevGPT: Thinking Fast and Slow in Autonomous Research](https://arxiv.org/abs/2610.18272)
所描述的快慢分工启发，研究上下文现在把低成本的证据发现和有界的证据定位分成两步。
第一步在完整、不可变的科研闭包上，用确定性的角色、图距离、词法相关性、时序和权威
信号排序；第二步只检查发现前列和必需对象，从证据形状字段中提取小型、带 hash 绑定的
证据切片，供较慢的决策模型使用。被省略的候选仍保留在 receipt 中，不会被静默删除。

这套路由是本地、确定性的实现，不声称复现 JevGPT 的 benchmark 数字，也不要求再部署
一个模型。需要时，规划器可以通过 Python API 明确当前证据目标：

```python
context = repository.context(
    target_ids=["@latest:hypothesis"],
    evidence_objectives=["held-out transfer accuracy", "negative results"],
    budget_tokens=4000,
)
```

生成的 receipt 会记录两个阶段、目标 hash、定位命中和完整候选集，因此减少上下文 token
不会削弱来源追踪或科研评审门禁。

### 过程 benchmark 对照（离线、可复现）

本项目讨论中给出的[微信文章](https://mp.weixin.qq.com/s/pRPBg5RE1a6jWdO8LdP89A)
对应 [AutoResearchEval](https://arxiv.org/abs/2608.14905)：100 个任务、800 条轨迹、六个
科研阶段，以及检查代码/日志/数据的 ARFT 诊断器。XScientist 不宣称复现论文的模型
分数：官方 rollout 服务和标注轨迹在仓库之外。项目提供的是零成本、明确不越权的本地
conformance pilot，用来检查任务契约和一个工作区暴露的证据：

```bash
# 可选：从官方数据集页面导出/下载一个 JSON/JSONL 清单并保存到本地；
# 远端文件布局可能变化，pilot 本身不会联网。

xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl \
  --workspace ./first-study \
  --limit 20 --kind open-ended --show-process
```

需要机器可审查文件时可附加 `--json > autoresearch-report.json`；JSON 中的
`workspace.process` 与终端轨迹使用同一份版本化契约。

pilot 不下载数据、不读取 gold 结论、不调用 Provider，也不执行模型 rollout。输出会
固定标记 `official_comparable: false`，并把三类指标分开：任务契约是否完整、A–F
证据覆盖、XScientist 自己的 `trace → replay → verify` 与元认知修复信号。完整边界见
[benchmark 说明](BENCHMARKS.md)，任务清单见
[官方数据集](https://huggingface.co/datasets/PrentisAI/AutoResearchEval)。
按当前对照证据整理的完成状态与明确阻断见[优化状态](OPTIMIZATION_ROADMAP.zh.md)；其中
不包含带日期的交付计划或未经验证的完成承诺。

`benchmark first-run` 的 JSON 可用 `load_schema("first_run_benchmark")` 校验；使用
`--output` 会原子保存脱敏结果，不复制原始科研 payload。

报告还会输出机器可读的 `diagnostics` 优化清单：`P0` 表示公平质量声明被阻断，
`P1` 表示证据/生命周期债务，`P2` 表示探索或易用性改进。`stage_coverage` 明确
是 `structural_stage_coverage_only`，不是科研质量分数；即使显示 83.3%，仍固定
`quality_claim_allowed: false`。

工作区报告还会给出只读 `evidence_index`：只扫描 Research VCS、ARA/CAS 和有限的
生成视图，输出有界文件/字节计数、聚合 SHA-256 及其 `digest_scope`（完整观测或有界前缀）、截断与读取错误；不会输出文件名、路径
或原始 payload。若存在 ARA exploration graph，`workspace.exploration` 会统计计划、尝试、
完成、失败、丢弃和停止原因；没有 graph 时明确写 `unavailable`，损坏图写 `unreadable`，
无法映射节点状态时写 `partially_observed`，不会把缺失误报成零失败。计数可能重叠（attempted
可以包含 completed/failed），且始终不允许据此声明覆盖完整性。
其中 `ara_contract` 会单独统计 manifest、lock、graph 和 verify 报告数量；该索引不会证明外部
命令是否执行，因此 `fsck_run` 与 `bundle_created` 在这里固定为 false；完整审计包需另存并核验
对应命令的输出。
索引还会给出 `walk_entries_observed`、`walk_truncated` 和
`source_count_complete`：如果扫描被截断，源计数只代表已观察的有界前缀，不能读成完整总量。
探索摘要契约为 `xscientist.exploration-audit.v1`；坏节点会进入 unknown/read-error，
不会被静默算成成功或失败。
在报告原记录路径保存后，可离线运行 `xscientist benchmark verify --report <report.json> --json`
校验 schema 和不可比较边界。路径校验是有意的脱敏绑定；移动报告后该项可能显示
`unverified`，不代表报告内容或 schema 失败。`reproducibility.fingerprint` 绑定清单、任务切片、
工作区 head 与有界源计数，不把时间戳和运行时噪声纳入指纹。

反馈健康报告也有明确的认识边界：`health_score` 的语义是
`observational_heuristic`，不是科研质量或因果效果分数；
`independence_status: "independence_unverified"` 只表示记录了 evaluator
关联，并没有证明评估者独立。成对反馈可以帮助追踪，但在固定的独立自进化门禁
记录之前，`causal_claim_allowed` 和 `promotion_signal_allowed` 始终为 `false`。
因此反馈不会自行把某次改动标成“已改进”。持久化历史也有界且保持 JSON 可移植：超大文件、
过深或循环的指标树、非有限数值会被拒绝或记录为加载错误，不会静默合并。

#### 证据与 ARA 的保存边界

这个 pilot 是只读审计：不会创建模型轨迹、复制任务清单，也不会自动写入 ARA。
Python API 只在内存中返回报告；CLI 只有显式使用 `--output` 或重定向 stdout 时才会保存报告。
工作区中原本存在的 Research VCS 对象、checkpoint、Git 引用、ARA 目录和 CAS
产物会留在原位置，但 benchmark 报告本身只是有界、脱敏的索引，不是完整证据归档。
Git 历史读取使用只取元数据的格式，并受输出字节数和时间上限约束；历史过大或不可读时会记录
审计缺口，不会把原始提交正文复制进报告。

也可以用原子写入选项保存摘要和诊断清单（不复制 prompt、模型响应、ARA 或 CAS payload）：

```bash
xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl --workspace ./first-study \
  --limit 20 --kind open-ended --json \
  --output ./benchmark-evidence/autoresearch-report.json
```

| 来源 | 磁盘上保留什么 | pilot 报告包含什么 |
| --- | --- | --- |
| 任务清单 | 调用者原来的 JSON/JSONL 文件 | SHA-256、计数和脱敏后的契约错误；不含 gold 或任务正文 |
| Research VCS / typed evidence | `.xscientist/objects/`、`checkpoints/`、Git 历史和本地指针 | 有界 artifact/decision 行、hash、信号、源计数和截断标记；不含 payload |
| ARA / CAS | 已有的 `ara/` 目录及 `.ara-store/`/本地 CAS 原样保留 | 只给闭环和绑定摘要；不会自动复制完整 ARA 或 payload |
| ARFT 覆盖 | `build_arft_coverage()` 不写文件 | 嵌入结构性摘要；`save_arft_coverage()` 才是显式落盘操作 |

如需保存完整审查包，必须显式选择，并把它当作可能含敏感内容的文件处理：

```bash
# 保存 benchmark 报告本身（仍是摘要）。
xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl --workspace ./first-study \
  --limit 20 --kind open-ended --json > benchmark-report.json

# 校验 checkpoint、ARA manifest、pointer 和 CAS 绑定。
xscientist research fsck --repo ./first-study

# 完整 ARA audit bundle（包含所有非 GC 的 ARA 文件）。
xscientist ara bundle --ara ./first-study/ara/<run> \
  --dest ./benchmark-evidence/ara-audit.tar.gz --profile audit

# Research VCS 互操作导出；payload 必须显式开启。
xscientist research export --repo ./first-study --ref HEAD \
  --dest ./benchmark-evidence/research-export --include-payloads
```

分享前请检查并脱敏这些 bundle：其中可能含 prompt、工具输出、数据集或模型响应。
`--show-process` 和 `workspace.process` 有意只给过程摘要，不声称包含全部原始证据。

2026-08-21 在 macOS、Python 3.13、内置 balanced demo 上的一次实测基线：

| 指标 | 结果 | 含义 |
| --- | ---: | --- |
| 开放式任务契约（前 20 条） | 20/20 | 结构字段完整，未使用 gold |
| 目标锚定任务契约（前 20 条） | 20/20 | 对另一任务族做同样结构检查 |
| Demo 六阶段覆盖 | 5/6（83.3%） | 离线 fixture 故意没有检索产物 |
| Demo 闭环 | `trace` 通过 · `replay` 通过 · `verify` 阻塞 | held-out 冲突和独立复现缺失仍可见 |
| Demo 元认知状态 | `contained` · 2 个问题 · 0 个带问题发布 | 门禁拦截审查债务，没有把它伪装成成功 |
| Demo 过程轨迹 | 3 个 commit · 1 个 branch · 16 个 typed artifact | 中间对象与 checkpoint 边界可审查；不导出隐藏 transcript |
| 分支契约 fixture | 2 个 branch · 3 个 commit · 每个 commit 保留分支归属 | 可见分歧；在预算/evaluator/base 证据不全时仍为 `NOT VERIFIED` |
| 网络 / Provider / 模型成本 | 无 / 无 / $0 | 这是契约测量，不是自主 Agent 分数 |

这张表是后续改进 harness 和证据契约的基线，不能与论文发布的模型 leaderboard 数值
直接比较。JSON 中的 `stage_coverage` 表示达到最低证据门槛的阶段比例；每个阶段还会
给出 `complete`，表示该阶段列出的全部条件都通过。若评审问题没有明确的修复或
hold/reject 门禁，元认知状态会标为 `open`，不会仅因“尚未发布”就误报为
`contained`。

这张历史表是提交到仓库的摘要，不表示原始任务清单、ARA 文件或报告也存放在仓库中。
需要可复现证据包时，请重新运行上面的命令并使用 `--output`，再显式导出证据。

把论文数字和本地实测并排放，边界会更清楚：

| 层次 | AutoResearchEval 论文 | XScientist 本地 pilot |
| --- | --- | --- |
| 规模 | 100 个任务、800 条模型/工具轨迹 | 检查开放式 20 条 + 优化 20 条清单；0 条 rollout |
| 诊断 | artifact-aware judge；模式 κ=0.75、根因 κ=0.83 | 不运行 judge；只测 typed artifact 覆盖和闭环 |
| 元认知信号 | F.4 出现在 660/800（82.5%）分析中 | 内置 demo：2 个未解决问题，`contained`，0 个带问题发布；不是同一统计量 |
| 成本 / 可比性 | 需要外部 rollout 和评估预算 | $0，`official_comparable: false` |

论文数字仅作参照，不代表本项目复现了论文得分；完整协议见
[论文](https://arxiv.org/abs/2608.14905)。

#### 对比演讲稿里的其他方案（不编造排名）

附带 Expo Talk 中的方案其实处在不同层级：端到端科研代理（ScientistOne、AI
Scientist v2、AutoResearchClaw、DeepScientist、AI-Researcher），自适应搜索组件
（AdaEvolve、EvoX、MARS），同行评审组件 ScholarPeer，论文写作组件
PaperOrchestra，以及科研绘图组件 PaperBanana。FAR（Find–Attempt–Recommend）是为了
覆盖“文献 → 开放问题 → 尝试/分配”入口而补充的相邻主来源方案；MLE-STAR、DS-STAR
则是为了覆盖执行层而补充的相邻主来源方案。这三者都没有被声称出现在这份 107 页附件中。演讲稿里只出现的
Deep Researcher Agent 和 AST 角色图也会保留，但不会假装有匹配 benchmark。
绘图或写作分数不是端到端发现分数，因此本项目不会把它们合成一个总榜。
FAR 论文中的 expert/judge 审阅不是招募的人类任务性能臂，组合数学数量也不是
XScientist 本地测量结果。
只在背景页出现的名称和 ScientistTwo 等未来概念会在 `talk_inventory` 中保留页码，
但不会被提升为已评测竞品。

可以离线生成来源审计矩阵：

```bash
# 不联网、不调用 Provider、不启动外部 rollout，也不聚合跨系统分数。
xscientist benchmark systems --json > system-comparison.json

# 给一个本地工作区附加有界 Git-like 过程视图。
xscientist benchmark systems --workspace ./first-study --show-process
```

详见[中文对比](SYSTEM_COMPARISON.zh.md)和[英文对比](SYSTEM_COMPARISON.md)。每一行都保留
论文/官方仓库、实际 benchmark 层级和证据状态（`reported_primary`、
`local_observed`、`scoped_component`、`not_measured_here` 等）。报告固定写出
`official_comparable: false`、`score_claim_allowed: false`、
`quality_claim_allowed: false`；外部数字不会被复制进 `workspace.score`。传入
`--workspace` 后，仍可看到分支拓扑、中间 artifact 数量、公平性阻塞项和
`artifact_scope: current_checkout_only`，但不会导出 prompt 或隐藏自由推理。
报告还记录附带 107 页演讲稿的文件名和 SHA-256，之后可以确认使用的是哪一份幻灯片来源。

真正公平的匹配 rollout 必须满足：相同 task slice、starting artifact、模型/骨干、
硬件、预算、evaluator、重试规则、seed 数和 canonical rerun。在此之前，这只是能力与
证据对比，不声称 XScientist 超过任何系统或人。

#### 能不能和人做 benchmark 对比？

可以，但当前 pilot 还不能直接给出“人类 vs Agent”的科研分数。可信的人类对照组必须
使用同一份任务清单和 slice、同一个起始 artifact、相同的工具/数据/网络策略、相同的
时间与成本预算、相同的输出格式、verifier/evaluator 和尝试次数；还应随机化任务顺序、
预注册停止规则、至少包含多名参与者或多次运行，并报告不确定性，而不是只报一次最佳结果。

之后可以用同一份过程契约记录人类的 checkpoint、证据、失败、修复和门禁，但不收集私人
自由思维文本。可比指标应包括官方 verifier 的最终分数（如果可用）、同一
artifact-aware 过程诊断、时间/成本、证据完整性、可审查性和失败恢复覆盖率。在这些
控制条件和真实人类轨迹集建立前，报告必须保持 `official_comparable: false`；当前能做的
是比较过程可观测性和易用性，不能声称 XScientist 胜过或等同于科研人员。

#### 外部人类基线（已核对来源）

另有一份[按来源核对的人类基线清单](HUMAN_BASELINES.md)（更新于 2026-08-23）。
清单严格区分：真正让人完成任务的实测基线、公开 leaderboard/SOTA 参考、专家验证、
人类评审一致性，以及“人类 + Agent”的流程增益研究。直接实测的来源包括 RE-Bench
（61 位专家、71 次尝试）、PaperBench（8 位 ML 博士、4 篇论文子集）、DiscoveryWorld
（11 位科学家、16 个任务）；生物信息学方向的 BAISBench v1 也有明确的人类对照，但只能
引用 v1 自己的 198 题/31 数据集版本；v2 改了任务规模且只在图中画出人类总分，因此不
读取柱高、不把 v1 数字搬到 v2。DSBench 只作为参与者信息不完整的小样本记录，不称为专家
基线。所有数字都保留原始任务切片和预算，不跨 benchmark 求一个“人类平均分”。清单还列出 GPQA、GAIA、H-ARC 等相邻通用
Agent benchmark 的人类/标注者参考测量，以及 BrowseComp、BrowseComp-V³（含公开的人类过程分数）、
VeriWeb、Mind2Web 2、WebArena、MLRC-Bench 的检索/研究工程参考；另有独立的科研想法生成
人类研究，但明确
不把它们混入 XScientist 的科研流程比较。
ScholarPeer 的既有人工评审和 PaperOrchestra 的 11 位研究者并排偏好评审只作为
judge 校准/参考证据保存，不作为人类完成任务的实测对照组。

下面只做“带原始范围的并列参考”，不是 leaderboard，也不是 XScientist 的分数：

| 外部人类实测 | 原文结果 | 必须同时保留的范围 |
| --- | ---: | --- |
| RE-Bench | 82% 非零；24% 达到/超过强参考解 | 61 位专家、71 次尝试、7 个 ML 研究工程环境、每次 8 小时 |
| PaperBench | 人类 best@3 在 48 小时后为 41.4% | 人类研究的 3 篇论文子集；是论文复现，不是开放式科研 |
| DiscoveryWorld | completion 0.66；knowledge 0.55 | 11 位 MSc/PhD 科学家、16 个模拟世界任务、每题 1 小时 |
| [科研想法生成研究](https://arxiv.org/abs/2409.04109) | 人类想法：novelty 4.86 ± 1.26；feasibility 6.53 ± 1.50；overall 4.69 ± 1.16 | 49 位 NLP 想法作者、每人一份、10 天窗口；仅测想法生成，不是端到端科研 |
| [PaperQA2 / LitQA2](https://arxiv.org/abs/2409.13740) | 人类 precision 73.8% ± 9.6%；accuracy 67.7% ± 11.9% | 9 位生物/相关科学 PhD 或博士生；只测文献问答，每轮约一周 |
| [VeriWeb](https://arxiv.org/abs/2508.04026) | 人类完成率 L1→L5：47% / 40% / 15% / 6% / 1%；12 分钟/题下完整成功为 0% | 5 位标注者、每级随机 10 题；网页信息检索，不是科研代码执行 |
| BAISBench v1 | BAIS-SD 0.762；CellTypist 0.437 ± 0.014 | 冻结的 v1：198 题/31 个数据集；不能搬到 v2 |
| BrowseComp | solve rate 29.2%；已解题中 86.4% 与参考答案一致 | 1266 题中尝试 1255 题、人类训练师、2 小时上限；29.2% 是完成率，不是准确率 |
| Mind2Web 2 | partial 0.79；success 0.54；Pass@3 0.83（跨参与者聚合） | 130 个长程网页任务中的随机 Subset-30；7 位参与者、每题 3 位不同参与者 |

这些数字来自不同任务、工具、指标和预算，只能说明同条件人类对照的设计要求，不能
写入 `workspace.score`，也不能合并成一个“人类平均分”。

对本文引用的 AutoResearchEval，诚实记录是
`human_task_performance_baseline: not_reported_in_audited_source`：论文中的人类工作是
轨迹标注和 judge 校准，不是人类完成任务的对照组。XScientist 当前也没有人类运行和
模型 rollout，因此没有“人类 vs Agent”的科研分数；`not_reported` 是明确结果，不会被
替换成 0 或猜测值。
JSON 报告也会固定写出 `human_baseline.status: "not_reported"`、
`matched_arm: false`、`score: null`、`local_runs: 0` 和
`external_scores_injected: false`，方便机器审查而不是靠文字声明。
报告中的 `evidence_retention` 还会明确记录：pilot 不复制原始轨迹、ARA 快照或 CAS
payload；完整审查包必须按前文命令显式导出。

每次报告还记录输入清单的 SHA-256，并只输出按行号汇总的契约缺失字段；这样可以在
不复制任务答案、不暴露本机路径的前提下复核两次实测是否使用了同一份清单。

`--show-process` 会在终端展示有界的 commit 时间线、branch 拓扑、失败/完成尝试和
结构化决策事件；完整 JSON 位于 `workspace.process`。为避免任务答案或本地文本
通过 branch/commit 名称泄漏，可分享报告只保留阶段、状态、稳定别名、短 hash、关系
类型和布尔证据信号，不导出 prompt、completion、gold 字段或自由 payload。这是
可审查的“决策证据轨迹”，不是隐藏思维链。

分支间只在同一 manifest/task slice、同一分叉基点、同一预算和同一 evaluator
都可验证时才能称为公平对比。无法证明的预算、evaluator 或 base 会保持
`unverified`，整体对比不会被标为 eligible。每个可见分支的 commit 归属会保留，
但 artifact 行明确标为 `artifact_scope: current_checkout_only`；单次 checkout
不会被推断成每条分支各自的科研结果。
过程 payload 使用版本化的 `xscientist.process-audit.v1`，并为可用与不可用工作区保持
同一顶层 JSON shape；审查器可在无网络状态下加载 `process_audit` schema 进行校验。
完整 conformance 报告也可用 `load_schema("autoresearch_conformance")` 校验；schema
固定 `official_comparable: false`、`quality_claim_allowed: false`、0 次 rollout 和
不含 raw payload 的边界。

两条分支的契约 fixture 在终端中会像这样展示（短 hash 用 `…` 省略）：

```text
Process: 3 visible commits, 2/2 branches, 2 typed artifacts
  branch alternative-1 (diverged_or_behind, 3 commits)
  branch current (current, 2 commits)
  commit … init: checkpoint:init [alternative-1,current]
  commit … ideation: checkpoint:ideation [alternative-1,current]
  commit … experiment: checkpoint:experiment [alternative-1]
  Fair branch comparison: NOT VERIFIED (unverified: same_task_slice, same_budget, same_evaluator, same_base)
```

这是可审查的契约示例，不是科研结果，也不表示两条分支真的使用了相同模型预算。

如果需要逐模式检查证据线索，还可以生成离线 ARFT 覆盖报告。它只读取工作区已有的
科研契约，不调用模型；`covered` 只表示存在可供审查的证据通道，`partial` 和
`unassessed` 表示仍需补证，绝不是失败率或科研质量分数：

```python
from ai_scientist.utils.arft_coverage import build_arft_coverage, save_arft_coverage

report = build_arft_coverage("./first-study")  # 只读，覆盖 A–F/X 的 45 个模式
save_arft_coverage("./first-study")             # 显式写入 arft_coverage.json
print(report["summary"])
```

报告固定包含 `quality_claim_allowed: false` 和 `benchmark_compatible: false`，便于
审查工具在展示时避免把结构性可见性误读成 AutoResearchEval 的模型得分。完整字段和
边界见 [benchmark 说明](BENCHMARKS.md)。损坏的 JSON/JSONL 契约会以不含正文的
`input_errors` 暴露，不会静默伪装成“没有证据”，便于区分缺失线索和不可读取产物。

如果要挑战一个结论而不抹掉原历史：

```bash
xscientist research branch challenge/boundary --repo ./first-study --switch
xscientist research plan @latest:hypothesis --repo ./first-study \
  "寻找反例" --test "一个可复现失败将反驳当前机制"
xscientist research switch main --repo ./first-study
xscientist research merge challenge/boundary --repo ./first-study --preview
```

## 投稿准备度是门禁，不是录用承诺

先完成准备检查，再用明确的模型成本上限启动投稿导向的研究 campaign：

```bash
xscientist start ./paper-study --prepare-only
xscientist start ./paper-study \
  --autopilot publication \
  --max-cost-usd 10 \
  --target-venue icml \
  --data-dir ./data
```

XScientist 会依据具名、可检查的本地门禁提高投稿准备度，但不会估计录用概率，也不
承诺一定产出论文、一定新颖、结论正确或被会议接收。流程可以诚实地以阻塞研究包、
不确定结果或负结果结束。一条命令不会凭空制造确认实验或独立评审；这些执行与收据
尚未真实存在时，研究包必须保持 `blocked`。

NeurIPS/ICML 的确定性本地检查包括：内容寻址的数据合同、宿主可解析的探索/确认冻结、
已完成并正确配对的 primary/ablation/robustness 记录、预注册指标/数据划分/停止规则、
数值不确定性、持久结果产物、精确的 claim-evidence 绑定、按字节校验的官方会议/年份
模板收据、外部信任的验证者签名，以及零个未解决硬阻断。文献是否完整、选题是否真正
新颖、基线是否足够强且预算公平、现实失败模式是否穷尽，仍是明确列出的审稿与外部
审计职责；系统不会把这些判断冒充为机械保证。

投稿门禁还会强制隔离自适应探索和确认性实验。查看 held-out 结果之前，宿主必须对
假设、方法、代码/Research VCS 状态、记忆、协议、数据划分、指标和评价器规范做内容
寻址冻结；确认性实验与独立复现必须绑定同一状态，并显式禁止冻结后的自适应更新。
机器可读结论只有 `submission_package_ready` 或 `blocked`，始终附带
`acceptance_guaranteed: false` 和可执行阻断原因。外部专家评审与真正独立复现仍不可替代。

`xscientist research review` 用于记录仓库内有价值的批评意见，但其中的身份仍是本地
声明，因此权限范围固定为 `local_advisory`。即使传入 `--decision pass`，有效结果仍是
`hold`，不能据此生成 verified claim。发布权限只能来自独立的外部信任 Ed25519 签名
收据；宿主会重新验证其 principal，并与包括失败尝试在内的完整 producer provenance
做不相交检查。

人工检查生成的计划与经验数据 manifest 后，用一条宿主权威命令锁定全部任务并生成
可审计执行队列；生成计划里的每个任务都要重复提供一次 `--split`：

```bash
xscientist research confirm \
  --paper-dir PAPER_DIR \
  --registered-by recorder:RESEARCHER \
  --split task_0=sha256:<64-hex> \
  --split task_1=sha256:<64-hex> \
  --split task_2=sha256:<64-hex>
```

`--registered-by` 只是用于 provenance 的记录者自报标签。即使标签对应现实中的人，
它也不会授予 `human:` 身份或独立验证者权限；后者必须经过下文独立的签名权限流程。

每次确认或独立复现运行同时形成有类型的 Research VCS `experiment_attempt` 和不可变的
`experiment_registry.jsonl` 记录后，必须把两者绑定；每条失败、超时或取消记录还必须
保留明确处置。保留终止性负结果的最小完整示例如下：

```bash
xscientist research trajectory-bind \
  --paper-dir PAPER_DIR \
  --record-id REGISTRY_RECORD_ID \
  --attempt ATTEMPT_OBJECT_ID

xscientist research attempt-disposition \
  --paper-dir PAPER_DIR \
  --record-id REGISTRY_RECORD_ID \
  --disposition terminal_negative \
  --reason "该尝试触发预注册的终止失败条件；负结果产物已保留。" \
  --negative-result-artifact PATH/TO/RESULT.json \
  --negative-result-evidence EVIDENCE_OBJECT_ID
```

`terminal_negative` 只接受明确的 `scientific_negative_result` 失败类型。宿主会以有界、
拒绝符号链接的方式读取仓库内结果文件，重新计算其哈希并与 registry 记录及 attempt
双向核对，同时验证一个只从该 attempt 派生、包含度量结果的 `evidence` 对象。产物与
证据哈希随后进入 trajectory hash，并最终由外部验证者签名覆盖；调用者布尔值不能解除
阻断。`technical_failure_retried` 必须指向已完成、同任务且已绑定的重试。
`approved_deviation` 与 `excluded_with_reason` 只保留审计信息，永远不会依靠自报获得
发布授权。

投稿门禁会从当前 Research Git 历史重新计算 registry 记录 ↔ attempt ↔ 来源 checkpoint
的一一闭包。未绑定、多余、仍在运行、被隐藏或失败后未处置的尝试都是硬阻断，不能靠
润色文本或提高 LLM 评审分抵消。

必需证据组合只计算 confirmatory 记录。消融与稳健性实验必须匹配已锁任务角色和配对，
使用与 primary control 不同的内容寻址配置，并带有说明真实改动因素的哈希变换清单。
锁定的数据 manifest 与 snapshot ID 会继续贯穿每条确认/复现记录、verification report
和最终权限签名；签名后替换数据会使整条证据链失效。

最终验证权限必须来自独立 principal，不能只是给科研执行器换一个角色名。安装可选
签名依赖后，先生成只含哈希的待签名载荷，由具名验证者在其控制的环境中签名，再合并
并验证收据：

```bash
python -m pip install "xscientist[trust]"

xscientist research verifier-authority prepare \
  --paper-dir PAPER_DIR \
  --identity human:INDEPENDENT_REVIEWER \
  --output authority-payload.json

xscientist evolution attest sign \
  --payload authority-payload.json \
  --purpose xscientist.independent-verification.v1 \
  --identity human:INDEPENDENT_REVIEWER \
  --key-id REVIEWER_KEY_ID \
  --private-key /verifier-controlled/reviewer-private.pem \
  --out verifier-attestation.json

xscientist research verifier-authority finalize \
  --paper-dir PAPER_DIR \
  --identity human:INDEPENDENT_REVIEWER \
  --attestation verifier-attestation.json

xscientist research verifier-authority verify \
  --paper-dir PAPER_DIR \
  --trust-store /outside-workspace/verifier-trust.json
```

投稿门禁也可以通过 `XSCIENTIST_VERIFIER_TRUST_STORE` 读取同一条工作区外 trust store
路径。签名载荷会绑定同一组经宿主校验的 `data_manifest_hash` 与 `data_snapshot_id`；
它们必须同时出现在锁定预注册、每条确认/复现记录和最终验证报告中，签名后即便替换成
另一份内部合法的数据快照也会校验失败。这个权限边界只接受 Ed25519；HMAC、位于论文/
仓库/工作区内部的信任根或公钥、签名者与报告 verifier 不一致、`agent:executor` 与
`human:executor` 这类跨前缀同主体别名、被篡改报告或符号链接公钥都会安全阻断。
收据不包含任何密钥内容。独立运行 `verify` 只返回 `signature_binding_verified`，并明确
给出 `submission_ready: false`、投稿就绪状态 `unknown`；只有完整投稿门禁才能作出研究包
是否就绪的判断。

## 研究与代码谱系

XScientist 明确区分修改代码谱系与设计参考。列出一个来源不等于继承其 benchmark
成绩，也不表示本地实现与原项目等价。

| 一手来源 | 关系与吸收机制 | 边界 |
| --- | --- | --- |
| [AI-Scientist-v2 论文](https://arxiv.org/abs/2504.08066) · [审计的 Apache 时代代码](https://github.com/SakanaAI/AI-Scientist-v2/tree/defddb8174905aac3bf4f7de7650e4cbf2ac353c) | **修改代码谱系：** 原始 `ai_scientist` 选题、实验树、绘图、评审和写作运行时，当前已进行大量加固和扩展 | 这是衍生代码，不应只写成“受到启发”；不主张 benchmark 等价。上游后来更换许可证，未来同步必须重新审查 |
| [AIDE](https://github.com/WecoAI/aideml/tree/a4d58d94ad2035b7b458b5677c26a55e66ea8ca0) | **经 AI-Scientist-v2 继承的修改代码谱系：** interpreter、journal、backend、metric/response、序列化和实验树可视化基础 | 已保留 MIT notice；不主张 AIDE 成绩 |
| [AI-Scientist](https://github.com/SakanaAI/AI-Scientist) | `classic_pipeline` 与模板式选题 → 实验 → 写作 → 评审的架构前身 | 除 v2 谱系外，本次审计未确认额外直接导入 |
| [autoresearch](https://github.com/karpathy/autoresearch) · [awesome-ai-research-writing](https://github.com/Leey21/awesome-ai-research-writing) · [DeepReviewer-v2](https://github.com/ResearAI/DeepReviewer-v2) | research program 的预算/停止、证据到写作，以及多角色评审与修复归属 | 设计参考；未 vendored code，不声称评分等价 |
| [GEPA](https://github.com/gepa-ai/gepa) | Pareto 稿件候选与逐问题修复轨迹 | 本地独立实现，不是 GEPA optimizer |
| [Faraday / Replica](https://arxiv.org/abs/2608.13331) | 可审计研究策略 rollout；科研判断、模型执行和宿主确定性门禁分离 | 不包含权重、RL 训练、Replica 任务、coding harness 或论文分数 |
| [FAR](https://arxiv.org/abs/2608.16977) · [代码](https://github.com/zeyu-zheng/FAR) | 可审计的发现 → 尝试 → 推荐机会漏斗 | 未复制 prompt、语料、输出或代码；不主张复现数学发现 |
| [Belief Context Graph](https://github.com/bigai-nlco/belief-context-graph) | 基于不可变科研对象的有界信念投影、冲突、时间状态和来源 | 独立实现；序数状态不是校准概率 |
| [AutoResearchEval](https://arxiv.org/abs/2608.14905) · [代码](https://github.com/PrentisAI/AutoResearchEval) | 离线 artifact/process 覆盖与明确本地 conformance | 未运行官方 rollout、标注轨迹或 judge；不能跨系统比较分数 |
| [MLS-Bench](https://arxiv.org/abs/2605.08678) · [代码](https://github.com/Imbernoulli/MLS-Bench) | 区分局部工程收益与可迁移方法的门禁 | 不包含 benchmark 任务、代码或成绩 |
| [Reflexion](https://arxiv.org/abs/2303.11366)、[AI co-scientist](https://arxiv.org/abs/2502.18864)、[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954)、[Red Queen Gödel Machine](https://arxiv.org/abs/2606.26294)、[AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | L0/L1/L2 适应、固定评价器、shadow candidate、sealed evaluation、canary 与 rollback | 独立综合；模型自评不能授权晋级 |
| [Recuris 论文](https://arxiv.org/abs/2608.24876) · [代码](https://github.com/Gen-Verse/Recuris) · [审计 commit](https://github.com/Gen-Verse/Recuris/tree/a0479b27a2d08b7fbf2607acf1841a06b121ee91) | **新近审查的趋同参考：** 状态驱动 `M=(E,W,ρ,C)`、逐步结构证据与配对 held-out 准入，推动了宿主权威的探索/确认冻结及 typed primary/ablation/robustness 证据组合 | 当前未导入 Recuris 代码或 benchmark，也不声称已实现其组件级修补或 activation fingerprint。已有记忆/进化能力早于该项目，不能倒写成 Recuris 启发 |

Recuris 与 XScientist 在不同层面使用“结构”。Recuris 用结构化 step tuple 定位执行
故障并演化长程运行中的 agent memory；XScientist 的结构化轨迹则跨 checkpoint 与分支
版本化假设、决策、模型/工具 attempt、证据、负结果、审查和 gate，使科研 diff、merge、
revert、blame 与 audit 成为可能。两者可以互补：Recuris 提升长程执行可靠性，但不能
替代新颖性审查、强基线、消融、统计稳健性、可复现性、独立评审或
claim-evidence closure。完整内容见[研究谱系](RESEARCH_LINEAGE.md)、
[第三方声明](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md)和机器可读的
[上游 provenance](https://github.com/smileformylove/XScientist/blob/main/provenance/upstream_sources.json)。

## 小入口，透明分层

```mermaid
flowchart TB
  U["explore · record · start · status"] --> O["自主科研循环"]
  O --> E["隔离实验与模型来源"]
  O --> R["有类型的科研 Git 历史"]
  E --> D["证据 DAG 与 ARA 产物"]
  R --> D
  D --> A["审计 · 历史 · 复现"]
```

日常入口只保留 `explore`、`record`、`start` 和 `status`。环境修复放在 `doctor`，
后台运行放在 `runs`，审查与恢复放在 `audit` / `history`，完整科研协议放在
`research`。文档开头的路径表就是新用户需要的全部决策树。

公开编排层位于 `xscientist/`，实验工作流位于 `ai_scientist/`，版本化协议位于
`ai_scientist/protocol/`。更多细节见[架构文档](ARCHITECTURE.md)。

<a id="安装方式"></a>

## 安装方式

| 渠道 | 命令 |
| --- | --- |
| PyPI 正式版 0.1.7 | `python -m pip install "xscientist==0.1.7"` |
| 开发版 `main` | `python -m pip install "xscientist @ git+https://github.com/smileformylove/XScientist.git@main"` |
| 贡献者 | `python -m pip install -e ".[research,openai,dev]" -c requirements/constraints-ci.txt` |

需要实验严格复现时，请固定 commit，不要跟随变化中的 `main`。

运行 `xscientist completion zsh` 可输出 Zsh 补全脚本。Bash 和 Fish 用户可将 `zsh`
替换为 `bash` 或 `fish`。升级后请重新生成已保存的脚本，以便补全 `research methods`、
`research skill` 和 `research video` 的新增命令。

| Extra | 用途 |
| --- | --- |
| `research` | 端到端自主科研运行时 |
| Provider extra | 一个模型客户端或兼容路由 |
| `plot`、`pdf`、`pdf-layout`、`ml` | 按需安装的专业实验能力 |
| `video-tracking` | 目标跟踪与时序核查，使用 OpenCV |
| `video-deep` | 深度视觉和视频编码，需另备[本地模型文件](VIDEO_NATIVE.md) |
| `service` | FastAPI/Uvicorn 服务 |
| `trust` | 可选签名能力 |
| `full` | 向后兼容的全量环境 |

安装要求为 Python 3.10+；当前 CI 覆盖 Python 3.10–3.13。自主实验还取决于具体
Provider、Docker 和研究所需的实验栈。

## 产物与边界

自主项目会分别保存配置、想法、实验、论文、运行日志与 ARA 移交产物。完整布局见
[输出目录](guides/OUTPUT_DIRECTORIES.md)。

| 边界 | 默认行为 |
| --- | --- |
| 生成代码 | 隔离执行；严格模式不满足条件即停止 |
| 实验网络 | 严格隔离时关闭 |
| 密钥 | 私有环境文件、Git 忽略、诊断脱敏 |
| 远端发布 | 从不自动进行 |
| 结论 | 补齐证据和独立门禁前保持草稿 |
| 负结果 | 作为一等科研历史保留 |
| 自我演化 | 影子候选 → 密封评估 → Canary → 签名晋级 |

敏感领域应把 XScientist 视为科研基础设施，而不是领域专家、伦理审查或合规验证的
替代品。

## SDK 与文档

```python
from xscientist import ProjectRequest, XScientist

client = XScientist(output_root="./research-output")
result = client.run_project(
    ProjectRequest(
        project="retrieval-study",
        question="检索增强反思会在什么条件下失效？",
        autopilot="discovery",
        allow_synthetic_data=True,
        max_cost_usd=10,
    )
)
print(result.returncode)
```

| 需求 | 文档 |
| --- | --- |
| 第一个项目与恢复 | [中文入门](GETTING_STARTED.zh.md) · [长任务指南](LONG_RUNNING_GUIDE.md) |
| 科研历史与协议 | [本地科研 Git](LOCAL_RESEARCH_GIT.md) · [协议 v2](RESEARCH_PROTOCOL_V2.md) |
| 视频资产与时序证据 | [资产登记、证据引用、VLM 接入与优化路线](VIDEO_EVIDENCE.md) |
| 文献机会与分配 | [研究机会漏斗](OPPORTUNITY_FUNNEL.zh.md) · [FAR 论文](https://arxiv.org/abs/2608.16977) |
| 研究策略 Rollout | [Rollout 契约](RESEARCH_ROLLOUTS.zh.md) · [Faraday 论文](https://arxiv.org/abs/2608.13331) |
| 信念感知决策上下文 | [信念上下文投影](BELIEF_CONTEXT.zh.md) · [BCG 项目](https://github.com/bigai-nlco/belief-context-graph) |
| 研究/代码谱系与许可 | [研究谱系](RESEARCH_LINEAGE.md) · [第三方声明](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md) |
| 科研诚信与策略 | [科研诚信](RESEARCH_INTEGRITY.md) · [科学宪法](SCIENCE_CONSTITUTION.md) |
| 当前劣势与审计 | [2026 项目审计](PROJECT_AUDIT_2026-08.md) · [入门审计](ONBOARDING_AUDIT.md) |
| SDK、HTTP API 与适配器 | [SDK/API](guides/SDK_AND_API.md) · [DAG/适配器](RESEARCH_DAG_AND_ADAPTERS.md) |
| 配置与运维 | [配置](CONFIG_REFERENCE.md) · [运维清单](OPERATIONS_CHECKLIST.md) |

日常命令看 `xscientist --help`；完整科研协议命令看
`xscientist research --help`。

## 项目状态

项目处于积极开发的 Alpha 阶段。贡献需包含测试，保持协议和 schema 兼容，并且
不能削弱来源追踪、隔离、成本或科学门禁。参见
[CONTRIBUTING.md](https://github.com/smileformylove/XScientist/blob/main/.github/CONTRIBUTING.md)
和[CHANGELOG.md](https://github.com/smileformylove/XScientist/blob/main/CHANGELOG.md)。

论文：[XScientist: Towards an AI-Driven Scientific Research Ecosystem](https://arxiv.org/abs/2607.12301)。

XScientist 自有贡献以 Apache-2.0 发布；发行元数据使用
`Apache-2.0 AND MIT`，因为发行包同时包含
[THIRD_PARTY_NOTICES.md](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md) 所列的修改后第三方组件，
其原始归属声明和许可证继续适用。主许可证见
[LICENSE](https://github.com/smileformylove/XScientist/blob/main/LICENSE)。
