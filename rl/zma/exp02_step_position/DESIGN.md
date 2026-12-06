# Experiment 02：基于错误步骤位置的部分奖励

设计记录与修订日期：2026-12-06（America/Los_Angeles）
实现位置：`rl/zma/exp02_step_position/`
当前默认：`boundary=unrepaired`；prompt version：`step-position-v2-semantic`。

## 当前实现与待办

| 项目 | 状态 |
|---|---|
| Kimi 在一次调用中按语义划分并评审完整回答 | 已实现 |
| Python 校验步骤结构、原文覆盖、错误引用及修复位置 | 已实现 |
| 根据最早未修复错误计算轨迹 reward；未知时整组 masking | 已实现 |
| 校验失败后，携带具体错误让 Kimi 修复重试一次 | **待实现** |
| 完整的失败分类、修复重试指标与审计记录 | **待补充** |
| 云端训练效果、语义划分稳定性及人工校准 | 尚未验证 |

本次修订明确设计和实现边界，不改变训练代码。修复重试启用前后属于不同的运行条件，必须在配置记录和报告中区分。

## 端到端流程与职责

```text
Solver 对每道题生成 16 个回答
  → Python 检查正常结束及严格格式的最终答案
      → 未正常完成或无最终答案：reward = 0
      → 答案正确：reward = 1，不调用过程 judge
      → 答案错误：将题目与完整回答发送给 Kimi
          → Kimi 划分语义步骤，并输出逐步评审 JSON
          → Python 校验结构及原文覆盖
              → 通过：按错误边界计算 reward，或返回数学上的未知
              → 失败：当前直接返回未知
                        计划增加一次修复重试，再使用相同校验
  → 组内存在未知 reward：整组 masking
  → 否则计算组内 advantage，并更新整条轨迹
```

这里有两种不同的“修复”：`repaired_at` 指 solver 在回答中修正数学错误；“修复重试”指 Kimi 重新输出满足格式与覆盖约束的评审结果。二者不能混用。

## 研究问题与假设

普通 outcome reward 不区分“刚开始就出错”和“较晚才出错”。本实验检验：对错误答案使用最早未修复错误的位置代理，能否在全错或混合组中产生有用的训练偏好，从而提高最终表现。

本方法不估计完成一道题总共需要多少数学工作，也不依赖某种标准解法。分母来自 Kimi 对该回答划分的语义步骤数，因此适配不同路线的同时，也存在长度与步骤切分偏差。它是位置代理，不是有效完成度的直接测量。

## 步骤如何定义：由 Kimi 进行语义划分

Python 将完整原始回答交给 Kimi。Kimi 在同一次调用中先按语义划分步骤，再逐步评审；不需要 solver 使用 `Step 1:` 编号。已有编号只是原文的一部分，不强制成为语义边界。

一个步骤对应一个实质推断、计算或验证。同一推断的细碎片段应合并，不同推断即使位于同一个原编号下也可以拆开。标题、复述、方法名称和重复内容应附到相邻推理步骤，不单独增加步骤数；最终 ANSWER 行附到最后一步。只有答案而无推理的回答可作为一个步骤。

Kimi 为每步返回 `text`，必须是原文的连续摘录。Python 只验证：

- Kimi 返回的编号从 1 连续递增；步骤列表不能为空。
- 每步 text 非空，按顺序覆盖整个回答；只允许摘录之间存在空白差异。
- 不得跳过、改写、重复或调换原文；错误 evidence 必须来自对应步骤。
- repaired_at 必须指向更晚且判定为 correct 的语义步骤。

Python 不决定语义边界，也不能证明 Kimi 的划分粒度或数学判断合理。返回结构或覆盖验证失败时，reward 为未知，整组 masking。默认正确回答仍直接给 1，不调用 judge，所以其划分和过程没有经过验证。

版本从 `step-position-v1` 升级到 `step-position-v2-semantic`。旧编号步骤的结果不能直接复用；新任务需部署相同版本的 worker，并使用新的 run name。

## Judge 到底判断什么

对每个步骤返回一条记录：`step`、`text`、`status`、`evidence`、`reason`、`repaired_at`。

- `correct`：结合题目和前面有效推理，该步骤可验证。
- `error`：推理有误，或缺少必要的关键论证；引用错误或缺口周边原文。
- `unclear`：无法可靠核验。
- `repaired_at`：后面哪一步明确用有效推导替代了该错误；否则 null。

已修复步骤仍保持 `status=error`，通过 `repaired_at` 区分。仅改答案不算修复。引用必须来自相应步骤；修复位置必须更晚、在范围内，并指向标记为 correct 的步骤。依赖未解决错误的后续推导不能仅因局部算术正确就判 correct。

这些结构约束不能证明修复确实成立，也不能保证 judge 找到真实首错。遗漏步骤无法引用不存在的文字，要用缺口周围的原文定位；无法确定时保留未知。

## 默认 reward 的精确定义

记 T 为 Kimi 划分的语义步骤总数，k 为最早一个 `status=error` 且 `repaired_at=null` 的步骤编号。

```text
if truncated or no strict final answer: reward = 0
elif final answer is correct:          reward = 1   # 不调用步骤 judge
elif parsing/judgment failed:          reward = unknown
elif k does not exist:                 reward = unknown
elif any unclear step at or before k:  reward = unknown
else:                                  reward = beta * (k - 1) / T
```

默认 beta=0.5。k=1 时 reward=0；错误越晚，在 T 相同的情况下 reward 越大；错误答案分数严格小于 beta。答案错误但 judge 找不到未修复错误（包括所有错误都被标为修复）是冲突，不应给完整前缀分数。k 后面的 unclear 不改变已确定的首错边界，但该轨迹并不因此获得整体正确认证。

**unrepaired 模式中的 `(k-1)` 并不代表此前每一步原本都正确。** 它可能包含曾经错误、后来被标为修复的步骤；这是“最早未解决错误的位置”代理，而非严格无错误前缀长度。

## 失败处理与一次修复重试的设计

### 当前行为

| 情况 | 当前处理 | 是否属于计划中的修复重试 |
|---|---|---|
| JSON 无法解析，字段缺失或类型不符合约束 | judgment 失败 → reward=None → 整组 masking | 是 |
| 原文摘录有遗漏、改写、重复、调序，或步骤编号/修复引用无效 | 校验失败 → reward=None → 整组 masking | 是 |
| k 之前存在 unclear，或错误答案找不到有效错误边界 | 数学判断未知/冲突 → reward=None → 整组 masking | 否 |
| Judge 输出被截断 | 走已有截断重试；最终仍不可用则未知 | 属于独立的现有机制 |
| 请求失败或服务不可用 | 走现有请求重试；最终失败则未知 | 不是结构修复 |
| Python 进程崩溃、GPU/队列或训练程序异常 | 诊断并恢复任务；不能保证继续其他题 | 否 |

单条 verdict 的校验失败被捕获后，其他组仍可处理；这不意味着任意 Python 异常都能安全忽略。不得将运行环境或程序错误伪装成数学判断。

### 计划流程（待实现）

1. **触发范围**：仅可修复的解析/结构/原文覆盖错误。不要因 unclear、低 reward 或答案冲突反复询问，直到得到满意分数。
2. **重试输入**：原题、原始完整回答、首次原始 judge 输出、准确的校验错误，以及相同评审规则。请求重新返回完整 JSON，不返回补丁；即使原 JSON 无法解析，也保留原始文本。
3. **调用预算**：每个样本最多增加一次逻辑上的修复调用，不进行递归修复。底层请求和截断重试需有独立上限，并记录实际请求数；不能把一次逻辑调用误报成一次 HTTP 请求。
4. **验收**：通过同一套 Python 校验后再计算 reward；如果结果是数学上的 unknown，仍按 unknown 处理。修复可能改变步骤边界与评审标签，应保存前后结果以供审计。
5. **最终失败**：若修复仍不合法或不可用，reward=None，同题 16 个回答整组 masking。不能给 0，也不能从失败结果中挑一个更有利的分数。

Python 不自动补写、改写原文，也不猜测步骤边界。它只允许现有的边界空白处理。涉及原文真实性的检查不能为了提高通过率而放宽。

### 待办与验收指标

- [ ] 实现有限的一次修复调用与错误分类，保留首次及重试原始输出、错误消息和 task 标识。
- [ ] 添加测试：首次失败后成功、两次均失败、unclear 不触发重试、非法修复引用、原文缺失/改写，以及调用次数上限。
- [ ] 记录首次校验失败率、修复成功率（成功数 / 进入修复的样本数）、最终未知率、masked-group 比例、额外 token 用量和延迟。
- [ ] 启用前在固定 rollout buffer 上比较“直接 masking”和“一次修复”的覆盖率与 reward 分布，检查新纳入训练的样本是否存在选择偏差。
- [ ] 在 manifest 中记录是否启用、修复 prompt/version 与预算；使用新的 run name，不静默修改正在运行的实验。

当前日志和 worker 的通用错误信息不等于上述完整审计机制；详细失败原因保留与修复指标也是待实现内容。

## 数值示例与修复语义

假设回答有 5 步：

| 步骤 | Judge 结果 | 修复位置 |
|---|---|---|
| 1 | correct | — |
| 2 | error | 3 |
| 3 | correct，明确替换第 2 步错误 | — |
| 4 | error | null |
| 5 | error，依赖第 4 步 | null |

默认 unrepaired 的 k=4，reward=`0.5 * 3/5 = 0.30`。若改成 first，k=2，reward=`0.5 * 1/5 = 0.10`。步骤 2 是否真的被步骤 3 修复，需要数学判断；结构校验只检查引用位置与状态。

若第 1 步为 unclear，则无法可靠定位真实首错，reward 为未知。若最后追加更多步骤但保持 k=4，分母增加导致 reward 下降，说明该数值受错误后的文本组织影响。

## 已支持的对照变体

- **Outcome baseline**：用 exp01 或本 launcher 的 `--baseline`，没有训练 judge。
- **boundary=first**：使用首次曾出现的错误，包括后来已修复的错误；更接近严格首错，但会惩罚显式自我修正。
- **beta=0.2**：检验部分奖励强度，保持其他条件一致。
- **shuffle=true**：同题内打乱已知、正常完成错误回答的 reward，保持分布；用于区分分数与回答的对应关系是否重要。

当前没有 direction gate；`mode` 必须为 `outcome_progress`。正确前缀 token 更新、按标准解法里程碑计分均未实现，不能作为现有方法描述。

## 特有风险与诊断

同一次调用完成划分和评审，可能出现为错误位置选择有利边界的耦合偏差。对固定回答重复评审，比较 T、k 和 reward 的稳定性；后续可将“先划分并冻结，再评审”作为独立对照。当前没有实现两阶段调用。

| 风险 | 如何检查与解释 |
|---|---|
| 冗长但正确的前言推迟 k | 检查高 reward 回答是否由复述、无关事实或细碎算术堆积；语义划分旨在减少此问题，但不能保证消除 |
| 同一推导拆成不同数量步骤 | 记录 T、k、reward 与输出长度的关系；在固定样本上做拆分/合并敏感性诊断，单独报告，不暗改训练分数 |
| 错误后多写内容增大 T | 展示相同前缀、不同后缀的 reward 变化，确认分母偏差 |
| 错误修复被误判 | 对 first 与 unrepaired 的差异样本核对原始文本及依赖关系 |
| Judge 漏掉早期错误 | 核对高分错误轨迹；agent 审查与真正人工校准分开标记 |
| 未知/划分失败导致整组丢弃 | 单列 segmentation/coverage failure、unclear、错误答案无错误边界冲突、mask rate |
| 整条错误轨迹被正向更新 | 查看全错组中获正 advantage 的轨迹是否保留错误后缀；前缀 token 更新仅作为后续实验 |

## 训练协议与 reward 如何参与更新

每道题从当前策略采样 16 个回答，逐个计算 reward。对没有未知 reward 的组：

```text
mean_reward = sum(rewards) / 16
advantage_i = reward_i - mean_reward
```

当前设置不再除以组内标准差。advantage 进入现有 GRPO/PPO 风格的裁剪策略目标，配合 KL 项进行更新；它不是直接作为监督学习标签。整条回答的有效生成 token 共享轨迹 advantage，具体更新还受概率比、裁剪和 KL 影响。当前每 chunk 只更新一次，旧策略与采样策略一致，概率比为 1，PPO 裁剪不发挥作用；多次复用 chunk 时才需要该裁剪。

- 正 advantage 倾向于提高该回答的生成概率；负 advantage 倾向于降低它。
- 正 reward 不保证正 advantage。例如四个回答的 reward 为 `[1, .375, .125, 0]`，均值为 `.375`，advantage 为 `[.625, 0, -.250, -.375]`。部分得分的错误回答仍可能获得零或负 advantage。
- 全部答错也可以出现不同 reward，从而产生学习信号；全组 reward 相同则该组没有策略优势信号，但未被 mask 的组仍可能参与 KL-only 更新。
- 任一必要 judgment 未知导致 reward 为 `None`，整组按 `mask-group` 排除策略更新。不要把未知偷偷改为 0。
- 本实验不实现“只更新正确前缀 token”。较好的错误轨迹若获得正 advantage，其错误后缀也可能一起被强化，这是轨迹奖励的局限。

固定配置：Qwen3.5-9B solver；Kimi-K2.6 thinking judge；beta=0.5；seed=0/1/2；144 次更新；每 chunk 8 道题、每 chunk 更新一次；每题 16 个训练回答；最大输出 16384 tokens；学习率 1e-6；KL=0.01；固定 loss denominator / minibatch；weight decay=0。每 24 步保存和评估；dev 每题 8 个回答。judge 默认 temperature=1、top_p=1、max_tokens=32768。

训练与评估使用冻结的 `train_v1` / `dev_v1`。所有对照保持 solver、题目、prompt、采样参数、训练预算和评估条件一致。不要通过改变输出格式指令给某个实验额外优势。

## 对照、运行顺序和验收

1. 先运行 CPU fixture tests，再跑 4-update smoke；smoke 只评估 4 道 dev 题，不用于判断提升。
2. 检查真实 rollout → S3 task → Kimi verdict → reward → advantage → checkpoint 的完整链路。手动重算至少 20 个已评审样本的 reward，覆盖未知、高分错误回答和数学修复案例；用固定回答重复评审，检查步骤数 T、边界 k 与 reward 的稳定性。结构修复重试若尚未实现，就按当前直接 masking 条件运行并明确记录，不得宣称已启用。
3. 正式跑同 seed 的 outcome-only baseline 与本实验，先完成 seed 0，再跑 seed 1、2。两个实验共享匹配的 baseline；合计 9 个正式训练 run。
4. 主要终点固定为 step 144 的 dev answer accuracy；中间曲线用于观察，不为每个实验挑不同最优 checkpoint。
5. 冻结每次运行的 config、prompt/version、代码版本及未提交差异、数据 hash、模型标识和任务名。不同配置使用不同 run name。

主要分析：逐 seed accuracy、相对同 seed baseline 的百分点差异、三 seed 均值和样本标准差。按 problem 做 paired bootstrap，保留每题所有回答，不能把 8 个回答当作 8 道独立题。报告 95% CI；跨 seed 聚合方法与区间局限见云端执行指南。

同时报告独立评审流程下的 joint correctness（最终答案与过程均正确 / 全部回答），以及评审覆盖率。正确答案中的过程正确率是另一个分母，不能混用。训练 reward 不能作为评估正确性的证据；同一 Kimi 模型换 prompt 也不能消除共享模型偏差。现有 `judge_eval.py` 的旧题目加载逻辑需先适配 dev split。人工校准未完成时明确标为未完成，agent 自查不等于人工标注。

共同诊断：输出长度、截断、缺失 ANSWER、judge 失败/未知、masked groups、有效训练组数、全错组中的非零 advantage、wrong-answer reward 分布、judge token 用量和运行成本。mask rate 不同意味着有效训练暴露不同，必须报告这一混杂因素。

## 文件与结果归档

- `config.json`：当前默认条件；变体使用副本。
- `judge.py`：评审 prompt 与结构校验；结构校验不能证明数学判断正确。
- `submit.py`：默认预览；加 `--submit` 才提交。
- `../runtime.py`：答案检查、unknown 处理、reward 调用与日志。
- `../cloud_tasks.py`：任务编码、prompt/version/hash 验证。
- `../README.md`：共享运行说明。
- [2026-12-06 云端执行与分析指南](../2026-12-06_cloud_agent_guide.md)：具体运行矩阵、恢复、统计方法和报告模板。

结果写入 `rl/zma/reports/2026-12-06/results.md`，并更新本文件夹 README 的 run log。报告实际执行日期、成功与失败的全部运行、原始 artifact 路径、分析命令、例子和限制。当前文档描述实验设计，不代表已完成云端训练或已观察到提升。
