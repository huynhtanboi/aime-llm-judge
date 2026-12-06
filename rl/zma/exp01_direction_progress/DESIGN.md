# Experiment 01：方向判断与有效进展奖励

设计记录日期：2026-12-06（America/Los_Angeles）
实现位置：`rl/zma/exp01_direction_progress/`
当前默认：`outcome_progress`；prompt version：`direction-progress-v2`。

## 研究问题与假设

普通 outcome reward 把所有错误答案都记为 0，无法在“方向可行且接近完成”和“没有有效进展”的回答间提供偏好。本实验检验：在保持答案正确奖励为 1 的前提下，给错误回答少量、基于实际有效进展的部分分数，能否改善最终答题表现。

这里不预先规定标准解法，也不要求每题都有固定四个步骤。judge 评估候选回答自己的求解路线。0–4 是五档序数等级，除以 4 只是数值映射，不是实际推导完成百分比。

## Judge 到底判断什么

先判断方向，再判断候选回答已经建立了多少有效数学内容。

| 字段 | 判定标准 |
|---|---|
| viable | 路线符合题目条件，有说明如何通向目标；只说一个方法名不够 |
| invalid | 路线存在致命缺陷；单纯局部算错但方法仍可用，不必判方向错误 |
| unclear | 无法可靠判断方向；不强行猜测 |

| progress_level | 实际已经完成的工作 |
|---|---|
| 0 | 只有复述、重复、方法名称，没有实质且有依据的进展 |
| 1 | 有有效中间结果，但关键障碍未解决 |
| 2 | 核心关系或主要障碍已解决，但仍有实质推理或必要验证 |
| 3 | 论证与必要条件已建立，只剩明确的局部计算或最终抄写，或该处出错 |
| 4 | 推导、必要验证与最终结果全部正确 |
| null | 无法可靠评估进展 |

judge 返回 `direction`、`direction_reason`、`progress_level`、`valid_achievements`、`remaining_work` 和 `errors`。有效成果和错误须引用候选回答中的原文；judge 不直接输出 reward。

只奖励回答真正论证出来的内容，不替模型补完省略的证明。方向错误时仍可记录局部有效成果用于分析，但默认 reward 为 0。明确撤回错误并提供有效替代推导可以视为修复；只改变最终答案不算修复。实现校验字段、等级和原文引用等结构要求，不能自动验证 judge 的数学理由或修复判断。

## 默认 reward 的精确定义

设 C 为规则检查的最终答案正确，F 为正常结束且能提取严格格式最终答案，D 为方向，L 为等级。

```text
if not F:                          reward = 0
elif C:                            reward = 1    # 不调用过程 judge
elif judgment failed or D unclear: reward = unknown
elif D invalid:                    reward = 0
elif L is null or L == 4:          reward = unknown
else:                              reward = beta * L / 4
```

默认 beta=0.5，因此 viable 的错误回答可获得 0、0.125、0.25、0.375。错误答案同时得到 level 4 是冲突，不能给满部分分，按未知处理。beta 是实验超参数，不是 judge 置信度；代码允许 `0 <= beta < 1`。

**正确答案默认直接给 1，即使过程可能有问题。** 当前实验主要研究错误回答之间的细分信号，没有声称保证过程正确。失败、格式异常或必要 judgment 不可用会导致未知；全组 masking 见训练协议。

例：回答正确建立关键方程并验证条件，最后把 `12 * 12` 算错，judge 可判 viable、level 3，reward=0.375；若仅建立有效辅助关系但核心问题未解，可判 level 1，reward=0.125。这些是标准示意，具体等级要依据真实全文。

## 已支持的对照变体

- **Outcome baseline**：使用 launcher 的 `--baseline`，正确 1，错误 0，无训练 judge。
- **direction_gate**：配置 `mode=direction_gate`，对所有正常完成且有最终答案的回答判断方向。invalid 给 0，即使最终答案碰巧正确；viable 且答案正确给 1；viable 且答案错误按等级给部分分；unclear 给未知。这个 gate 判断方向，不是完整的过程正确性 gate。
- **beta=0.2**：检验部分奖励强度；与默认分开运行，不能混为同一结果。
- **shuffle=true**：仅在同题内打乱已知、正常完成的错误回答 reward，保持其分数多重集合，正确答案 reward 不变。报告实际有不同分数可打乱的组数。

先完成默认主比较，再根据结果选择变体；这些变体不是全部自动运行。

## 特有风险与诊断

| 风险 | 如何检查与解释 |
|---|---|
| 不同解法的等级不一致 | 比较不同路线样本，要求记录有效成果及未完成障碍；不能用参考解法的步骤数评估 |
| level 1/2/3 主观边界 | 对固定样本重复 judge，并保留待人工校准样本；不要把等级解释成精确百分比 |
| 正确答案但错误推理被强化 | 单独评估 answer-correct 回答的过程质量；需要时运行 direction_gate，但不能称其为完整过程筛选 |
| 冗长输出更容易显得有进展 | 分析 reward 与长度、重复内容的关系，检查高分错误样本 |
| Judge 过于宽松或替模型补证明 | 核对 evidence 与 remaining_work；挑选遗漏论证和错误中间数案例 |
| 组 masking 稀释训练 | 报告 viable/invalid/unclear 分布、等级分布、冲突率、unknown 与有效更新数量 |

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
2. 检查真实 rollout → S3 task → Kimi verdict → reward → advantage → checkpoint 的完整链路。手动重算至少 20 个已评审样本的 reward，覆盖未知、高分错误回答和修复案例。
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
