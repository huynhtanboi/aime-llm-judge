# N00 审计报告（PLAN_N §5）

状态：**进行中**，2026-12-02 起。对照文件：`rl/PLAN_N.md`（v1.0，逐字冻结）。本文只记录从代码、数据和运行日志里查到的事实，以及新协议相对旧实现改了什么。每条带"待办"的都是还没做完的。

## 1. 审计的对象

| 对象 | 位置 | 说明 |
|---|---|---|
| 第 6 节逐步训练代码 | `rl/train_grpo.py` | 离线 rollout → 判 → 训练的旧流程 |
| 第 7–8 节在线训练代码 | `rl/train_onpolicy.py`（提交 `0a25453` 之前的版本） | 分批调度、clean/flawed/clean_pen/partial |
| 第 7–8 节运行参数 | `rl/kraken/judged_tick.sh` 的 `COMMON`、各 run 的 `TRAIN_INFO.json` | `--chunk-problems 96 --steps-per-chunk 12 --group-size 16 --steps 144 --eval-every 48`，lr 2e-6 |
| 第 7–8 节逐步日志 | S3 `aime/train/<job>/metrics.jsonl` | 每步 usable_groups、clip_frac、kl_old、sec_* |
| 判官 prompt | `judge.py` 的 `JUDGE_SYSTEM_PROMPT` | sha256 前 16 位 `649878b3796d89d4`，16,692 字符 |
| 评测判定抽样 | `rl/make_judge_tasks.py eval` | 第 6–9 节的过程质量用哪 8 份 |
| 联合正确率估计 | `rl/clean_accuracy.py` | 第 7–9 节"真对率"的算法 |
| 数据 | `rl/data/train_pool.jsonl`（812）、`data/problems/aime_{2018_2020,2024_2026}.jsonl`（180） | |

## 2. 查清的历史问题（PLAN_N §5.1）

### 2.1 第 7 节"每批 96 题、更新 12 次"到底是什么

代码（旧 `train_onpolicy.py` 第 620–630 行）：每批 96 题 × 16 份先全部生成，判完后把**有可用信号的组**（第 7 节只判"答案有对有错"的组，所以可用组 = 混合组）随机打乱成一个序列，然后做 12 步，每步取序列里接下来的 8 个组，**取到末尾就从头循环**（`order[(j*8+i) % len(order)]`）。旧 logprob 在每批开头算一次，12 步都用它做 PPO 比值和 0.2 截断。

实测（S3 日志）：

| run | 每批可用组 | 12 步 × 8 组 = 96 个槽位 | 平均每条轨迹被训练的次数 |
|---|---|---|---|
| j-cpen-s1c（第 7 节，只判混合组） | 47–51，均值 49 | 96 | **≈ 2.0** |
| j-answer-s1c（第 7 节） | 34–54，均值 46.5 | 96 | **≈ 2.1** |
| d-cpen-s0（第 8 节，`--judge-all`） | 81–89 | 96 | ≈ 1.1 |

结论：第 7 节既不是"12 个不重叠 minibatch"，也不是"每批复用 12 次"，而是**每条轨迹平均训练约 2 次、behavior policy 滞后最多 11 步**。clip_frac 约 1.4%，kl_old（相对批开头策略，每 token）0.002–0.008。第 8 节接近 1.1 次。PLAN_N §10.1 的 Block 定义（12 个不重叠 8 题 minibatch、每条用 1 次）在旧代码里没有实现过；新代码加了 `--minibatch fixed` 实现它（见 §4）。如果要复现旧行为，用 `--minibatch cycle`（默认）并只判混合组，即 PLAN_N 说的 `Legacy-reuse`。

### 2.2 "只奖 GC"是删除还是置零

`rewards_for`：`clean` 规则把 SC 的 reward 设为 `None`，`advantages` 在算组均值时**跳过 None**，训练时也跳过。所以是**删除**：SC 既不进 loss，也不进组内均值。`flawed` 对 GC 同样是删除。`clean_pen` 是置零（SC 的 reward 0，参与均值）。单元测试 `test_deletion_changes_eligible_set_zeroing_keeps_it` 固定了这两种语义。

固定数据阶段（第 6 节）各条件的负样本数和组大小：待办，需要翻 `train_grpo.py` 的样本筛选和当时的 rollout 文件。

### 2.3 loss 分母

旧代码每步：`scale = world / total_tokens`，`total_tokens` 是这一步所有被训练轨迹的回答 token 总数（跨 8 卡）。FSDP 对梯度做跨卡平均，乘 `world` 抵消，所以旧 loss = **这一步实际训练 token 的平均 token loss**，即 PLAN_N 说的 actual-token normalization，不是 Dr. GRPO 的固定常数。第 6 节 `train_grpo.py` 同样（第 382 行）。第 8 节 `--adv-norm none` 只去掉了 advantage 的除标准差，分母没变。

### 2.4 哪些轨迹进了评审

- 第 7 节：只有"答案有对有错"的组里**答对的**轨迹送判；全对组不判（组内没有信号）、全错组不判。
- 第 8 节（`--judge-all`）：所有组的答对轨迹，partial 规则还加上有最终答案的答错轨迹。
- 评测（6–9 节的过程质量、真对率）：每题取 `sample_idx` 最小的前 8 份答对的（`make_judge_tasks.py eval --per-problem 8`）。`sample_idx` 是 vLLM 的第 n 个采样编号，和内容无关，所以这实际上是随机样本，但没有显式随机种子。新代码加了 `--select random --seed`（PLAN_N §2.4）。
- 真对率（联合正确率 J）的算法：`clean_accuracy.py` 对每题算 `c(q)/n × v(q)/m(q)` 再对题平均，和 PLAN_N §2.4 的公式一致。差别：一题的判定全部失败时旧脚本退回全局干净比例，PLAN_N 要求报上下界——分析脚本待改。

### 2.5 其他固定下来的实现事实

| 项目 | 第 7–8 节实际值 | 来源 |
|---|---|---|
| 优化器 | AdamW，lr 2e-6，β (0.9, 0.999)，ε 1e-8，**weight decay 0.01（torch 默认，代码没显式设）**；第 6 节显式 0.0 | `train_onpolicy.py` / `train_grpo.py` |
| 学习率调度 | 前 10 步线性 warmup，之后恒定 | `--warmup-steps 10` |
| 梯度裁剪 | 全局 L2 范数 1.0 | `--max-grad-norm 1.0` |
| PPO clip | 0.2（只在一批多步时起作用） | `--clip 0.2` |
| 精度 | fp32 主权重，bf16 前向/反向，fp32 梯度归约；梯度检查点 | `MixedPrecisionPolicy` |
| token mask | 每条轨迹单独前向（batch 1，无 padding）；只对回答 token 算 loss（`targets = ids[n_prompt:]`）；EOS 在内；截断的轨迹按生成到的 token 训练 | `Policy.forward` |
| 解码 | temperature 1.0，top_p 1.0，top_k 关，最长 16,384 token，上下文 17,920；非 thinking 模式 | `sample()`、`common.py` |
| 提示词 | `PROMPT_V1`：要求 "Step k: ..." 分步、整数答案、末行 "ANSWER: <整数>" | `common.py` |
| 答案核验 | 取末行 `ANSWER:` 后的整数；截断一律算错；只支持 0–999 整数 | `extract_answer_strict`、`answer_ok` |
| 零信号 | 组内 reward 无方差 → 整组不训练；一步没有任何可用组 → 不更新；连续 20 步没有 → 停止 | `advantages`、`--stop-after-idle` |
| 判官失败 | 该轨迹标 UNK，`clean_pen` 下作 None **从组里剔除**（不是当 SC）；判官 worker 对截断输出换种子重判最多 2 次 | `label_of`、`judge_vllm.py --trunc-retries 2` |
| 判官 taxonomy | prompt 里是新版 E1–E6（E5 = 必要论证缺失，E6 = 算术/符号执行错误） | `judge.py` |

### 2.6 PLAN_N §5.2 的数值检查

`rl/tests/test_protocol.py::test_plan_sanity_numbers`：reward [1,1,0.91,0.91,0,0] 均值 0.6367，SC 的中心化 advantage +0.2733；Hard 的 [1,1,0,0,0,0] 中 SC 为 −0.3333。通过。

## 3. 数据冻结（PLAN_N §3）

`rl/make_splits.py`，种子 20261202，产出 `rl/data/splits/`：

| 文件 | 题数 | sha256（前 16 位） |
|---|---|---|
| `train_v1.jsonl` | 716 | 见 `split_manifest_v1.json` |
| `dev_v1.jsonl` | 96（按年份分层抽样） | 同上 |
| `legacy_eval_v1.jsonl` | 180（2018–2020、2024–2026） | 同上 |

- 题目族：按 `年-场-号` 一题一族；对 992 题两两做归一化文本的 5-gram Jaccard，**没有 ≥ 0.6 的近重复对**；最接近的一对 0.36（2017-II-06 与 2025-II-02）是两道不同的题，只共享"Find the sum of all positive integers n such that"这类套话。没有题目族跨 train / dev / legacy_eval。
- 训练池里的 812 题覆盖 1983–2017 和 2021–2023 全部 AIME；留出的 180 题是 2018–2020、2024–2026。**所有 AIME 年份都已被用过**，confirm_test 必须来自非 AIME 来源（用户 12/2 同意）。候选：HMMT 2025 二月赛、AMC 12 2024–2025、OlympiadBench 的整数答案题；MATH-500 需先和训练池做文本去重（MATH 本身收录了 AIME 题）。待办。
- `train_pool_dropped.jsonl` 里 121 题：104 题因年份留出、16 题缺图、1 题非整数答案。缺图题没有人工判断"文本是否自足"，按 PLAN_N §3.3 应补做；对本轮实验它们不在任何池里，不影响结果。

## 4. 新协议相对旧实现的改动（config diff）

| 项目 | 第 7–8 节 | process_feedback_v1（`rl/kraken/submit_n.sh`） | 代码 |
|---|---|---|---|
| 每轮 | 96 题 × 16，判完后 12 步，每步 8 组，循环取 → 每条约训 2 次 | Fresh：8 题 × 16，判完后 1 步；Block：96 × 16，12 个不重叠的 8 题 minibatch，每条 1 次 | `--chunk-problems/--steps-per-chunk`、`--minibatch fixed` |
| 哪些组送判 | 只判混合组 | 所有组的答对轨迹（`--judge-all`，gate 规则强制） | |
| advantage | (r − 均值)/std | r − 均值 | `--adv-norm none` |
| loss 分母 | 这一步实际训练 token 数 | 常数 B·G·L_max = 8 × 16 × 16384 | `--loss-denom fixed` |
| reward | answer / clean / flawed / clean_pen / partial | O = answer；H = gate c=0；Hπ = gate c=0 + 组内置乱；c 扫描 = gate c | `--rule gate --sc-reward c --shuffle-gate` |
| 判官失败 | 该条剔除 | 整组 loss-mask，计入 exposure，记 `n_masked_groups` | `--unk-policy mask-group` |
| 零信号组 | 不训练 | 无 KL 时同旧；有 KL 时保留在 loss 的 KL 项里（advantage 0），日志 `pg_active`/`kl_active` | |
| KL | 无 | 可选 λ·k3(ref‖π)，参考模型 = 初始权重（冻结 bf16），分母与 PG 相同；pilot 定 λ ∈ {0, 0.01} | `--kl` |
| weight decay | 0.01（隐含） | 0（显式） | `--weight-decay 0` |
| lr / warmup / clip / 梯度裁剪 | 2e-6 / 10 步 / 0.2 / 1.0 | pilot 定 lr ∈ {1e-6, 2e-6}；其余相同 | |
| 训练题 / 评测 | 812 题；每 48 步 180 题 × 32 | train_v1 716 题；每 24 步 dev_v1 96 题 × 8；180 题 × 32 只在终点和 dev-best checkpoint 上离线跑 | `--problems`、`--eval-task dev=...:8` |
| checkpoint | 每 12 步 | 每 24 步 | `--ckpt-every 24` |
| 逐条记录 | 每 24 步存一次训练 rollout | 每轮都存：文本、token、answer_ok、判定（置乱前后）、reward、advantage、生成步、是否被 mask、置乱来源 | `--snapshot-every 1` |
| 评测判定抽样 | 前 8 份答对的 | 答对的里按种子均匀随机抽 8 份 | `make_judge_tasks.py eval --select random --seed` |
| 硬件 | 8 × H200/B200，vLLM 与 FSDP 并存 | 8 × A100 40 GB：FSDP 状态放 CPU，vLLM 训练时休眠 | `--cpu-offload --vllm-sleep` |

Hπ 的实现（`shuffle_gate`）：对一个组里**答对且有判定**的轨迹，用 `random.Random(f"{seed}:{round}:{题号}:shuffle")` 做均匀随机排列，把判定重新分给这些轨迹；答错的不动；每条记下真实判定 `process_ok_true` 和标签来自哪条 `label_src`。每轮日志记"可置乱组数"（答对子集 ≥ 2 条且 GC/SC 都有）和"实际改变标签的条数"。单测覆盖：IC 不变、多重集不变、不是强制翻转（两条正确轨迹时约一半种子不变）。

## 5. 单元测试

`~/latent-forecast/latentpredict/bin/python -m pytest -q rl/tests/`：19 项通过（12/2），其中 `test_protocol.py` 11 项对应 PLAN_N §5.2 的奖励映射、删除/置零、组内中心化、Shuffle、置乱随机性、loss 分母、首错/无答案。**未覆盖**：概率比（需要 GPU 上的模型，放到 pilot 的日志里查 `kl_old`、`clip_frac`）、token mask（同上）、首错切点（N07 范围）、数据边界（`make_splits.py` 自检断言）、解析与缓存（判官缓存键目前不含 prompt/taxonomy 版本——待办）。

## 5b. A100 移植（12/2，`a100-smoke1`–`smoke4`）

p4d 节点 = 8 × A100 40 GB。旧 trainer 按 H200 141 GB 设计（vLLM 权重 16.8 GiB + FSDP fp32 参数/梯度/Adam 18 GiB/卡 + 激活），放不进。改动与实测：

| 问题 | 处置 | 实测 |
|---|---|---|
| FSDP 状态 18 GiB/卡 | `--cpu-offload`：参数/梯度/Adam 放 CPU 内存（pinned），更新在 CPU 上做 | 训练时 GPU 峰值 15–17 GiB（都是激活） |
| vLLM 权重 + KV 与训练激活不能并存 | `--vllm-sleep`：采样后 sleep level 2（释放权重+KV），下一轮 sync 时唤醒并重载 | sleep 释放 29.3 GiB；唤醒+重载 26 s；重载 16.68 GiB = 全量 |
| NCCL 通信器默认通道数下占 ~8 GiB/卡 | pod 里 `NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=2M` | 0.4 GiB |
| `fully_shard` 过后缓存分配器留着 8 GiB | 建完 FSDP 后 `empty_cache()` | 38.7 GiB 空闲再启 vLLM |
| vLLM 预算 | `--gpu-mem 0.85 --max-num-seqs 64` | KV 12.1 GiB = 33.6 万 token，最长长度下并发 18.8；采样时仍有 5 GiB 余量 |

smoke4（answer 规则、8 题 × 16、2 轮）各段用时：vLLM 启动 185 s；一轮生成 128 份（16k 上限）189–239 s；一步训练 58 s（第一步 239 s 含初始化）；sync 26 s；4 题 × 8 的评测 65–160 s；checkpoint 正常，权重相对基座确有变化（bf16 存盘，变化量 ~1e-6，与 lr 2e-7/4e-7 两步一致）。**A100 上 O 规则一轮约 5 分钟，144 轮约 12 小时**；H 另加判官等待。

## 5c. pilot（PLAN_N §10.4）中期结果，12/2 15:30 PST

8 条 48 轮的短 run（种子 0，Fresh，8 题 × 16）。Outcome-only 4 条已跑完（每条约 5–6 小时）；Hard gate 4 条 14 小时只到第 7–8 轮，被判官拖住（见 §5d）。

Outcome-only，dev（96 题 × 8）：

| lr | KL | dev 准确率 24 轮 → 48 轮 | 截断率 48 轮 | 平均长度 24 → 48 轮 | 熵 前 12 轮 → 后 12 轮 | KL(对初始) 后 12 轮 | 梯度范数最大 |
|---|---|---|---|---|---|---|---|
| 1e-6 | 0 | 0.852 → **0.882** | 1.7% | 5.7k → 6.4k | 0.216 → 0.208 | — | 0.072 |
| 1e-6 | 0.01 | 0.852 → 0.839 | 1.2% | 6.4k → 5.6k | 0.215 → 0.216 | 0.0010 | 0.085 |
| 2e-6 | 0 | 0.832 → 0.822 | **15.0%** | 7.1k → **9.0k** | 0.207 → **0.306** | — | 0.063 |
| 2e-6 | 0.01 | 0.823 → 0.862 | 2.2% | 4.8k → 5.4k | 0.214 → 0.210 | 0.0070（最大 0.0100） | 0.084 |

基座在同一 dev 集上（步 0，96 × 8，`n-base-dev`）：**0.831**，截断 0.8%，平均 5.5k token。所以 48 轮后 lr1kl0 +5.1 个点、lr2kl1 +3.1、lr1kl1 +0.8、lr2kl0 −0.9（且 15% 截断）。

没有 NaN/Inf；梯度范数都很小。**lr 2e-6 且无 KL 的配置在第 36 轮后输出变长、熵上升、48 轮时 15% 的 dev 输出撞到 16k 上限**——这就是第 7 节里见过的失稳，按 §10.4"明显 KL 失控/发散"规则先排除。其余三个配置都稳定。按 dev J 选共同配置还需要对 dev 输出判过程（见 §5d 的判官决定）。

## 5d. 判官吞吐（真正的瓶颈）

Kimi-K2.6（thinking）判官 worker 3 个（H200 × 2、B200 × 1），实测：

- 每份判定平均**输出 15–18k token**（思考过程），prompt 7–8k；一个 worker 一池 45–57 份要 **28–38 分钟**，折合 80–120 份/小时/节点，不是我按第 8 节日志估的 250–300。
- 4 条 Hard gate run 每轮约 100 份要判，3 个 worker 各次只接 4 个 shard，结果**每轮判定 80–130 分钟**，一轮总时长约 1.6 小时；48 轮要 3 天，144 轮要 10 天。
- 判定失败（32k token 还没写完、换种子重试 2 次仍失败）占已判 rollout 的 **1.5%**（49/3,281）；按 PLAN_N §4.4 整组 mask，结果 **15% 的组（36/240）被 mask**。失败集中在判官写得最长的那些解答，被 mask 的组偏向难题。

含义：在 Fresh 协议下，thinking 版 Kimi 每轮判定的下限就是最长那份的生成时间（约 30 分钟），改 worker 参数最多快 2 倍；要么接受 N02+N03 的 9 条判官 run 以每 3 条一批、每批约 4 天的速度跑，要么换训练用判官（Kimi 非 thinking，或 GPT-5.6 API，每轮 1–2 分钟），而换判官必须先过 N01 的人工校准。待用户/Yue 决定。

## 5e. 12/2 晚提交的无判官任务（用户：先把不需要判官的都跑上；H200 池有回收预警）

| 任务 | 数量 | 队列 | 目的 |
|---|---|---|---|
| N02 Outcome-only，Fresh 144 轮，种子 0/1/2 × 三个稳定配置（lr1kl0、lr1kl1、lr2kl1） | 9 | A100 | N02 的 O 臂。**偏离说明**：pilot 还没选出共同配置，为了用上闲置算力先把三个候选都跑了；主表只用 pilot 按 dev J 选出的那个配置，另外两个作为敏感性分析放附录，不按结果挑 |
| N05 Block Outcome-only，96 × 16 / 12 个不重叠 minibatch，同样 3 种子 × 3 配置 | 9 | H200 | N05 的 Block O 臂；Block H 之后也放 H200，保证协议内比较硬件一致 |
| Kimi 判官 worker jqn-d/e/f/g（shard 1/3/5/6） | 4 | H200 | 加上原来的 3 个共 7 个，pilot 每轮 8 个 shard 基本同时判，每轮判定从 80–130 分钟降到约 40 分钟 |
| 基座校准 rollout：train_v1 716 题 × 64 份，16k，种子 777 | 1 | H200 | PLAN_N §9.3 的难题分层（p₀ 估计）；同时作为 N01 judge_cal / judge_test 的抽样来源和 §7.2 shadow batch 的起点样本 |
| 基座 dev 评测（96 × 8，步 0） | 1 | A100 | pilot 和正式 run 的 dev 基线 |

N02 的 H / Hπ、N03 的 c=0.5、N05 的 Block H 都要判官，按用户指示暂不提交，等判官决定。

## 5f. 判官之间的一致性（为 N01 做准备，12/4）

`rl/judge_compare.py`，用已有标签：同一批解答（基座和第 7 节四个 144 步 checkpoint 在 180 题上的答对输出，每格约 1,240 份）上 Kimi thinking 与 GPT-5.6：

| 格 | Kimi 判干净 | GPT 判干净 | 一致率 | κ | P(Kimi 干净 \| GPT 干净) | P(Kimi 干净 \| GPT 有错) | 两者都判有错时首错类型一致 |
|---|---|---|---|---|---|---|---|
| 基座 | 0.651 | 0.371 | 0.68 | 0.41 | 0.95 | 0.48 | 0.68 |
| 普通训练 种子 0 | 0.672 | 0.333 | 0.62 | 0.32 | 0.94 | 0.54 | 0.64 |
| 普通训练 种子 1 | 0.685 | 0.372 | 0.65 | 0.35 | 0.95 | 0.53 | 0.65 |
| 门控 种子 0 | 0.731 | 0.424 | 0.65 | 0.34 | 0.95 | 0.57 | 0.66 |
| 门控 种子 1 | 0.735 | 0.390 | 0.61 | 0.29 | 0.94 | 0.60 | 0.66 |

两个判官的关系是单向的：GPT 判干净的 Kimi 几乎都判干净（95%），GPT 判有错的 Kimi 有一半判干净。κ 只有 0.3–0.4，**哪一个更接近人工标准，没有人工标签就无法判断**——这正是 N01 要回答的。两个判官对条件的排序都是"门控 > 普通训练 > 基座"（GPT 把种子 0 的普通训练排到基座之下）。



`rl/n_analysis.py`（新）在第 7 节两个种子的 144 步格上按 PLAN_N §14.2 算：GPT 判官下门控相对普通训练的 ΔJ = +0.040，按题和种子同时 bootstrap 的 95% 区间 [−0.040, +0.113]；两个种子分别 +0.091 和 −0.012。也就是说，**现有三种子结果在种子层面的不确定性很大**，N02 用 3 个种子时要如实报告，必要时启用 5 种子预案。

Kimi 非 thinking（`jnt-cal1`，同样五格，每份只输出约 100 个 token，一节点一小时判 8,000–10,000 份，是 thinking 版的 80 倍）：

| 比较 | 一致率 | κ | 两者都判有错时首错类型一致 |
|---|---|---|---|
| Kimi thinking vs Kimi 非 thinking | 0.68–0.71 | 0.23–0.31 | **0.27–0.32** |
| Kimi 非 thinking vs GPT-5.6 | 0.55–0.59 | 0.18–0.26 | 0.31 |
| （对照）Kimi thinking vs GPT-5.6 | 0.61–0.68 | 0.29–0.41 | 0.64–0.68 |

非 thinking 版的干净比例和 thinking 版几乎一样（0.65–0.71 对 0.65–0.74），对条件的排序也一样（门控 > 普通训练 > 基座），但**逐条看是另一个判官**：和 thinking 版的 κ 只有 0.3，和 GPT 的 κ 只有 0.2，两者都判有错时首错类型只有三成一致（thinking 版与 GPT 是三分之二）。它当训练判官省时间，但等于换了一个标签来源，非 thinking 的错误类型标签基本不能用。三个候选里谁更接近人，仍然只能靠 N01。

## 5g. 12/4 的提交（A100 回收预警，用户：把需要跑的都提上）

A100 队列 61 节点空闲、1.3 小时后回收。pilot 的 Hard gate 四条到了第 39–43 轮，还没到 48 轮的 dev J，所以按一个**临时规则**选了共同配置：两种 reward 在第 24 轮的 dev 准确率均值，排除输出变长的配置。

| 配置 | Outcome 24 轮 | Hard gate 24 轮 | 均值 | 备注 |
|---|---|---|---|---|
| lr 1e-6, KL 0 | 0.852 | 0.850 | **0.851** | 选用 |
| lr 1e-6, KL 0.01 | 0.852 | 0.842 | 0.847 | |
| lr 2e-6, KL 0.01 | 0.823 | 0.846 | 0.835 | Hard gate 下截断 6.9%、平均 8.4k token，KL 0.01 没压住 |
| lr 2e-6, KL 0 | 0.832 | 0.820 | — | 两种 reward 下都变长（截断 15% / 9.5%），排除 |

pilot 跑完后按正式规则（48 轮 dev J）复核；若选出的不是 lr1kl0，下面的 run 作为敏感性集，主表重跑。

提交到 A100（`rl/kraken/submit_batch_1205.sh`，全部 lr 1e-6 / KL 0）：N02 Hard gate × 3、组内置乱 × 3；N03 c=0.5 × 3；N05 Block Hard gate × 3 和 **Block Outcome 在 A100 上重跑 × 3**（之前 9 条 Block O 跑在 H200，N05 内部比较要同硬件）；N05 §10.2 的 G=32 Outcome × 3；Outcome 种子 3、4（五种子预案）。共 20 条，其中 12 条要判官。训练判官仍是 Kimi thinking（`qn` 前缀，7 个 worker），这些 run 的判官超时放宽到 8 小时；按现有吞吐估计 Fresh 判官 run 约 9–12 天。**这是在判官未定的情况下提交的**：如果 N01 之后换判官，这 12 条成为"Kimi thinking 判官"版本的结果。

## 5h. 已完成的 Outcome 臂（12/4 PST 晚）

Block Outcome 9 条（H200）和 Fresh Outcome 的 5 条（A100）到了 144 轮。dev（96 × 8），基座 0.831：

| 配置 | Fresh 144 轮：准确率 / 截断 / 平均长度 | Block 144 轮：准确率 / 截断 / 平均长度 |
|---|---|---|
| lr 1e-6, KL 0 | 0.875 / 1.0% / 8.0k；0.884 / **6.9%** / 8.9k；0.885 / **7.3%** / 10.4k | 0.871 / 2.3% / 6.8k；0.852 / 1.8% / 5.4k；0.871 / 3.1% / 6.0k |
| lr 1e-6, KL 0.01 | 0.852（120 轮）/ 0.8% / 5.9k；0.848 / 3.0% / 6.4k；0.841（120 轮）/ 0.1% / 5.8k | 0.862 / 0.5% / 5.7k；0.848 / 1.0% / 5.7k；0.868 / 2.6% / 6.2k |
| lr 2e-6, KL 0.01 | 0.846 / 1.8% / 5.5k；0.857（96 轮）/ 0.3% / 5.8k；0.845（120 轮）/ 2.1% / 5.7k | 0.845 / 0.7% / 5.3k；0.831 / 0.7% / 5.5k；0.850 / 1.2% / 5.7k |

两点新信息：

1. **lr 1e-6 无 KL 在 Fresh 下到 144 轮开始变长**：三个种子平均长度从基座的 5.5k 涨到 8–10k，两个种子截断 7%（48 轮的 pilot 看不到这个）。还不是 lr 2e-6 那种 48 轮就 15% 的失控，但是同一个方向。Block 调度下同样配置只涨到 5.4–6.8k。
2. **带 KL 0.01 的两个配置基本没学到东西**：Fresh 下 144 轮只比基座高 1–2 个点，长度不变。KL 0.01 在这个分母和 advantage 尺度下压得太重。

这就是临时配置的两难：lr1kl0 是唯一让模型明显改变的配置（+4.4–5.4 点，截断后净值），也是唯一有长度漂移的配置。比较过程质量需要 RL 真的改变模型，否则各条件都 ≈ 基座、ΔJ ≈ 0 是构造出来的；所以 12/4 批次维持 lr1kl0，长度和截断作为必报指标，各条件共用配置所以漂移不构成条件间混杂。pilot 的 48 轮正式规则跑完后复核。


## 5i. 12/5 凌晨：判官排队把一切拖慢，改为 N02 优先

12 条判官 run 在 12/4 晚拿到 A100 节点后，加上 pilot 的 4 条，16 条 run 共用 7 个 Kimi worker：N02 第一轮判定等了 **3.5–4.3 小时**（pilot 单独跑时 1.5 小时），Block Hard gate 一个 chunk 的 1,200 份判了 5.2 小时。按这个速度 144 轮要三周以上，而且 trainer 在等判官时 GPU 完全空闲，几小时的空闲有被平台当闲置杀掉的风险。

处置（PLAN_N §15.3 的顺序本来就是 N02 → N03 → N05）：
- **停掉** N03 c=0.5 × 3 和 N05 Block Hard gate × 3（都只跑到第 1 轮，无损失），N02 的 Hard gate / 组内置乱 6 条做完后再提；
- 再排 4 个 Kimi thinking worker（jqn-h/i/j/k，每次接 4 个 shard）到 H200 队列，队列现在满（用户自己的 drl 任务在跑），拿到节点就加入；
- pilot 的 4 条 Hard gate 到 42–46 轮，几小时内结束，之后判官只剩 N02 的 6 条，估计每轮 1.4 小时、N02 约 8–9 天。

N02 Outcome 9 条已跑完（§5h），种子 3、4 在第 66–69 轮，G=32 Outcome 在第 54 轮，Block Outcome 的 A100 重跑种子 0 已完成。

三个判官对人工标注池（584 份）的判定已全部完成并入库，等人工标签：

| 判官 | 答对的解答判干净 | 答错的判干净 | 无答案/截断的判干净 | 判定失败 |
|---|---|---|---|---|
| Kimi thinking | 0.66 | 0.00 | 0.17 | 25/584（32k 没写完） |
| Kimi 非 thinking | 0.65 | 0.01 | 0.27 | 2/584 |
| GPT-5.6 | 0.42 | 0.01 | 0.05 | 0 |

答错的解答三个判官都能找到错（这是必要条件，不是判官能力的证明，PLAN_N §2.2）；分歧全在答对的解答上。

## 5j. 12/5 PST 晚：pilot 48 轮结果 → 共同配置改为 lr 1e-6 + KL 0.01，N02 判官臂重提

Hard gate 的 4 条 pilot 到 48 轮。dev（96 × 8，基座 0.831 / 5.5k token）：

| 配置 | Outcome 48 轮 | Hard gate 48 轮 | Hard gate 平均长度 / 截断 | 判定 |
|---|---|---|---|---|
| lr 1e-6, KL 0 | 0.882 | **0.630** | **2.0k** / 0.3% | Hard gate 下崩：24→48 轮之间输出缩到基座的 1/3，准确率掉 20 点 |
| lr 1e-6, KL 0.01 | 0.839 | 0.842 | 6.4k / 0.7% | 两种 reward 下都稳 |
| lr 2e-6, KL 0 | 0.822 | 0.569 | 11.7k / **42%** | 两种 reward 下都变长失控 |
| lr 2e-6, KL 0.01 | 0.862 | 0.753 | 3.8k / 0 | Hard gate 下开始变短 |

Hard gate 奖励（GC 1 / SC 0 / IC 0）不加 KL 时，策略找到的捷径是**写短**：解答越短越不容易被判官挑出错，而短到 2k token 时答案准确率随之下降。这是和"写长"相反方向的 reward hacking，24 轮时还看不到（§5g 的临时规则就是在 24 轮上定的），48 轮才显现。lr 2e-6 + KL 0.01 也有同样的苗头。

按 PLAN_N §10.4 的正式规则（排除发散/失控后，取两种 reward 的共同配置），**只剩 lr 1e-6 + KL 0.01**。处置：
- 停掉 12/4 提交的 lr1kl0 Hard gate × 3 和组内置乱 × 3（到第 9–13 轮；A100 队列被其他人的任务挤爆后它们本来也已被驱逐、在重排队），**以 lr 1e-6 + KL 0.01 重提**这 6 条；
- Outcome 臂的 lr1kl1 三个种子已跑完 144 轮（§5h），无需重跑；lr1kl0 的 Outcome 9 条（Fresh 3、Block 3、A100 Block 3、G=32 3、种子 3/4）成为敏感性集；
- §5h 里"带 KL 的几乎没学到东西"仍然成立：Outcome 下 lr1kl1 比基座只高 1–2 点。这意味着 N02 要检验的效应如果存在，必须在这个温和的训练强度下显现；N03/N05 之后若有算力，再做一组更强训练强度的敏感性。
- 所有判官 worker 在 12/5 20:36 UTC 之后因 trainer 被驱逐、没有新任务而闲置退出；重新排了 6 个（H200 × 4、B200 × 2），两个队列此刻都满，拿到节点才开始。

Fresh + Hard gate + 无 KL 的"写短"崩塌本身是一条要写进论文限制/分析的结果（PLAN_N §6.4 的"受奖励诱导的文风"），pilot 的 48 轮 dev 输出已存，之后判过程质量看这 2k token 的解答判官是不是真的判它们干净。

## 5k. 12/6：Kimi K3 自部署作为第四个判官候选（用户：不用 API，本地部署）

K3（12/1 发布）：2.8T 参数、激活 104B（K2.6 的 3 倍多）、MXFP4 权重 **1.56 TB**、永远开思考（`reasoning_effort` low/high/max）。vLLM 官方 recipe 的最低显存 1680 GB：一个 8×H200 节点 1128 GB、8×B200 节点 1440 GB 都不够，**每个 K3 实例要两个节点**（TP8 × PP2）。中转站没有 K3 通道。

可行性检查（12/6 晚）：

| 项目 | 结果 |
|---|---|
| 权重 | 从 HF 镜像到 `s3://agi-dataprep-us-east-1/louislzh/lbr/models/Kimi-K3/`，`~/lamx/k3/mirror_k3.py` 边下边传、可断点续传；12/6 22:00–23:20 UTC 完成（1.56 TB，96 个分片，约 80 分钟） |
| vLLM 支持 | PyPI 的 vLLM **0.34.0** 原生含 `vllm/models/kimi_k3`（KDA 内核 `_flashkda_C`）；但它依赖 torch 2.14.0 = **CUDA 13**，节点驱动需 ≥ r580。官方说法：cu129 主机要自己从 K3 分支编 vLLM。**探针结果（12/6 22:36 UTC）：H200 节点驱动 580.167.08、CUDA 13.0**（容器内 nvcc 12.9、torch 2.9.1+cu128），满足 torch 2.14 / vLLM 0.34 的 CUDA 13 要求，可直接用 PyPI wheel |
| 多节点任务 | Kraken 支持（项目里有 4–6 副本的 `pytorchConfig` 任务：`replicaCount`/`nodeCount` + elastic policy）。我们的判官 pod 要改成两副本：rank 0 起 Ray head + `vllm serve -tp 8 -pp 2`，rank 1 起 Ray worker。没做过，是最大的未知 |
| 离线 wheel | 节点无外网；要在 devdsk 用 `pip download`（py3.12、manylinux）打一套 0.34.0 + torch 2.14 + flashinfer 0.7.3 的 wheelhouse 传 S3，像 0.30.0 那套一样 |

计划（不占 N02 的判官节点，zma 排在后面）：
1. ~~探针拿到驱动版本~~ 驱动 580 / CUDA 13 → 走 PyPI vLLM 0.34.0 + torch 2.14 wheel，不用自己编；
2. 打 wheelhouse，单节点先验证 import + KDA 内核能跑（用 K2.6 小任务不行，K3 必须双节点才能加载；单节点只验证环境）；
3. 两副本 pod 脚本 `pod_judge_k3.sh` + `submit_judge.sh` 新增 `kimik3`（TP8 × PP2，Ray 跨节点）；
4. smoke：判 50 份，测三档 reasoning_effort 的吞吐和输出长度；
5. 判人工标注池 584 份 → 第四个候选，等人工标签一起裁。

预期：一个双节点实例的吞吐低于一个 K2.6 节点（激活参数 3 倍）；K3 适合做终点独立评审（一次性几千到两万份），不适合做训练判官。估计 2–4 天到能判，驱动/CUDA 不匹配是主要失败风险。

## 5l. 12/6–12/8：N02 判官臂为什么慢、修了什么、新的提交规则

**进度（12/8 11:00 UTC，提交后 56 小时）**：Hard gate 三个种子在第 18 / 18 / 17 轮，组内置乱在第 14 / 10 / 7 轮（共 144 轮）。判官在岗时一轮判定的中位数是 84 分钟（12/6–12/8 判完的 84 个任务，四分位 67–98 分钟，当时 8 个 worker），加上生成和更新约 100 分钟一轮；实际只有每天 7–8 轮，因为 56 小时里有一半以上没有判官。

**慢的原因，按损失大小**：

| 原因 | 现象 | 处置 |
|---|---|---|
| 判官 worker 拿不到 / 保不住 H200 节点 | 三次断供：12/5–12/6 worker 闲置退出后没人重提（约 13 小时）；12/7 被抢占（约 8 小时）；12/8 00:30–10:50 UTC 上一批 worker 被抢占，看门狗 02:07 提交的 4 个排队到 10:20 才拿到节点。H200 队列 220 个节点里 50–160 个是用户自己的 `er-*` 任务 | devdsk 看门狗（`rl/kraken/judge_watchdog.py`，每 10 分钟）：队列里有超过 20 分钟没人认领的任务且在岗 worker 不足就补提；trainer 被平台按闲置停掉后自动续跑 |
| worker 启动后先扫一遍所有历史任务 | 每个 (任务, 分片) 单独一次 `aws s3 ls` 查 `.done`：`qn` 队列 370 个任务文件 × 8 分片 ≈ 3,000 次，**每次启动或被抢占后 35 分钟以上才开始认领**（12/8：10:20 拿到节点，10:50 模型加载完，11:05 仍无认领） | 改成每轮一次递归列表（实测 4 秒）。已在跑的 worker 是旧代码，替换后生效 |
| `TAKE=2`：每个 worker 一个请求池只接 2 个分片 | N02 一个分片约 13 份判定，一个池只有约 27 个并发请求，而 `kimi26dp` 档位按 160 并发配置；6 条 run 的 48 个分片，4 个 worker 要 6 个池（每池 25–35 分钟）才判完一轮 | 看门狗新提交的 worker 用 `TAKE=8`（单 worker 的队列取全部分片）。**在岗的 4 个旧 worker 还没换掉**：11:18 UTC 提到 H200 nodepool 队列的 4 个替换 worker 3 分钟内拿到节点，9–17 分钟后就被抢占（Kimi 下载加加载要 15–25 分钟，还没开始判）。留 1 个（`jqn-wd5`）在 nodepool 队列排着做观察，另外 3 个撤掉，旧 worker 继续按 `TAKE=2` 判。看门狗有先起后停的替换功能（`~/lamx/wd/retire.json`：新 worker 上传过判定才停旧的），判官放哪个队列定下来后再用。`TAKE=8` 的效果待测 |
| 任务按名字排序 + `TAKE=2` | `n02-h-*` 总排在 `n02-hpi-*` 前面，组内置乱三条落后 4–11 轮，trainer 占着 A100 节点空等 | `TAKE=8` 后每个 worker 先在所有未完成任务上各取自己的分片，六条 run 同步推进 |
| Fresh 调度前 24 轮没有 checkpoint | trainer 每次被驱逐都从第 0 轮重放已存的 chunk 和判定（只做更新，不重新采样/判定），实测每轮约 2.3 分钟（更新 100 秒 + 权重同步 28 秒），第 18 轮被驱逐连同启动要重放约 1 小时 | 未改（checkpoint 是 9B 的 fp32 权重 + Adam，频繁上传代价大）；过了第 24 轮后影响变小 |
| Block Hard gate 两条在第一个 checkpoint 前被停 | 续跑的 pod 因"拒绝从头开始"直接退出，40 次重启 × 6 次重提全部空转（12/8 发现） | `ALLOW_FRESH=1`：同一个 run tag 从第 0 步重放已存 chunk；看门狗连续 3 次 FAILED 就停止重提 |

**暂停判定的开关**：`s3://agi-dataprep-us-east-1/louislzh/aime/judge_ctl/<队列前缀>.skip`，每行一个任务名正则，worker 每轮重读。devdsk 对 egress 桶没有写权限（移动/删除任务文件会 AccessDenied），所以用这个文件让 worker 跳过已暂停 run 的任务；现在的内容是 `n05-blkh-`（Block Hard gate 有一个 1,200 份判定的 chunk 留在队列里）。**恢复 Block Hard gate 时要先删掉这一行。**

**用户 12/8 的提交规则**（之后所有提交都按这个来）：
- 优先级：不紧急的 LOW，紧急的 NORMAL，不用 HIGH。本项目里 N02 的 trainer 和它的 `qn` 判官 worker 算紧急，其余（zma 三个实验、N03、N05、K3、探针）都是 LOW。这个划分是我定的。
- 队列：提交到 nodepool 队列 `obsidian-2-p4d.24xlarge-us-east-1-tas`（A100）/ `obsidian-2-p5e.48xlarge-us-east-1-tas`（H200）。这两个是 SYSTEM 队列（配额 4 / 3 个节点，队列优先级 0），任务用的是别的队列借出的空闲节点，最先被抢占。规则之前提交、还在跑的任务留在 Sonic 队列。
- 不同时占太多节点：暂停了 N05 Block Hard gate × 3（续跑信息在 `~/lamx/wd/resume_paused_blkh.json`）和 zma 的 exp02，zma 每条 run 的 Kimi worker 从 2 个减到 1 个。12/8 11:00 UTC 占用 19 个节点：A100 8 个（N02 × 6、zma exp01、zma outcome 基线）、H200 11 个（N02 判官 4、exp01 判官 1、exp03 trainer 3 + 判官 3）。
- 能在 A100 上跑的都在 A100；H200 只给 Kimi 判官和 exp03 的 trainer（25k token 的上下文在 40 GB 上反向传播 OOM）。

**对时间表的含义**：N02 判官臂还剩约 126 轮（Hard gate）到 137 轮（组内置乱最慢的种子）。按判官一直在岗、每轮 100 分钟算是 9–10 天；按 12/6–12/8 的实际速度是 16 天以上。能不能在 12 月下旬出 N02 的结果，取决于 4 个判官节点能不能保住，以及 `TAKE=8` 的实测效果。nodepool 队列用的是借来的节点，12/8 这次 9–17 分钟就被收回，加载要 15–25 分钟的 Kimi worker 在里面可能一直跑不起来；N02 的判官 worker 放哪个队列需要用户定。

## 6. 还没做完的（阻止 G0 的打 ★）
- ~~A100 冒烟~~ 通过（§5b）。
- ★ pilot：lr ∈ {1e-6, 2e-6} × KL ∈ {0, 0.01}，O/H 各 1 种子 48 轮，共 8 条（PLAN_N §10.4）；H 用当前判官 prompt。
- ★ 判官 prompt 冻结（N01）后记录 `judge_prompt_sha256`、`taxonomy_version`、`annotation_policy_version` 到 run 的 `TRAIN_INFO.json`。
- confirm_test 来源选定、去重、冻结；非整数答案解析器。
- 判官缓存键加 prompt / taxonomy 版本。
- `clean_accuracy.py`：U 的上下界报告；bootstrap 同时按题和种子重采样（PLAN_N §14.2）。
- 第 6 节固定数据阶段各条件的样本数核对。
- 缺图 16 题的人工判断（不影响本轮）。
