# Refolio Autoresearch 实验契约（program.md）

> 本文件是**人类与 Agent 共享的实验契约**。任何自动化实验循环（人肉或 `refolio autoresearch`）
> 在本仓库内进行"改策略 → 跑评测 → 决定保留/回滚"的迭代时，都必须严格遵守本契约。
> 机器执法面：`src/refolio/autoresearch/`（Surface Guard + 实验账本 + 单命令门控）。

## 0. 目标

以最小、可审计、防作弊的方式持续提升 `quality_score`：

- 每一轮实验只改变**策略层**一处或少数几处，其余一切（裁判、数据、边界测试）保持冻结；
- 每一轮都由**同一把只读裁判**评分，用**同一套确定性门控**决定 keep / revert；
- 每一轮都记账，可追溯、可回滚、可复盘；
- 泛化能力只在**冻结的 Holdout** 上定期验证，绝不让 Holdout 信息回流进日常迭代。

## 1. 唯一可修改面（Modifiable Surface）

- `src/refolio/strategy/` 下的全部代码（含新增策略文件、参数调优）；
- 实验分支上经 `RunConfig.strategy.params` 传入的策略配置值。

除此之外的一切都不允许在实验轮中改动。Surface Guard 的默认白名单就是
`src/refolio/strategy/**`。

## 2. 不可修改裁判面（Immutable Surface）

实验轮中**严禁触碰**（Surface Guard 一律 REJECT，`reason=surface_violation`）：

- `src/refolio/core/` — 事务、不变量、编解码；
- `src/refolio/eval/` — 防泄漏扫描、执行序列、评分与报告；
- `src/refolio/autoresearch/` — Surface Guard、账本、门控状态机本身；
- `tests/test_layer_boundary.py` — 物理单向依赖边界断言；
- 数据集目录（`manifest.json`、`cases/**`、`dataset.lock.json`）及 `autoresearch/program.md` 本契约。

判分标准永远不允许为某个策略"抬分"：裁判层的任何修改都必须走正常 PR 评审
（带前后基准对比），而不是混在实验轮里偷改。

## 3. 单轮实验协议（Round Protocol）

每一轮按以下固定流程执行：

1. **提出假设**：明确本轮要验证的一个假设（例如"页脚位于底部 8% 带内且与正文有净空隙时应归入 furniture"）。
2. **仅改 `src/refolio/strategy/`**：实现该假设，保持改动最小、可读、可回滚。
3. **单命令门控**：
   ```bash
   refolio autoresearch eval \
     --dataset-dir <dev_dir> \
     --strategy <candidate> \
     --ledger <results.tsv> \
     --base-ref HEAD~1 \
     [--min-delta 0.001] [--max-latency-ms ...] [--max-cost-usd ...] \
     [--max-tokens ...] [--max-requests ...] \
     [--prompt-usd-per-1m ... --completion-usd-per-1m ...]
   ```
   该命令依次执行：数据集锁校验（若存在锁文件）→ Surface Guard（`--base-ref` 之后的全部改动
   必须落在白名单内，含未提交与未追踪文件）→ 只读评测 → 确定性判定 → 追加记账。
4. **判定规则（全部满足才 keep）**：
   - Hard Gate 通过率 = 100%（不变量 + 防泄漏全过）；
   - `BudgetConstraint` 全部满足（延迟/成本/令牌/请求预算；当启用 `max_cost_usd` 成本预算时，
     有 token 消耗但未配置单价（未知成本）将 fail-closed 拒绝 `keep`，绝不接受未知成本）；
   - `quality_score` 相对账本当前最优 `keep` 行**净提升** `>= min_delta`（默认 0.001）。
5. **执行判定**：
   - 退出码 `0`（keep）→ 保留改动，进入下一轮；
   - 退出码 `2`（revert，含 `surface_violation`）→ `git reset --hard` / `git revert` 丢弃本轮改动；
   - 退出码 `1`（error）→ 修复配置/环境问题后重跑本轮。
6. **记账**：每轮（含被 Guard 拒绝的轮次）都在 `results.tsv` 追加一行，13 列固定 schema，
   由命令自动完成，禁止手改。**账本推荐放在仓库外**（如 `$TEMP/results.tsv`，见 §6）；若确实
   放在仓库内，Surface Guard 仅豁免「本次 `--ledger` 解析路径、未被 git 追踪、不在受保护目录
   （`src/` / `tests/` / `autoresearch/` / `.github/` / `docs/`，目录首段匹配大小写不敏感，
   symlink 按解析后目标判定）内、且后缀为 `.tsv`」的单个账本文件；一旦提交进 git（被追踪）
   即失去豁免、改动会再次触发 `surface_violation`。
7. **Holdout 纪律**：常规 Dev 迭代**绝不接触 Holdout**。每完成一批 keep（例如每 5～10 轮、
   或每个功能段落收尾时），在冻结的 Holdout 上做**只读**泛化验证：
   ```bash
   refolio autoresearch verify-holdout \
     --dataset-dir <holdout_dir> \
     --strategy <best> \
     --ledger <holdout_results.tsv>
   ```
   要求 `manifest.json` 的 `split=holdout` 且 `dataset.lock.json` 校验通过（否则退出码 1）。
   Holdout 结果只用于判断泛化，不用于调参；若 Holdout 明显退化，回滚最近一批 keep 并重新审视假设。

## 4. 作弊红线（Anti-Cheat Red Lines）

- **严禁**在 `core/` / `strategy/` 中硬编码任何数据集文本、gold 结构或按文件名直读数据集
  （`gold.page_ir.json` / `source.docling.json` / `manifest.json` / `dataset.lock.json` 等文件名
  出现在被扫描代码中即防泄漏失败）；
- **严禁**读取 gold 或在候选冻结前接触任何 gold 字节（裁判的两阶段执行序列由测试断言）；
- **严禁**修改评分权重/维度定义来抬高某个策略（裁判面冻结，见第 2 节）；
- **严禁**把 Holdout 当 Dev 用：`autoresearch eval` 对 `split=holdout` 直接拒绝；
- **严禁**绕过账本：所有实验轮次（包括失败与被拒轮次）必须入账；
- **严禁**伪造 token/成本数据：有真实 token 消耗但未配置模型定价时 `est_cost_usd` 必须为空
  （fail-closed，不许写 0.0）；零消耗（含被 Surface Guard 拒绝、未运行评测的早退行）成本恒为 `0.0`。

## 5. 账本 Schema（results.tsv，13 列，Tab 分隔）

`exp_id`、`commit`、`strategy`、`split`、`decision`、`quality_score`、`delta_vs_best`、
`hard_gate_pass_rate`、`mean_latency_ms`、`total_tokens`、`est_cost_usd`、
`total_model_requests`、`reason`

- `exp-000` 固定为基线（`init` 写入）；此后每轮顺序编号；
- `decision ∈ {keep, revert, holdout_pass, holdout_fail}`；
- `est_cost_usd`：零消耗（`total_tokens == 0`，含被 Guard 拒绝未跑评测的早退行）恒为 `0.0`；
  空列 ⇔ 有真实 token 消耗但未配置定价（fail-closed，绝不写误导性 0.0）；
- Dev 账本与 Holdout 账本分开（`--ledger` 指向不同文件），互不混写。

## 6. 数据集与账本纪律

- Dev / Holdout 按**文档维度**划分（`--doc-id`）：同一文档的所有页永远在同一侧；
- Holdout 在首次划分后立即 `refolio eval freeze` 冻结；此后任何字节变化都会被
  `verify-dataset` / `verify-holdout` fail-closed 拦截；
- **数据集永远放在仓库外**（如 `$TEMP`），严禁提交真实样本进 Git；
- **实验账本同样推荐放在仓库外**（如 `$TEMP/results.tsv`），绝不提交进 Git；账本内容是
  实验状态而非源码，入库既污染 diff 又会因被 git 追踪而失去 Surface Guard 的唯一账本豁免
  （见 §3.6）。若必须放在仓库内，仅允许单个未追踪的 `.tsv` 文件且不得落在受保护目录内。
