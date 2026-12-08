# Refolio

**Document parse repair agent and evaluation harness.**

Refolio repairs the *structure* of parsed documents — block roles, reading
order, furniture membership, list hierarchy, table geometry — on top of a
PageIR decoded from a single-page DoclingDocument. Every change is a
semantic patch applied atomically under hard invariants, with a fully
auditable run record. Refolio is LLM-free at the foundation: strategies are
pluggable, the judge layer is read-only.

## Four-layer architecture

```
src/refolio/
├── core/       固定底座（不可变地基）
│   ├── page_ir.py          PageIR 数据模型（块/载荷/关系/溯源/raw_anchor）
│   ├── docling_document.py 原始 DoclingDocument 的 NodeStore（校验/索引/树操作）
│   ├── docling_codec.py    DoclingDocument ↔ PageIR 双向编解码
│   ├── patches.py          语义级 Patch 定义（9 种结构修复操作）
│   ├── patch_ops.py        Patch 操作实现（原始树突变 + 冲突原因）
│   ├── transaction.py      原子事务应用器（all-or-nothing / best-effort）
│   ├── invariants.py       硬不变量校验器 → InvariantReport
│   ├── run_config.py       RunConfig（可序列化、带版本、稳定 config hash）
│   └── audit.py            AuditRecord / ModelTelemetry（全量可审计模型）
├── strategy/   可变实验面（本切片：接口 + NoOp 骨架，无 LLM 调用）
│   ├── base.py             RepairStrategy Protocol / StrategyContext
│   └── noop.py             NoOpStrategy（零补丁、零模型调用的基线）
├── eval/       只读裁判层（本切片：仅骨架与接口占位）
│   └── base.py             EvalCase / EvalResult / Scorer Protocol
└── service/    接入层
    ├── http_api.py         docling-serve 兼容 HTTP 骨架（解析后端与修复策略注入）
    ├── pipeline.py         decode → strategy → 原子事务 → 审计 的编排
    └── cli.py              CLI（version / inspect / apply）
```

**依赖单向边界（由单元测试强制卡死）**：`core` 与 `strategy` 严禁导入
`eval`（静态 AST 扫描 + 运行时 sys.modules 双重检测）；`eval` 可用 `core`；
`service` 可用全部层。

## Key design decisions

- **原始文档是唯一事实源**：PageIR 是确定性的语义视图；Patch 只改原始树的
  深拷贝；编码时未改动节点逐字节透传（含 `orig`、图片 data URI、任意额外
  字段），仅 `self_ref`/`parent`/`children`/`captions`/表格 cell `$ref` 等身份
  连接字段按重编号结果改写。
- **原子事务**：补丁批次在深拷贝上执行；任何冲突/非法补丁（all-or-nothing，
  默认）或被跳过（best-effort）都记录 patch id/index 与明确原因；源输入对象
  绝不被原地修改（事务内做快照比对）。
- **硬不变量**（全部强制，输出结构化 `InvariantReport`）：
  1. 源不可变；2. `$ref` 完整性（无悬空引用）；3. 树无环、双链一致；
  4. 几何保真（bbox/coord_origin 不丢、不凭空造，显式删除需留痕）；
  5. 图片资源保真（`data:` / `http(s)://` URI 不丢、不造假）。
- **红线**：**没有**逐字/字符级文本守恒闸门 —— 非逐字但结构合法的变更
  （如 split/merge 载荷文本）不会被硬不变量拦截（有专门测试断言）。
- **Readeva `server/docling.js` 契约对齐**：`body`/`furniture` 树分离；
  `title`/`section_header`、`text`/`paragraph`/`caption`/`footnote`、
  `list_item` + list 组、`table` + `table_cells`/grid、`picture` + 合法图片
  URI；`prov[0].bbox` 与 `coord_origin` 原样保留。测试内置生产归一化逻辑的
  Python 镜像（`tests/readeva_consumer.py`）逐字段验证可消费性。
- **单页边界**：`pages` 必须恰好一页；`key_value_items`/`form_items` 等容器
  非空即显式报错（`UnsupportedDocumentError` 族），绝不静默丢内容。

## Local setup (Windows, mamba + uv)

```bash
# 1. 专属 conda 环境（不污染其他项目环境）
D:/Environments/Miniforge/_conda.exe create -y -p D:/Environments/Miniforge/envs/refolio \
  --override-channels -c https://conda.anaconda.org/conda-forge python=3.12

# 2. 安装本仓库与开发依赖
D:/Environments/uv/uv.exe pip install \
  --python D:/Environments/Miniforge/envs/refolio/python.exe -e ".[dev]"
```

## Test & check commands

```bash
PY=D:/Environments/Miniforge/envs/refolio/python.exe
$PY -m ruff check .          # lint（含 I/N/UP/B/SIM 等）
$PY -m mypy src tests        # strict 类型检查（tests 有显式放宽段）
$PY -m pytest -v             # 90+ tests：编解码/契约/Patch/事务/不变量/边界/服务
```

## CLI smoke

```bash
$PY -m refolio.service.cli version
$PY -m refolio.service.cli inspect tests/fixtures/minimal_docling_document.json
$PY -m refolio.service.cli apply doc.json patches.json -o out.json --mode all-or-nothing
```

## HTTP facade (docling-serve compatible)

```
POST /v1/convert/file/async    multipart files → {task_id, task_status, ...}
GET  /v1/status/poll/{task_id} task_status: pending|started|success|failure
GET  /v1/result/{task_id}      {document: {md_content, json_content}, status, errors}
GET  /health
```

解析后端（`ParseBackend`）与修复策略（`RepairStrategy`）均为注入接口；
`NoOpStrategy` 下结果是对解析结果的忠实往返。

## Status: slice #1

- [x] 四层目录骨架 + 依赖单向边界测试
- [x] PageIR 双向编解码（单页，往返零损耗）
- [x] 9 种语义级 Patch + 原子事务（回滚/冲突记录/源不可变）
- [x] 硬不变量校验器 + 明确不做文本守恒红线
- [x] RunConfig（版本化/稳定 hash）+ AuditRecord（含模型遥测槽位）
- [x] docling-serve 兼容 HTTP 骨架 + CLI 骨架
- [ ] 修复策略（LLM 接入）— 后续切片
- [ ] 真实评测集与评分器 — 后续切片
