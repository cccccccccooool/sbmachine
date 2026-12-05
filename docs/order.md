# 阅读顺序、排查指引与数据资产规范

## 1. 新接任者阅读顺序

按以下顺序阅读可在最短时间内建立完整心智模型：

1. [`../README.md`](../README.md)：产品定位、前置依赖与 Web/CLI 快速上手。
2. [`README.md`](README.md)：维护文档总索引、按阶段代码入口与现行合同速查表。
3. [`../config/pipeline.yaml`](../config/pipeline.yaml)：唯一运行主配置（结合 [`../workbench/config_schema.py`](../workbench/config_schema.py) 了解核心字段分组）。
4. [`architecture.md`](architecture.md)：三阶段编排、解说域/媒体域/云调用域/工作台架构与事务模型。
5. [`modules/perception.md`](modules/perception.md)：DEM 解析、视频帧分类、粗切片与自动对轴实现细节。
6. [`operations.md`](operations.md)：启动参数、`.env` 凭据、目录布局、服务托管与常见故障处理。
7. [`engineering_style.md`](engineering_style.md)：代码风格、注释、契约保护与仓库卫生铁则。
8. [`../sbmachine/README.md`](../sbmachine/README.md)：`sbmachine/` 全部子包与模块地图。

---

## 2. 分层排查顺序

遇到运行异常、解说错位或出片异常时，严格沿上游到下游的交接链逐层核对，避免跨层猜测：

```text
1. 配置加载与合并（core/config_loader.py）
   └─ 核对 paths.output_root、有效配置输出、无同名键冲突
2. 输入与只读预检（sbmachine/pipeline/preflight.py）
   └─ 先跑 python3 -B run.py --dry-run 确认输入文件在位
3. 预处理 · DEM 解析与帧分类（tools/demo/parse_demo.py、tools/slicing/run_frame_type_slicer.py）
   └─ 核对 demo/demo_manifest.json 与 sbmachine/p0_segments.json
4. 粗切片与人工选段（sbmachine/demo/preprocessing.py、workbench/）
   └─ 核对 sbmachine/p1_rough_segments.json 与 output/workbench/<场次>.p2-selection.json
5. 自动对轴（sbmachine/perception/runner.py）
   └─ 核对 sbmachine/p2_handoff.json（需详细证据时加 --debug 查 diagnostics/p2/）
6. 云端端点与并发状态（sbmachine/inference/protocol.py、adapter.py）
   └─ 核对 .env（base_url / key / model）与 semantic.p3_concurrency
7. 确定性事实流（P3a，sbmachine/commentary/facts/rule_facts.py）
   └─ 核对 sbmachine/rounds_with_rule_facts.json 的事实条目与 rule_basis
8. 剧本编写与定向修订（P3b，sbmachine/commentary/style/style.py）
   └─ 核对 sbmachine/llmb_draft_package.json 的 candidates、expression 与 gate_notes
9. 选版编辑（P3c，sbmachine/commentary/editing/llmc.py）
   └─ 核对 sbmachine/commentary_content_options.json 的顺序、权限与 coverage_account
10. TTS 合成与混流出片（P4a/P4b，sbmachine/media/synthesize.py、mux.py）
    └─ 核对 commentary_render_package.json、p4a_tts_assets/、rounds/ 及 run_manifest.json
```

失败运行的简要诊断默认写入 `<paths.output_root>/error/<run_id>/failure.json`；需要保留完整暂存树、服务日志与 P2 诊断时，在运行命令中附加 `--debug`。

---

## 3. 内置数据资产规范（`database/` 与 `Prompt/`）

### 3.1 分层地图模板（`database/maps/*.json`）

现内置 11 张地图模板（`de_ancient`、`de_anubis`、`de_cache`、`de_cobblestone`、`de_dust2`、`de_inferno`、`de_mirage`、`de_nuke`、`de_overpass`、`de_train`、`de_vertigo`），由 `sbmachine/commentary/facts/spatial_context.py` 加载并全数生效：

- **可移动邻接原则**：「相接」仅表示存在真实可走路线（`walk` / `stairs` / `ladder` / `ramp` / `vent` / `drop` / `lift`），不等同于「能看到」；视野关系永不产生邻接判定。
- **模板与连边口径**：所有具备完整层级结构的 v2 分层图均可约束局部关系，缺中文名的点位自动按原名回退；模板内记录的全部实测/人工连边均作为可信空间事实生效。

### 3.2 战术规则书与启用链（`database/tactics/*.json`）

战术规则的唯一启用开关为 `Prompt/json/cs_game_rules.json` 内的 `tactics.enabled`：

- **未启用**：跳过战术求值，事实流记录 `tactic_diagnostics={"status": "disabled"}`，不影响基础解说。
- **启用后加载**：`sbmachine/commentary/facts/tactic_book.py` 的 `resolve_tactic_book()` 加载并编译 `database/tactics/<map>.json`；规则文件格式错误、缺解说许可提示词（`hint`）、地图不匹配或包含未接通条件时显式抛出 `TacticBookError`。
- **求值与消费**：`sbmachine/commentary/facts/tactic_facts.py` 按条件区间求极大交集段，命中后以 `kind=rule_relation`（`payload.rule_id="tactic/<id>"`）进入回合事实流；缺少存活人数证据时判为不可判定而非猜零；写稿与选版将其作为可选材料在 `hint` 许可范围内消费。
- 过程经验定义另见 `database/tactics/p1_process_experience.json`（由 `sbmachine/commentary/facts/process_context.py` 读取，仅用于定义候选动作承接，不作为硬证据）。

### 3.3 选手绰号表与运行时提示词

- **`database/player_aliases.json`**：存储 124 名职业选手的标准名、中文口语绰号与简介，由 `sbmachine/commentary/style/prompt.py` 与 `facts/visual_desc.py` 读取；仅向本局实际出现的选手注入绰号。
- **`Prompt/` 运行时资产**：
  - `Prompt/style_system_cloud.txt`：`standard` 赛事风系统提示词。
  - `Prompt/style_system_entertainment.txt`：`entertainment` 娱乐风系统提示词。
  - `Prompt/persona.txt`：主播人设口吻片段。
  - `Prompt/json/cs_game_rules.json`：规则层领域参数与战术开关配置。
  - `Prompt/json/hype_rules.json`：情绪与强度档位配置。
