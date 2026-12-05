> 本文说明系统是什么、如何编排、各领域如何协作以及为什么这样设计。具体运行行为以源码为准。

# 系统架构

## 1. 系统定位与三阶段总览

本系统是一条**人机合流**的 CS2 离线比赛录像解说生成管线：输入比赛录像与同场 `.dem`，输出配好中文解说的逐回合视频（或纯音频）。

全链划分为三个阶段：

1. **机械运转（P0–P2）**：DEM 解析 → 视频帧分类打标 → 粗切片 → 人工选段 → YOLO/OCR 自动对轴。只处理媒体、读数与时间轴对齐，不下解说判断。
2. **LLM 剧本编写（P3a–P3c）**：确定性事实流构建 → 整回合风格写稿与可选定向修订 → 选版编辑与局部时间修复。全阶段**零音频合成**。
3. **TTS 合成与混流（P4a–P4b）**：授权内联合选版、GPT-SoVITS 逐句实测与排程 → 精准解码切片与音画混流出片。

**双运行入口**：
- **一体化 Web 控制台（推荐）**：`workbench/server.py` 集成 YAML 配置编辑、Pass 1 预处理触发、粗切片段预览/多切点拆分/合并/改局号/选段清单提交、Pass 2~P4 续跑与 SSE 实时进度推送。
- **命令行总编排**：`run.py` 负责读取配置并调用 `sbmachine/run_all.py` 的 `run_all()`，默认提供 Rich 终端界面，并支持 `--dry-run`、`--turbo` 与 `--debug`。

不做人工选择、全自动认段的自动线（`sbmachine/perception/auto_line/`）属于**封存实验路径**，仅在未启用工作台合流线时作为惰性分发保留；正式交付口径统一走人机合流线（`runtime.workbench_line: true` + `runtime.p2_selection_json`）。

---

## 2. 端到端数据流与交接合同

机械运转四步之间严格通过单一文件交接，下游只读上游交付的一份产物：

```text
CS2/CS:GO .dem ┐
比赛录像视频   ┴─ P0 预处理 ───> demo/ + sbmachine/p0_segments.json
                   P1 粗切片 ──> sbmachine/p1_rough_segments.json
                   人工选段 ───> output/workbench/<场次>.p2-selection.json
                   P2 自动对轴 ─> sbmachine/p2_handoff.json
```

后续解说生成与媒体出片链路：

```text
sbmachine/p2_handoff.json
  ─> P3a 确定性事实流 ─> sbmachine/rounds_with_rule_facts.json
  ─> P3b 剧本编写 ────> sbmachine/llmb_draft_package.json
  ─> P3c 选版编辑 ────> sbmachine/commentary_content_options.json（零合成）
  ─> P4a TTS 合成 ───> sbmachine/commentary_render_package.json + p4a_tts_assets/
  ─> P4b 混流出片 ───> sbmachine/rounds/round_NNN.mp4（音频模式为 .wav）
```

**关键交接约束**：
- 清单模式下，局号由操作员在 Web 控制台给定，上游粗切片自带的局号不参与编排，比分 OCR 关闭。
- 自动对轴的正式交接产物为 `p2_handoff.json`（同时在需要时写出 `dem_data_rounds_list.json` 供元数据对照）；接口诊断默认不落盘，仅在 `--debug` 时写入 `<output_root>/debug/<run_id>/diagnostics/p2/`。
- 预检与交接校验只核对结构、时间基、回合标识与可消费字段，不做全线内容哈希比对、包级身份摘要或稿件来源摘要溯源。

---

## 3. 核心设计铁律

### 3.1 事实优先级

固定顺序：`DEM > 人工复核地图模板 > 确定性规则派生事实 > LLM 生成文本`。

- DEM 是唯一硬事实源；比分、击杀、C4 状态、血量、道具与胜负禁止从画面、音频或大模型文本推断。
- 画面（YOLO/OCR 与可选在线视觉）只提供坐标、计时读数、视角选手名与画面动作细节，不覆盖 DEM 硬事实。
- 减法只在自动对轴出口做一次：无法建立可信映射的区间撤出主线并原位标为不确定，不猜测硬凑；补位只提供段到 DEM 的映射与原始 DEM 数据。

### 3.2 P3 阶段 LLM 处理原则

程序可以多次加工处理 LLM 生成内容（如截断抢救、结构归一化、局部冲突重排、成稿定向修订与透传兜底），但**不得以 LLM 生成质量不佳为由直接打回或报错退出**。单回合模型异常时按既定降级路径保留可消费产物并记录诊断，不阻断整场交付。

---

## 4. 解说生成域架构（`commentary/`）

### 4.1 确定性事实流（P3a，`commentary/facts/`）

入口为 `facts/rule_facts.py` 的 `run_phase3a_rule_facts()`，消费 `p2_handoff.json` 与 `demo/`，产出 `rounds_with_rule_facts.json`（合同 `p2_round_facts_v2`）：

- **基础与状态事实**：`round_facts.py`、`bomb_state.py`、`loadout.py`、`utility_projection.py` 从 DEM 事件与冻结快照提取击杀、换人、道具、携包与开局经济事实，并经 `supply_enrichment.py` 补充点位中文名与分区人数。
- **空间、过程与战术派生**：`spatial_context.py` / `spatial_contacts.py` / `spatial_facts.py` / `spatial_focus_pipeline.py` 基于 v2 分层地图模板（`database/maps/*.json`，11 图全通，缺中文名的点位按原名回退，全部已记录连边生效）计算邻接接触与关注焦点；`process_facts.py` / `process_context.py` 与 `narrative_facts.py` 汇总回合过程与同场叙事主线；`tactic_book.py` / `tactic_facts.py` 在 `Prompt/json/cs_game_rules.json` 启用时求值 `database/tactics/<map>.json` 战术规则书（覆盖 7 图 98 条规则）。
- **交火差量与出口预算**：`engagement_delta.py`（受 `semantic.p3a_engagement_delta_enabled` 控制）在选材前构建原生 `engagement` 交火差量事实；`event_budget.py` 先完整计算全部事实，再按令牌桶预算（`p3a_event_budget`）与静段补发填谷策略（`p3a_quiet_stretch_fill`）做不改变事实成立时间的出口选材。
- **可选在线视觉供给**：`visual_desc.py` 在配置开启时按 3 秒网格抽帧调用云端 VLM，产出带独立 `source_id` 的 `visual_desc` 动作/姿态观察事实；关闭时不读视频、不发起 VLM 请求。

### 4.2 剧本编写与定向修订（P3b，`commentary/style/`）

入口为 `style/style.py` 的 `run_phase3b_direct()`（在单环境托管下与 P3a 共用 `phase_semantic.py` 子进程），消费 `rounds_with_rule_facts.json`，产出 `llmb_draft_package.json`（合同 `llmb_draft_package_v5`）：

- **双风格提示拼装**：`cloud_prompts.py` 读取 `Prompt/style_system_cloud.txt`（`standard` 赛事风，`cloud_round_script_request_v6`）或 `Prompt/style_system_entertainment.txt`（`entertainment` 娱乐风，`cloud_round_script_request_v7`），结合 `Prompt/persona.txt`、`database/player_aliases.json`（124 名选手外号表）与 `view_context.py` 选材上下文拼装整回合请求，并在出网前经 `compact_request_for_llm()` 拆信封瘦身；`prompt.py` 负责 `visual_desc` 身份去重渲染与 JSON 对象提取。
- **节奏密度与情绪表达**：`density.py` 计算共享节拍与估时预算；`emotion_policy.py` 融合硬事实强度与表达档位；写稿阶段声明 `expression` 四词（`从容叙述`、`克制调侃`、`紧张推进`、`爆发赞叹`），供下游映射到声音档位。
- **并发与后置定向修订**：各回合按 `semantic.p3_concurrency` 并发执行；开启 `semantic.draft_revision.enabled` 时，`draft_revision.py` 依据 `legal_coverage` 完整句安放账中的静音空档做定向补写/迁移（亦可经 `python3 -B -m sbmachine.phase3b_revise_cli` 独立复跑），始终保留最优可消费稿件。

### 4.3 选版编辑与局部修复（P3c，`commentary/editing/`）

入口为 `editing/llmc.py` 的 `run_phase3c()`（独立复跑入口 `sbmachine/phase3c_cli.py`），消费 `llmb_draft_package_v5`，产出 `commentary_content_options.json`（合同 `commentary_content_options_v1`），**全程不调用 TTS**：

- **三种编辑模式（`semantic.phase3c.editor`）**：
  - `off`（默认）：`passthrough.py` 将 B 候选程序化封装为内容选项变体，不调用主编排 LLM。
  - `match`：`match_editor.py`（`llmc_match_patch_request_v2`）单次整场请求做称呼与跨句一致性稀疏补丁。
  - `round`：`round_editor.py`（`llmc_round_options_request_v3`）按回合调用 LLM 编辑，并含截断抢救与 B 稿合并兜底。
- **表达定稿与局部冲突修复**：`expression_contract.py` 按「显式声明 > 原文单源继承 > 中性默认 `平述`」三级确定性规则绑定声音档位；开启 `semantic.phase3c.local_r.enabled` 时，`local_rearrange.py` 联合 `local_time_budget.py` 与 `speech_measure.py`（`speech_units_v1` 统一估时尺）仅针对预计口播拥塞或局尾溢出区做局部重编。
- **封存校验与覆盖账**：`options_contract.py` 校验选项包结构、顺序、依赖与显式权限；`legal_coverage.py` 在写盘前附挂 `coverage_account` 稿层正式覆盖账。

---

## 5. 媒体合成与混流域架构（`media/`）

### 5.1 TTS 合成与联合排程（P4a，`media/synthesize.py`）

入口为 `synthesize_content_options()`，消费 `commentary_content_options.json`，产出 `commentary_render_package.json`（合同 `commentary_render_package_v5`，同时兼容消费 `v3`/`v4`）及正式音频资产目录 `p4a_tts_assets/`：

- 仅在选项包显式授权范围内选版与排程：顺序冻结，只认显式 `drop` / `mandatory`，`hard_end` / `valid_until` 仅作参考期限，不替代实测音频边界。
- 通过 `audio_service/gpt_sovits_client.py` 合成 WAV 并实测精确帧长与时长，结合内容寻址缓存（`<output_root>/.cache/tts/`）实现幂等复用；必要时在 `semantic.voice_task.max_speed_factor` 批准范围内执行 `ffmpeg atempo` 保调变速并重新实测。
- 单回合无法满足约束时记为回合级失败/阻断，**不撤销其他好回合的已提交 checkpoint**；未被引用的冗余音频资产在 checkpoint 提交时自动迁出正式目录。

### 5.2 严格切片与混流出片（P4b，`media/mux.py` & `media/media.py`）

入口为 `mux_rounds()`，消费 `commentary_render_package.json` 与源视频，产出逐回合 `rounds/round_NNN.mp4`（`make_video: false` 时为 `.wav`）：

- `probe.py` 与 `clock.py` 规范化 FFprobe 媒体事实并做精确的秒/PTS/PCM 采样点换算，不产出内容摘要。
- `av.py` 将实测音频资产按采样点精准铺入回合 PCM 画布；`media.py` 与 `operations.py` 执行严格解码切片（`strict_decode` / CFR 归一化）或流复制（`legacy_copy`），切片缓存键由解析后源路径、区间与归一化帧率派生。
- 支持通过 `phase4.phase4b.vocal_suppression`（`none` / `eq` / `eq_ducking`）对游戏原声中的原有解说人声进行多段 EQ 衰减与旁链闪避压缩。
- 视频混流成功后默认清理中间画布 WAV；视频失败时保留已生成的画布 WAV 且回合保持 `failed`，不冒充 `audio_only`。

---

## 6. Web 控制台架构（`workbench/`）

`workbench/` 提供纯标准库 + PyYAML 实现的本地 Web 服务（默认监听 `127.0.0.1:18765`，严格校验 Host 防非授权跨站访问）：

- **一体化状态机（`pipeline_runner.py`）**：将 `run_all()` 的 Dry-Run、Pass 1（`demo_parse` + `video_marking` + `preprocess_slice`）与 Pass 2~P4 串入统一会话状态机 `idle → pass1_running → awaiting_p2_selection → pass2_running → complete/failed`，并通过 `/api/pipeline/events` SSE 推送实时阶段进度与日志。
- **人工选段模型（`model.py` + `app.js`）**：读取 `sbmachine/p1_rough_segments.json`，支持 HTTP Range 流式视频播放、即时缩略图生成（零服务端缓存落盘）、时长异常高亮（默认 `< 60s` 偏短 / `> 180s` 偏长）、多切点拆分、拖拽/上下排序、起始局号推算、单局改号与跨段合并；状态原子写入 `output/workbench/<场次>.draft.json` 与 `<场次>.p2-selection.json`，目录 inode 加独占锁防止多实例并发覆盖。
- **YAML 原位配置编辑器（`config_editor.py` + `config_schema.py`）**：以 `config_schema.py` 为唯一 UI 元数据表，首屏仅外露高频字段，其余收起至「高级配置」并支持中英文检索；保存时保留原始键顺序、列表结构与 `#` 注释，使用 SHA-256 `revision` 防并发写覆盖。

---

## 7. 云端调用层（`inference/`）

P3a 在线视觉、P3b 写稿与修订、P3c 选版全部经 `inference/` 分层调用 OpenAI 兼容端点：

- **`protocol.py`**：读取根目录 `.env` / 环境变量唯一三字段（`base_url`、`key`、`model`），远端强制 HTTPS（仅回环允许 HTTP）；提供 SSE 流式聚合、`<think>…</think>` 与 `reasoning_content` 剥离、脱敏日志、错误分类与指数退避重试。
- **`adapter.py`**：实现云端请求执行、硬总时限控制（`llm.total_timeout_sec`）与基于 `semantic.p3_concurrency` 的并发信号量控制。
- **`cache.py` & `memory.py`**：成功响应按 `(scope, model, endpoint, prompt_hash)` 缓存，会话历史受成本与轮数护栏约束。
- **`shim.py` / `llma.py` / `llmb.py`**：为上游业务模块提供薄调用适配入口。

---

## 8. 领域分包与依赖方向

`sbmachine/` 按业务职责分包（完整文件地图见 [sbmachine/README.md](../sbmachine/README.md)）：

| 子包 | 职责 |
|---|---|
| `pipeline/` | 总编排支撑：事务上下文（`context`）、只读预检与阶段合同校验（`preflight`、`stage_contracts`）、终端界面与进度状态（`display`、`progress_state`） |
| `runtime/` | 产物路径派生（`artifacts`）、原子 IO（`io`）、进程锁（`locks`）、资源节流（`resources`）、服务托管（`services`、`services_compose`）、跨进程进度事件（`events`）、语音任务配置（`voice_task`） |
| `contracts/` | 跨阶段共享对局数据结构（`match.py`：`MatchPackage` / `RoundRecord`） |
| `demo/` | DEM 查询（`query`）、异常局号归局（`dem_events`）、粗切片预处理（`preprocessing`）、播放尾界冻结（`playback`）、上游子进程任务（`jobs`） |
| `perception/` | YOLO HUD 路由、PP-OCR 引擎与文字解析、共享观测流、局号与时钟对齐、名单/C4 观测、交接装配与出口兜底（`auto_line/` 为封存实验包） |
| `commentary/facts/` | 确定性事实流、空间邻接、战术求值、交火差量、出口预算与在线视觉供给 |
| `commentary/style/` | 风格提示拼装、整回合写稿、节拍密度、情绪策略、视角上下文与定向修订 |
| `commentary/editing/` | 程序组包、整场/逐局编辑、局部时间修复、表达档位定稿、估时测量与稿层覆盖账 |
| `media/` | TTS 合成排程、PCM 画布、精确时钟换算、媒体探测、严格切片与混流出片 |
| `inference/` | 云端 OpenAI 兼容协议、适配器、并发护栏、成功响应缓存与会话记忆 |

顶层保留真实编排与独立复跑入口：`run_all.py`、`phase_yolo.py`、`phase_semantic.py`、`phase3b_revise_cli.py`、`phase3c_cli.py`、`common.py`。

**依赖方向约束**：编排骨架与顶层入口可导入子包组件；子包组件间只允许按数据流方向或依赖共用件导入，禁止组件反向导入总编排骨架。

---

## 9. 事务模型与目录布局

单次运行遵循「暂存 → 校验 → 原子提升」事务模型（`pipeline/context.py`）：

```text
<paths.output_root>/
├── .run.lock                 # 全局非阻塞运行锁（并发冲突返回 exit_code=3）
├── .cache/                   # 内容寻址跨次复用缓存（tts/、clips/）
├── .staging/<run_id>/        # 本次暂存 publish/、diagnostics/、cache/ 与有效配置
├── demo/                     # 已过 checkpoint 的 DEM 解析投影
├── sbmachine/                # 已过 checkpoint 的正式阶段 JSON 与回合交付物
├── error/<run_id>/           # 失败默认仅留 failure.json
└── debug/<run_id>/           # 仅 --debug 开启时归档工作树、缓存与诊断
```

- **准备（`prepare`）**：复制现有正式产物作暂存基线，按阶段顺序失效最靠前启用阶段及其全部下游产物，避免新旧事实混用。
- **提交（`checkpoint`）**：严格在 `execute → require_outputs → validator` 全部通过后才原子提升已校验产物（先备份旧目录再替换，失败逆序回滚），然后写入真实 `run_manifest.json` 汇总状态。
- **失败隔离**：局部坏回合不撤销好回合的已提交 checkpoint，但整批仍标记 `status: incomplete`、`publishable: false`；`exit_code: 0` 仅表示编排流程正常结束，是否整批可发布须以 `run_manifest.json` 为准。

---

## 10. 服务拓扑与跨进程进度

### 10.1 本地服务托管两模式

由 `runtime.manage_services` 选择托管模式：
- `manage_services: true`：`runtime/services.py` 的 `ServiceManager` 单环境进程托管。P2（`phase_yolo.py`）与 P3a+P3b（`phase_semantic.py`）以受管子进程运行，P3c / P4a / P4b 在编排进程内直接调用；按需拉起本地 GPT-SoVITS 并探测 `/openapi.json` 健康状态（复用已手动启动的服务），退出时仅关闭本次自有进程树。
- `manage_services: false`：`runtime/services_compose.py` 的 `ComposeManager` 通过 Docker Compose 错峰管理容器，各阶段在编排进程内调用。

### 10.2 跨进程进度事件

受管子进程通过 `runtime/events.py` 的 `ProgressEventWriter` 写入运行期进度 JSONL，父编排器校验 `run_id` 与单写者序号后转发给 Rich 终端界面（`pipeline/display.py`）或 Web 控制台 SSE（`workbench/pipeline_runner.py`）。进度通道异常只降级为不定进度，绝不干扰正式产物、checkpoint 或退出码。

---

## 11. 配置合并与派生规则

`core/config_loader.py` 的 `load_config()` 规则：
- 传入单个 YAML 文件直接加载；传入目录时按文件名字母序合并该目录顶层所有 `*.yaml`（标量值相同跳过，不同则报 `ConfigError` 并指明冲突键路径与双方文件）。
- 归一化 `paths.demo_output_dir` 与 `demo.parsed_dir`（同时给定且解析路径不同即报错）。
- 未显式指定的内部阶段产物路径，统一由 `paths.output_root` 结合 `runtime/artifacts.py` 的 `PUBLISHED_FILES` 自动推导填充。
