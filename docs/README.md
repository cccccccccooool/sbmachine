# 项目维护文档索引

维护文档只回答三件事：**项目是什么、怎么跑、为什么这么设计**。目标读者是接任者与维护者。只写当前有效状态；历史沿革、过时实验数字、一次性排障过程记录和已作废方案不进文档。

**项目是什么**：一条人机合流的离线 CS2 比赛视频解说生成管线。输入比赛录像加同场 `.dem`，输出配好中文解说的逐回合视频（或纯音频）。DEM 是唯一硬事实源；画面与视觉模型只负责定位、读数与镜头动作补充，不裁定硬事实。

全链分三个阶段：

1. **机械运转（P0–P2）**：DEM 解析 + 帧分类打标 → 粗切片 → 人工选段 → 自动对轴。这一段只处理文件、读数与时间轴映射，不生成解说文本。
2. **LLM 剧本编写（P3a–P3c）**：确定性事实流（可选叠加在线视觉）→ 整回合写稿（可选定向修订）→ 选版编辑与局部时间修复（零音频合成）。
3. **TTS 合成与混流（P4a–P4b）**：授权内选版与 GPT-SoVITS 实测合成排程 → 严格解码切片与音画混流出片。

**双入口分工**：
- **一体化 Web 控制台（推荐正式入口）**：`workbench/server.py` 提供配置编辑（`/config`）、Pass 1 启动、粗切视频预览/拆分/合并/改局号/提交选段清单、Pass 2~P4 续跑与 SSE 实时进度。
- **命令行总编排入口**：`run.py` 直接调用 `sbmachine/run_all.py` 的 `run_all()`，支持 `--dry-run`、`--turbo`、`--debug` 与 Rich 终端界面。
- **自动线（封存实验功能）**：不做人工选择、全自动认段的路径（`sbmachine/perception/auto_line/`）已封存，不供数、不修复、不作为正式口径；正式口径统一走人机合流线。

---

## 从哪里开始

| 你想了解 | 阅读入口 |
|---|---|
| 产品介绍、前置准备与快速上手 | [项目 README](../README.md) |
| 整体架构、三阶段编排、各域设计与事务模型 | [架构说明](architecture.md) |
| 配置参考、`.env`、运行目录事务、服务托管与排障 | [运行与排障](operations.md) |
| 预处理、粗切片与自动对轴模块说明 | [自动对轴模块说明](modules/perception.md) |
| 新人阅读顺序、分层排查链路与数据资产规范 | [阅读与排查指引](order.md) |
| 写代码前必读的工程规范 | [工程风格铁则](engineering_style.md) |
| 开发者包与模块地图 | [sbmachine/README.md](../sbmachine/README.md) |
| Web 控制台与配置页操作 | [workbench/README.md](../workbench/README.md) / [workbench/CONFIG.md](../workbench/CONFIG.md) |
| 人机合流线 Pass 1 / Pass 2 交接说明 | [config/workbench/README.md](../config/workbench/README.md) |

**唯一主配置**：[config/pipeline.yaml](../config/pipeline.yaml) 集中管理阶段开关、输入输出路径、服务托管、LLM 超时、P3 统一并发与解说策略、YOLO/HUD、帧分类切片器与 P4 混流参数；除输入与 `paths.output_root` 外，其余内部产物路径由 `core/config_loader.py` 自动推导。Web 控制台的中文展示、枚举选项与首屏常用项由 [workbench/config_schema.py](../workbench/config_schema.py) 统一维护（配置字段变更时须同步更新 YAML 注释与该配置表）。TTS 运行时权重与参考音频另见 [audio_service/gpt_sovits_runtime.yaml](../audio_service/gpt_sovits_runtime.yaml)。

---

## 按阶段查阅

| 阶段 / 环节 | 文档位置 | 主要代码入口 |
|---|---|---|
| 预处理 · DEM 解析 | [自动对轴模块说明](modules/perception.md) | [demo/jobs.py](../sbmachine/demo/jobs.py)、[tools/demo/parse_demo.py](../tools/demo/parse_demo.py)、[tools/demo/demo_manifest.py](../tools/demo/demo_manifest.py)、[demo/dem_events.py](../sbmachine/demo/dem_events.py) |
| 预处理 · 视频帧分类 | [自动对轴模块说明](modules/perception.md) | [tools/slicing/run_frame_type_slicer.py](../tools/slicing/run_frame_type_slicer.py)、[vision_service/frame_type_model.py](../vision_service/frame_type_model.py) |
| 预处理 · 粗切片 | [自动对轴模块说明](modules/perception.md) | [demo/preprocessing.py](../sbmachine/demo/preprocessing.py)（`run_preprocess_slice`）、[demo/query.py](../sbmachine/demo/query.py)（`DemoQuery`） |
| 人工选段与控制台 | [工作台说明](../workbench/README.md) / [架构 §6](architecture.md#6-web-控制台架构) | [workbench/server.py](../workbench/server.py)、[workbench/model.py](../workbench/model.py)、[workbench/pipeline_runner.py](../workbench/pipeline_runner.py)、[workbench/config_editor.py](../workbench/config_editor.py)、[workbench/config_schema.py](../workbench/config_schema.py) |
| 自动对轴（P2） | [自动对轴模块说明](modules/perception.md) | [perception/runner.py](../sbmachine/perception/runner.py)（`run_phase2`）、子进程入口 [phase_yolo.py](../sbmachine/phase_yolo.py)、[perception/p2_selection.py](../sbmachine/perception/p2_selection.py)、[perception/manual_alignment.py](../sbmachine/perception/manual_alignment.py)、[perception/observation_sampling.py](../sbmachine/perception/observation_sampling.py)、[perception/clock.py](../sbmachine/perception/clock.py)、[perception/assembly.py](../sbmachine/perception/assembly.py)、[perception/p2_handoff.py](../sbmachine/perception/p2_handoff.py)、[perception/p2_exit.py](../sbmachine/perception/p2_exit.py) |
| 确定性事实流（P3a） | [架构 §4.1](architecture.md#41-确定性事实流p3acommentaryfacts) | [facts/rule_facts.py](../sbmachine/commentary/facts/rule_facts.py)（`run_phase3a_rule_facts`）、[facts/round_facts.py](../sbmachine/commentary/facts/round_facts.py)、[facts/event_budget.py](../sbmachine/commentary/facts/event_budget.py)、[facts/engagement_delta.py](../sbmachine/commentary/facts/engagement_delta.py)、[facts/visual_desc.py](../sbmachine/commentary/facts/visual_desc.py)、`spatial_*` / `tactic_*` / `process_*` / `narrative_facts.py` |
| 剧本编写与定向修订（P3b） | [架构 §4.2](architecture.md#42-剧本编写与定向修订p3bcommentarystyle) | [style/style.py](../sbmachine/commentary/style/style.py)（`run_phase3b_direct`）、[style/round_facts.py](../sbmachine/commentary/style/round_facts.py)、[style/cloud_prompts.py](../sbmachine/commentary/style/cloud_prompts.py)、[style/density.py](../sbmachine/commentary/style/density.py)、[style/draft_revision.py](../sbmachine/commentary/style/draft_revision.py)；子进程入口 [phase_semantic.py](../sbmachine/phase_semantic.py)（P3a→P3b 同进程）与独立修订入口 [phase3b_revise_cli.py](../sbmachine/phase3b_revise_cli.py) |
| 选版编辑（P3c） | [架构 §4.3](architecture.md#43-选版编辑与局部修复p3ccommentaryediting) | [editing/llmc.py](../sbmachine/commentary/editing/llmc.py)（`run_phase3c`）、[editing/passthrough.py](../sbmachine/commentary/editing/passthrough.py)、[editing/match_editor.py](../sbmachine/commentary/editing/match_editor.py)、[editing/round_editor.py](../sbmachine/commentary/editing/round_editor.py)、[editing/local_rearrange.py](../sbmachine/commentary/editing/local_rearrange.py)、[editing/options_contract.py](../sbmachine/commentary/editing/options_contract.py)、[editing/legal_coverage.py](../sbmachine/commentary/editing/legal_coverage.py)、[editing/speech_measure.py](../sbmachine/commentary/editing/speech_measure.py)；独立入口 [phase3c_cli.py](../sbmachine/phase3c_cli.py) |
| TTS 合成与排程（P4a） | [架构 §5.1](architecture.md#51-tts-合成与联合排程p4amediasynthesizepy) | [media/synthesize.py](../sbmachine/media/synthesize.py)（`synthesize_content_options`）、[audio_service/gpt_sovits_client.py](../audio_service/gpt_sovits_client.py)、[audio_service/emotion.py](../audio_service/emotion.py) |
| 混流出片（P4b） | [架构 §5.2](architecture.md#52-严格切片与混流出片p4bmediamuxpy--mediapy) | [media/mux.py](../sbmachine/media/mux.py)（`mux_rounds`）、[media/media.py](../sbmachine/media/media.py)、[media/probe.py](../sbmachine/media/probe.py)、[media/clock.py](../sbmachine/media/clock.py)、[media/av.py](../sbmachine/media/av.py)、[media/operations.py](../sbmachine/media/operations.py) |
| 云调用层 `inference/` | [架构 §7](architecture.md#7-云端调用层inference) | [inference/protocol.py](../sbmachine/inference/protocol.py)、[inference/adapter.py](../sbmachine/inference/adapter.py)、[inference/cache.py](../sbmachine/inference/cache.py)、[inference/memory.py](../sbmachine/inference/memory.py)、[inference/shim.py](../sbmachine/inference/shim.py)、[inference/llma.py](../sbmachine/inference/llma.py)、[inference/llmb.py](../sbmachine/inference/llmb.py) |
| 总编排、事务与托管 `pipeline/` + `runtime/` | [架构 §8–§11](architecture.md#8-领域分包与依赖方向) | [run_all.py](../sbmachine/run_all.py)、[pipeline/context.py](../sbmachine/pipeline/context.py)、[pipeline/preflight.py](../sbmachine/pipeline/preflight.py)、[pipeline/stage_contracts.py](../sbmachine/pipeline/stage_contracts.py)、[pipeline/display.py](../sbmachine/pipeline/display.py)、[pipeline/progress_state.py](../sbmachine/pipeline/progress_state.py)、[runtime/artifacts.py](../sbmachine/runtime/artifacts.py)、[runtime/services.py](../sbmachine/runtime/services.py)、[runtime/services_compose.py](../sbmachine/runtime/services_compose.py)、[runtime/events.py](../sbmachine/runtime/events.py) |

**分诊定位口诀**：回合号错或整体偏轴查预处理与自动对轴；事实缺漏或空间/战术条目异常查 P3a；台词风格、表达意图与空档补写查 P3b；正文排序、冲突重排与权限查 P3c；实测时长、倍速、槽位与音画混流查 P4a/P4b。

---

## 三条硬口径

1. **交接合同**：机械运转四步之间严格通过单一交接文件衔接，下游只读上游交付的那一份文件：
   ```text
   预处理 ──── sbmachine/p0_segments.json         帧分类平滑后的粗切边界
   粗切片 ──── sbmachine/p1_rough_segments.json   粗切片段清单与源视频路径
   人工选择 ── <场次>.p2-selection.json            勾选、顺序、局号、合并与拆分
   自动对轴 ── sbmachine/p2_handoff.json          每段的读数与对齐结论（清单线正式交接产物）
   ```
   清单模式下局号以人工提交为准，上游粗片自带局号不参与编排，比分识别关闭。

2. **识别与模型口径**：文字识别固定使用 PP-OCRv6 small（权重与词典均显式配置路径，构造后禁止中途切换，缺文件 fail-closed）；HUD 检测在工作台合流线使用 `best3` 权重并走计时框直读；更换检测模型或词表时必须对类名过滤路由做全量审计。

3. **兜底与减法口径**：减法只在第一阶段（自动对轴）出口执行一次——无法建立可信映射的区间撤出主线并原位标为不确定，不猜测硬凑；补位只给段到 DEM 的映射与原始 DEM 数据，不解读、不删除。

---

## 合同与机制速查

| 产物 / 机制 | 现行版本或配置键 | 核心要点 |
|---|---|---|
| 回合事实流（P3a） | `p2_round_facts_v2` | 确定性构建；六字段事实投影 + 逐局 `rule_basis` 登记；可选叠加 `engagement` 与 `visual_desc` |
| 剧本编写请求（P3b） | `cloud_round_script_request_v6` / `v7` | `v6` 为 `standard` 赛事风，`v7` 为 `entertainment` 娱乐风；整回合事实直达，支持 `requires_candidate_ids` 承接 |
| 剧本草稿包（P3b） | `llmb_draft_package_v5` | 事实快照 + 验收候选 + 遗漏账本 + `gate_notes`；可选后置 `draft_revision` 空档补写 |
| 表达意图 | `expression` 四词 | `从容叙述` / `克制调侃` → `平述`；`紧张推进` → `激动`；`爆发赞叹` → `惊叹`。写稿声明，选版透传，程序仅做确定性映射与漏填兜底 |
| 选版编辑请求（P3c） | `off` / `match` (`llmc_match_patch_request_v2`) / `round` (`llmc_round_options_request_v3`) | 默认 `editor: "off"` 程序组包；`match` 做整场稀疏一致性补丁；`local_r` 按预计口播秒数修局部时间冲突 |
| 内容选项包（P3c） | `commentary_content_options_v1` | 封存正文、来源、顺序、依赖与显式权限，附 `legal_coverage` 稿层覆盖账；零 TTS 合成 |
| 渲染包（P4a） | `commentary_render_package_v5`（兼容 `v3`/`v4`） | 选择账本、实测 WAV 资产与最终槽位绑定；单局失败不撤销好回合的已提交 checkpoint |
| 并发总闸 | `semantic.p3_concurrency` | P3a 在线视觉、P3b 写稿与修订、P3c 选版及云端 API 全局信号量共享同一并发上限（1–32） |
| 交付校验原则 | 结构可消费校验 | 预检只验结构、时间基、回合标识与可消费字段，不做全线内容摘要/溯源哈希比对；P3 不因 LLM 生成质量直接报错退出 |
| 交付状态三维度 | 分开核算 | 阶段可消费性、模型状态、整批完整性（`run_manifest.json` 的 `status`/`publishable`）互不替代 |

运行行为始终以源码与当前生效配置为准；文档与实现存在偏差时，以上表所列代码入口核对并同步回改文档。

---

## 其他参考材料

| 材料 | 位置 |
|---|---|
| 自动对轴语义 JSON 结构样例 | [rounds_with_yolo_semantic.json](rounds_with_yolo_semantic.json) |
| 地图模板、战术书与选手外号数据规范 | [阅读与排查指引](order.md) |
