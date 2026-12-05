# `sbmachine` · 开发者模块地图

`sbmachine/` 是离线解说管线的核心 Python 包。产品介绍见[仓库根 README](../README.md)，维护总索引见 [docs/README.md](../docs/README.md)，架构细节见 [docs/architecture.md](../docs/architecture.md)。

---

## 包结构

| 子包 | 职责 | 主要模块 |
|---|---|---|
| `pipeline/` | 总编排事务、只读预检、阶段合同与终端进度展示 | `context`、`preflight`、`stage_contracts`、`display`、`progress_state` |
| `runtime/` | 产物路径派生、原子 IO、运行锁、资源节流、服务托管与跨进程进度 | `artifacts`、`io`、`locks`、`resources`、`services`、`services_compose`、`events`、`voice_task` |
| `contracts/` | 跨阶段共享对局数据结构 | `match`（`MatchPackage` / `RoundRecord`） |
| `demo/` | DEM 查询、异常局号归局、粗切片预处理、播放尾界与上游任务 | `query`、`dem_events`、`preprocessing`、`playback`、`jobs` |
| `perception/` | YOLO HUD 路由、PP-OCR、共享观测流、局号与时钟对齐、交接导出（含封存子包 `auto_line/`） | `runner`、`p2_selection`、`manual_alignment`、`segment_alignment`、`observation_sampling`、`observation_primitives`、`observation_timer`、`observation_roster`、`ocr_core`、`ocr_engine`、`hud_ocr`、`detection`、`clock`、`roster`、`c4`、`background`、`assembly`、`p2_handoff`、`p2_exit`、`quality`、`score_observation`、`timeline` |
| `commentary/facts/` | 确定性事实流（P3a）：基础事实、空间、战术、过程、叙事、预算与在线视觉 | `rule_facts`、`round_facts`、`bomb_state`、`loadout`、`utility_projection`、`supply_enrichment`、`engagement_delta`、`event_budget`、`spatial_*`、`tactic_*`、`process_*`、`narrative_facts`、`rule_compare`、`visual_desc` |
| `commentary/style/` | 风格写稿（P3b）：提示拼装、整回合写稿、节拍密度、情绪融合与定向修订 | `style`、`round_facts`、`cloud_prompts`、`prompt`、`density`、`emotion_policy`、`view_context`、`draft_revision` |
| `commentary/editing/` | 选版编辑（P3c）：程序组包、整场/逐局编辑、局部时间修复、表达档位与覆盖账 | `llmc`、`passthrough`、`match_editor`、`round_editor`、`local_rearrange`、`local_time_budget`、`expression_contract`、`options_contract`、`legal_coverage`、`speech_measure`、`arrangement` |
| `media/` | 语音合成排程（P4a）与严格切片混流（P4b） | `synthesize`、`mux`、`media`、`av`、`clock`、`probe`、`operations` |
| `inference/` | 云端 OpenAI 兼容协议、适配器、并发护栏、成功缓存与会话记忆 | `protocol`、`adapter`、`shim`、`cache`、`memory`、`llma`、`llmb` |

包根目录保留真实编排与独立 CLI 入口：
- `run_all.py`：全流水线事务总编排（由项目根 `run.py` 与 `workbench/pipeline_runner.py` 调用）
- `phase_yolo.py`：P2 自动对轴子进程入口
- `phase_semantic.py`：P3a + P3b 同进程运行入口
- `phase3b_revise_cli.py`：P3b 成稿定向修订独立入口
- `phase3c_cli.py`：P3c 选版编辑独立入口
- `common.py`：路径解析、JSON 读写、配置加载与规则缓存共用件

---

## 正式数据流（人机合流线）

```text
demo/ + tools/slicing/ ──p0_segments.json──> demo/preprocessing ──p1_rough_segments.json──>
workbench/ ──<场次>.p2-selection.json──> perception/ ──p2_handoff.json──>
commentary/facts/ ──rounds_with_rule_facts.json──>
commentary/style/ ──llmb_draft_package.json──>
commentary/editing/ ──commentary_content_options.json──>
media/synthesize ──commentary_render_package.json + p4a_tts_assets/──>
media/mux ──rounds/round_NNN.mp4（或 .wav）
```

---

## 依赖方向

- 编排骨架与根入口（`run_all.py`、`phase_*.py`）可导入各领域子包与 `common.py`。
- 领域子包仅按上下游数据流或共用件（`common.py`、`runtime/`、`contracts/`）单向导入，禁止反向导入编排骨架。
- 阶段开关、路径与调参集中于 [`../config/pipeline.yaml`](../config/pipeline.yaml)；详细说明见 [docs/architecture.md](../docs/architecture.md) 与 [docs/operations.md](../docs/operations.md)。
