> 本文档面向日常运行与故障排查。实际行为以源码和当前生效配置为准。

# 运行与排障

## 1. 启动入口

### 1.1 一体化 Web 控制台（推荐）

在仓库根目录执行：

```bash
# 默认模式：自动登记 config/pipeline.yaml
python3 -B workbench/server.py

# 显式登记已有粗切运行目录和/或自定义配置
python3 -B workbench/server.py \
  --run match1=output/match1 \
  --config pipeline=config/pipeline.yaml
```

常用启动参数：
- `--run NAME=PATH`：登记已有运行根目录（读取 `<PATH>/sbmachine/p1_rough_segments.json`），可多次传入。
- `--video NAME=PATH`：覆盖对应 `--run` 记录的源视频路径。
- `--config NAME=YAML`：显式登记可编辑、可运行的 YAML 配置文件，可多次传入。
- `--state-dir PATH`：选段草稿与提交清单目录（默认 `output/workbench/`）。
- `--host` / `--port`：监听地址与端口（默认 `127.0.0.1:18765`）。

浏览器访问 `http://127.0.0.1:18765/`（配置页直达 `/config`）。服务默认只监听回环地址，远程部署时通过 SSH 本地端口转发访问：

```bash
ssh -N -L 18765:127.0.0.1:18765 <user>@<host>
```

### 1.2 命令行全流程入口（`run.py`）

```bash
python3 -B run.py                                  # 读取 config/（默认 config/pipeline.yaml）
python3 -B run.py --config config/pipeline.yaml    # 显式指定配置文件或目录
python3 -B run.py --dry-run                        # 仅配置加载与只读预检，零写盘、不调模型
python3 -B run.py --turbo                          # 放开 CPU/内存节流护栏与并行限制
python3 -B run.py --debug                          # 纯文本透传日志，末尾输出 JSON 结果并归档 debug/
```

**退出码语义**：
- `0`：编排执行结束（仍需核对 `run_manifest.json` 确认 `status == "complete"` 且 `publishable == true`）。
- `1`：某业务阶段失败。
- `2`：配置错误或预检失败（`--dry-run` 时按 `config_valid` 返回 `0` 或 `2`）。
- `3`：全局运行锁 `.run.lock` 被其他实例占用。

`--dry-run` 仅执行 `load_config` 与 `preflight_config`，不创建事务目录、不取运行锁、不拉起本地服务；源视频的 VFR/高比特深度等提示写入 `material_warnings`，仅警告不阻断。

### 1.3 单阶段独立复跑入口

上游检查点已就位时，可单独调用各子阶段 CLI（内置 `require_debug_output` 防误覆写正式输出）：

```bash
python3 -B -m sbmachine.phase_yolo         --config config/pipeline.yaml
python3 -B -m sbmachine.phase_semantic     --config config/pipeline.yaml
python3 -B -m sbmachine.phase3b_revise_cli --config config/pipeline.yaml
python3 -B -m sbmachine.phase3c_cli        --config config/pipeline.yaml [--editor off|round|match]
```

---

## 2. 配置文件说明

主配置入口为 `config/pipeline.yaml`。日常换场次只需修改 `paths` 下的 4 个基础项（`demo`、`video`、`map_name`、`output_root`），其余内部中间产物路径均自动推导。

| 配置段 | 说明 |
|---|---|
| `demo` | 赛制规则路径（`competition_rules_path`，默认 `config/rules/mr12-mr3.yaml`）；解析目录默认推导为 `<output_root>/demo` |
| `runtime` | `manage_services`（本地托管开关）、`workbench_line` / `p2_selection_json`（人机合流清单模式）、`perf`（CPU/内存节流护栏）、`services.sovits`（GPT-SoVITS 启动命令与超时） |
| `phases` | 阶段开关：`demo_parse`、`video_marking`、`preprocess_slice`、`phase2_yolo`、`phase3a_semantic`、`phase3b_semantic`、`phase3c_render`、`phase4a_synthesize`、`phase4b_mux` |
| `paths` | 本场输入与输出根：`demo`、`video`、`map_name`、`output_root` |
| `slicer` | Phase 0b 帧分类模型路径、采样间隔、平滑窗、最短实况时长、桥接间隔、设备与 worker 数 |
| `yolo` | Phase 2 HUD 检测模型（合流线推荐 `best3.pt`）、PP-OCRv6 识别权重/词典路径、POV/计时/C4 阈值、采样步长与 `p2_local` 本地联合观测参数 |
| `llm` | 云端 API 传输超时：`timeout_sec`（单次读超时）、`total_timeout_sec`（SSE 硬总时限）、`queue_timeout_sec`（并发排队超时） |
| `semantic` | `p3_concurrency`（P3 统一并发总闸 1–32）、`style_flavor`（`entertainment` / `standard`）、写稿采样参数、`density`、`draft_revision`（成稿定向修订）、`p3a_event_budget`、`p3a_quiet_stretch_fill`、`p3a_engagement_delta_enabled`、在线视觉配置、`phase3c`（`editor` / `local_r` / `arrangement`）、`speech_rate`、`voice_task` |
| `phase4` | `round_tail_padding_sec`（借尾上限）、`clip_mode`（`strict_decode` / `legacy_copy`）、`media_probe`（`ffmpeg_bin` / `ffprobe_bin`）、`clip_video_codec`、音量比例、`make_video`、`tts_config`、`phase4b`（原声人声压制 `none` / `eq` / `eq_ducking` 及 EQ/闪避参数） |

查看合并并补全衍生路径后的最终生效配置：

```bash
python3 -B -c "from sbmachine.common import load_config; import pprint; pprint.pp(load_config('config/'))"
```

TTS 运行时与参考音频另见 `audio_service/gpt_sovits_runtime.yaml`（GPU 推理参数见 `audio_service/tts_infer_gpu.yaml`）。Web 控制台首屏常用项与中文显示元数据由 `workbench/config_schema.py` 维护，后续增删配置键须同步更新 YAML 注释与该文件。

---

## 3. `.env` 与云端 API 调用

P3a 在线视觉、P3b 写稿与修订、P3c 选版统一读取项目根目录 `.env`（模板见 `.env.example`）中的唯一三字段：

```dotenv
base_url=
key=
model=
```

**凭据与调用规则（`sbmachine/inference/protocol.py` / `adapter.py`）**：
- **优先级**：进程环境变量优先于 `.env`，键名同时兼容小写与全大写（`base_url`/`BASE_URL`、`key`/`KEY`、`model`/`MODEL`）。
- **协议安全**：远端端点强制使用 `https://` 且必须提供非空 `key`；仅本机回环地址（`localhost` / `127.0.0.1`）允许 `http://` 与空 `key`。
- **流式与思考块剥离**：统一开启 SSE 流式聚合；自动剥离 `<think>…</think>` 与 `reasoning_content`，只把正文交给下游业务解析。
- **并发与缓存**：并发上限统一由 `semantic.p3_concurrency` 控制；开启云端缓存时仅缓存验收通过的响应（运行期缓存写入本次暂存目录，默认随运行结束回收，`--debug` 时归档）。
- **安全卫生**：严禁提交真实 `.env` 或包含凭据的接口日志。

---

## 4. 人机合流交接文件

所有阶段产物默认相对 `paths.output_root`，工作台选段草稿与提交清单默认在 `output/workbench/`（可用 `--state-dir` 修改）：

| 交接环节 | 文件位置 | 关键说明 |
|---|---|---|
| P0 → P1 | `sbmachine/p0_segments.json` | `tools/slicing/run_frame_type_slicer.py --segments-only` 产出 `{"segments":[{"start_sec","end_sec"}]}` |
| P1 → 工作台 | `sbmachine/p1_rough_segments.json` | 含 `video_path` 与粗片边界；工作台严格依赖该文件，缺失即报错不回退旧格式 |
| 工作台 → P2 | `output/workbench/<场次>.p2-selection.json` | 仅含 `source_video`、`rounds[].round_no`、`rounds[].segments[].start_sec/end_sec`；同目录 `<场次>.draft.json` 供恢复编辑 |
| P2 → P3a | `sbmachine/p2_handoff.json` | `p2_selection.py` 严格核验源视频路径一致且人工局号全部落在本场 DEM 回合集合内，失败直接中止不静默修改 |

人机合流线上，`runtime.workbench_line: true` 且启用 `phase2_yolo` 时，缺失 `runtime.p2_selection_json` 会在预检阶段直接失败，不会静默退回封存的自动线。

---

## 5. 运行目录与事务行为

```text
<paths.output_root>/
├── .run.lock                 # 全局非阻塞锁；重复启动直接返回 exit_code=3
├── .cache/                   # 内容寻址加速缓存（tts/、clips/），非交付依赖
├── .staging/<run_id>/        # 本次暂存 publish/、diagnostics/、cache/ 与有效配置
├── demo/                     # 已提交的 DEM 解析产物与 demo_manifest.json
├── sbmachine/                # 已提交的阶段产物、p4a_tts_assets/、rounds/ 与 run_manifest.json
├── error/<run_id>/           # 失败默认仅保留 failure.json
└── debug/<run_id>/           # 仅 --debug 归档完整工作树、缓存与诊断
```

- **Checkpoint 复用与失效**：阶段通过契约校验后原子提升至正式目录，后续失败不撤销已提交阶段；重跑时从最靠前的启用阶段起级联失效其自身及下游暂存工件。
- **音频与画布回收**：P4a checkpoint 仅保留渲染包引用的正式音频至 `p4a_tts_assets/`，未引用文件自动移出；P4b 视频混流成功后默认删除中间画布 WAV，失败时保留以便排查。
- **清理错误不倒退交付**：收尾清理暂存目录失败会记录到 `cleanup_errors` 与日志，但不会将已提升成功的交付改判失败。

---

## 6. 本地服务与 TTS 端点

- **GPT-SoVITS 端点解析**：`ServiceManager` 健康检查与 `audio_service/gpt_sovits_client.py` 共用 `sovits_api_url`（读取 `phase4.tts_config` 中的 `api.host`/`api.port`，环境变量 `GPT_SOVITS_API_HOST` / `GPT_SOVITS_API_PORT` 可覆盖），探测路径为 `/openapi.json`。
- **端口一致性**：`config/pipeline.yaml` 中 `runtime.services.sovits.start` 的 `-p` 端口必须与 `audio_service/gpt_sovits_runtime.yaml` 的 `api.port` 保持一致。
- **自有进程回收**：托管服务按所有权停止，不会误杀用户手动预先启动的服务进程；默认静默输出，`--debug` 时才落服务日志。

---

## 7. 常见故障与对位排查

按交接链路自上而下排查（完整顺序见 [order.md](order.md)）：

1. **启动报 `ConfigError`**：检查 `config/` 顶层是否存在多余冲突 YAML，或 `paths.demo_output_dir` 与 `demo.parsed_dir` 不一致。
2. **DEM 解析失败**：确认 `.dem` 文件头为 CS2（`PBDEMS2`）或 CS:GO（`HL2DEMO`），检查 `tools/demo/parse_demo_go/` 二进制可执行权限，或用 `--build` 重新编译。
3. **帧分类打标失败**：确认 `slicer.model` 权重存在且环境已安装 `torch` / `torchvision` / `cv2`。
4. **解说对应到另一局**：核查 `p2_handoff.json` 中该段的 `demo_round_hint`、`source_reason` 与 `rounds[].segments`，并确认提交清单里的 `round_no` 是否填错；需详细接口证据时加 `--debug` 查看 `debug/<run_id>/diagnostics/p2/`。
5. **整局时间轴偏移**：检查 `p2_handoff.json` 的 `offset_tick`、timer 读数置信度与是否存在未拆分剪辑断点；确认 `yolo.yolo.model_path` 使用与合流线匹配的 `best3.pt` 且 PP-OCR 权重/词典路径正确。
6. **云端写稿/选版超时或鉴权失败**：核对根目录 `.env` 的 `base_url`（远端必须 HTTPS）、`key`、`model`，适当调整 `llm.total_timeout_sec` 或降低 `semantic.p3_concurrency`。
7. **事件开口提前或台词被截断**：分别排查 P3c `commentary_content_options.json` 的 `release` / 依赖顺序 / `coverage_account`，以及 P4a `commentary_render_package.json` 中 `render_units` 的实测时长、倍速系数与实际起播槽位；确认 GPT-SoVITS 端口与参考音频路径可读。
8. **成片音画异常或人声过吵**：核对 `phase4.media_probe` 的 FFmpeg/FFprobe 可执行路径、源视频是否 VFR（查看 `material_warnings`），以及 `phase4.commentary_volume`、`phase4.game_audio_volume` 和 `phase4.phase4b.vocal_suppression` 配置。
