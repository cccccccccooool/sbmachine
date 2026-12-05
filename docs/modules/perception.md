# 预处理、粗切片与自动对轴（`demo/` + `perception/`）

> 本文说明机械运转阶段（P0–P2）的分工、模型口径、核心模块与交接产物。具体运行行为以源码为准。

## 1. 阶段分工与交接

机械运转段负责将「比赛录像 + 同场 `.dem`」转换为带精确时间轴映射的回合读数。各步骤间只通过单一交接文件传递：

| 步骤 | 代码入口 | 输出交接产物 |
|---|---|---|
| 预处理 · DEM 解析 | `tools/demo/parse_demo.py`（经 `sbmachine/demo/jobs.py` 编排） | `<root>/demo/` 投影目录与 `demo_manifest.json`（回合边界、tick rate、选手名册与事件） |
| 预处理 · 视频帧分类 | `tools/slicing/run_frame_type_slicer.py` + `vision_service/frame_type_model.py` | `<root>/sbmachine/p0_segments.json`：平滑后的连续实况粗切边界 |
| 粗切片 | `sbmachine/demo/preprocessing.py`（`run_preprocess_slice`） | `<root>/sbmachine/p1_rough_segments.json`：粗切片段清单与源视频路径 |
| 人工选段 | Web 控制台 `workbench/` | `output/workbench/<场次>.p2-selection.json`：勾选、顺序、局号、合并与拆分 |
| 自动对轴（P2） | `sbmachine/perception/runner.py`（`run_phase2`，单环境托管走子进程 `sbmachine/phase_yolo.py`） | `<root>/sbmachine/p2_handoff.json`：每段读数、时钟映射与对齐结论 |

- **DEM 双版本解析**：`tools/demo/parse_demo.py` 按 `.dem` 文件头魔数自动分派 Go 解析器——CS2（`PBDEMS2`）走 `tools/demo/parse_demo_go/`，CS:GO（`HL2DEMO`）走 `tools/demo/parse_demo_go_v3/`；解析后由 `sbmachine/demo/dem_events.py` 修复异常局号，再由 `tools/demo/demo_manifest.py` 原子写入校验清单。
- **人机合流口径**：清单模式下，局号完全以操作员提交的 `.p2-selection.json` 为准，粗切片自带局号不参与编排，比分 OCR 关闭。正式下游交接产物为 `p2_handoff.json`；接口证据与出口诊断默认不落盘，仅在 `--debug` 时写入 `<root>/debug/<run_id>/diagnostics/p2/`。
- **自动线（封存区）**：`sbmachine/perception/auto_line/` 仅在未启用人工选段清单时由 `runner.py` 惰性分发，属于已封存的实验路径，不作为正式交付口径。

---

## 2. 识别与模型口径

- **文字识别（OCR）**：固定使用 PP-OCRv6 small（经 `ocr_engine.py` 隔离 `rapidocr` 接口），权重（`yolo.ocr_rec_model_path`）与词典（`yolo.ocr_rec_keys_path`）均需显式指定；引擎按给定权重构造后禁止中途切换，缺文件 fail-closed。
- **HUD 目标检测（YOLO）**：工作台合流线使用 `best3` 权重，采用计时框直读；`detection.py` 仅负责检测并路由区域坐标（`vision_service/region_crops.py`），不解释数值。
- **词表变更规则**：更换检测权重或类别词表时，必须对 `detection.py` 与 `ocr_core.py` 的类名过滤做全量审计，防止类别更名导致静默漏检。

---

## 3. 核心模块职责

| 模块 | 职责 |
|---|---|
| `sbmachine/demo/jobs.py` | 上游子进程封装（DEM 解析、视频帧分类调用） |
| `sbmachine/demo/dem_events.py` | 归位 DEM 事件中缺失、0 或越界的异常局号 |
| `sbmachine/demo/preprocessing.py` | 消费 `p0_segments.json` 生成 `p1_rough_segments.json` 与内存回合结构 |
| `sbmachine/demo/playback.py` | 依据同场 handoff 粗段边界冻结连续播放尾界（不扩大事实范围） |
| `sbmachine/demo/query.py` | `DemoQuery` 只读查询层：按真实局号与 tick 读取玩家状态、击杀、道具与炸弹事件 |
| `sbmachine/perception/runner.py` | `run_phase2` 总控：校验人工清单、按片组织观测与对齐、统一投影与导出 |
| `sbmachine/perception/p2_selection.py` | 人工选段清单输入层：严格核验源视频一致性及局号合法性 |
| `sbmachine/perception/manual_alignment.py` | 清单模式对齐器（`ManualAligner`）：信任人工局号，聚焦时钟与实况区间判定 |
| `sbmachine/perception/segment_alignment.py` | 对齐器共用基底：上下文数据结构、疑点挂起、边界拆段与重放收束 |
| `sbmachine/perception/observation_sampling.py` | `SegmentObserver` 共享观测流：逐秒解码、一次 YOLO、多通道 OCR 调度与内存窗口补读 |
| `sbmachine/perception/observation_primitives.py` | HUD 调用总账、读源引用工厂与按需源帧重取 |
| `sbmachine/perception/observation_timer.py` | Timer 与 Round 文字观测通道 |
| `sbmachine/perception/observation_roster.py` | POV 观战视角与名册观测通道 |
| `sbmachine/perception/ocr_engine.py` | PP-OCR 推理引擎薄适配与初始化防漂移护栏 |
| `sbmachine/perception/ocr_core.py` | OCR 图像增强变体、区域筛选与 POV 裁剪 |
| `sbmachine/perception/hud_ocr.py` | Round/Timer 文本解析、多变体共识合并与短窗稳定 |
| `sbmachine/perception/detection.py` | YOLO HUD 检测与标签路由（只返坐标，不读数值） |
| `sbmachine/perception/clock.py` | `LocalClock` / `ClockBuilder`：基于 DEM 固定 tick rate 做锚点聚簇、锁钟与缺读回填 |
| `sbmachine/perception/roster.py` | 同帧十槽选手名单核验（未读全保持未核验，支持复验） |
| `sbmachine/perception/c4.py` | C4 图标视觉状态滑动窗口防抖 |
| `sbmachine/perception/background.py` | 构建单帧 `when / who / where / events` 背景事实行 |
| `sbmachine/perception/assembly.py` | `FactProjector`：按左闭右开实况区间注入 DEM 事实、区间接边去重与记录组装 |
| `sbmachine/perception/p2_handoff.py` | 装配清单线单文件正式交接产物 `p2_handoff.json` |
| `sbmachine/perception/p2_exit.py` | 出口核查与补位：撤出未对齐区间并补列 DEM 未覆盖空位 |
| `sbmachine/perception/quality.py` / `score_observation.py` / `timeline.py` | 观测质量计数、比分载荷归一化与视觉时间轴辅助 |

---

## 4. 对轴核心逻辑与出口兜底

1. **观测与锁钟**：每段共享逐秒解码与 YOLO 检测；未锁钟前密集读 timer，锁定后稀疏校时；POV 定期复核（默认 5 秒），名单按画面变化触发读取；回放或时间倒退先挂起疑点，再于有限补读预算内定位边界拆段。
2. **固定速率投影**：时钟采用 DEM 元数据固定 tick rate，不做斜率拟合；事件按真实局号与区间覆盖 tick 范围投影，保证相邻区间接边不重复触发。
3. **唯一减法与补位原则**：减法仅在 P2 出口执行一次——无法建立可信映射的区间撤出主线并原位标为不确定，不猜测硬凑；补位仅提供段到 DEM 的映射与原始 DEM 数据，不解读、不删除。

---

## 5. `demo_manifest` 完整性校验

`DemoQuery` 每次加载前调用 `tools/demo/demo_manifest.py` 的 `validate_demo_manifest()`（fail-closed）：逐项核对清单元数据状态、各投影文件 SHA-256 与行数、以及 `tick_rate` 与 `demo_meta.json` 一致性，不通过立即报错中止，避免下游消费残缺 DEM 数据。
