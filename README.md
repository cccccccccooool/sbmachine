# sbmachine

> “玩出又不播100t，if机器还认他爸刘农就好了...”

sbmachine 是一个把「一段 CS2 录像 + 它对应的 demo」变成「一段带解说的视频」的离线流水线。虽然以目前阶段的质量来看，它更像一个 **demo 流水报告生成器**。


## 工作流

```text
输入: 比赛录像(.mp4) + 对应 demo(.dem，CS2 / CS:GO 都认)
  │
  ├─ [Pass 1 · 粗切准备]
  │   ├─ Phase 0a  Go 解析器啃 .dem，吐出回合边界与逐帧硬事实
  │   ├─ Phase 0b  帧分类模型扫录像，分清哪段是正赛、哪段是回放/暂停
  │   └─ Phase 1   生成粗切片清单 (p1_rough_segments.json)
  │
  ├─ [人工瞄一眼 · Web 工作台]
  │   └─ 浏览器打开工作台，对着画面把不靠谱的片段拖齐、勾好，存盘收工
  │
  └─ [Pass 2 · 全自动出片]
      ├─ Phase 2   YOLO 抓 HUD + OCR 读倒计时和视角，把视频秒和 demo tick 锁死
      ├─ Phase 3a  纯规则拼装确定性事实流（点位/连边/战术/经济/交火差量，可选开 VLM 看图）
      ├─ Phase 3b  云端 LLM 按回合写稿（娱乐整活风 / 标准赛事风）+ 空档定向补写
      ├─ Phase 3c  选版编排 + 局部撞车修复（零合成，只算账不花 TTS 钱）
      ├─ Phase 4a  调 GPT-SoVITS 实测配音，按真音频长度排播
      └─ Phase 4b  FFmpeg 切片、压原声、混流，吐出逐回合 MP4 成片

输出: <paths.output_root>/demo/ 与 <paths.output_root>/sbmachine/（各阶段 JSON + 逐局 WAV/MP4）
```

## 快速开始

### 1. 准备环境

- Python 3.10+
- `ffmpeg` 与 `ffprobe`（装进系统 `PATH`，或在配置里填路径；Phase 4 出片必备）
- 一个能调通的 **OpenAI 兼容云端 LLM API**（纯云端跑 Phase 3 文本阶段不需要本地大显存；如果开了在线视觉，模型需支持图片输入）
- Phase 4 配音需要另装 **GPT-SoVITS**（推荐官方一键整合包，把 `api_v2.py` 跑起来即可，本仓默认连 `127.0.0.1:19880`）

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

### 2. 下载模型权重（Release）

| 权重文件 | 默认放哪 | 干嘛用的 |
|---|---|---|
| 帧分类切片权重 | `models/frame_type_classifier.pt` | Phase 0b 识别游戏与非游戏画面 |
| HUD 目标检测 YOLO 权重 | `models/yolo/best3.pt` | Phase 2 抓 HUD 数据 |
| GPT-SoVITS 音色权重与参考音频 | `models/gpt_sovits/` 与 `data/audio/` | Phase 4a 语音合成（路径在 `audio_service/gpt_sovits_runtime.yaml` 里配） |


### 3. 改配置

主配置收口成唯一一份 `config/pipeline.yaml`。日常换一场新比赛，基本只要改 `paths:` 下面四行：

```yaml
paths:
  demo: data/match.dem          # 本场 .dem 路径
  video: data/match.mp4         # 本场原始录像路径
  map_name: Dust2               # 地图名
  output_root: output/match     # 产物唯一根目录，其余中间文件全自动推导
```

### 4. 启动

**开 Web 工作台人工标记对应回合数**

```bash
python workbench/server.py
```

默认监听 `http://127.0.0.1:8765`。打开浏览器之后：
1. 在配置页选好录像、demo、地图和输出目录；
2. 跑一次 **Pass 1**（自动解 demo + 扫录像粗切片）；
3. 进人工选段页把每回合标记好；
4. 点 **Pass 2**，即可自动运行。

**当前版本也留下了原先的管线，但是受限于本人技术力无法保证其能正常运行，放在此当作实验性功能，今后也未必会尝试维护**

```bash
python run.py                                  # 按 config/pipeline.yaml 里开的阶段跑
```

---

## 目录

```text
run.py                # 命令行总入口
workbench/            # Web 控制台（人机合流选段、可视化改配置、实时日志）
config/               # 唯一主配置 pipeline.yaml + 赛制规则 config/rules/
sbmachine/            # 核心流水线（demo / perception / commentary / inference / media / pipeline / runtime）
core/                 # 配置与提示词加载器
Prompt/               # 两套风格系统提示词、人设口吻、CS 规则与情绪档位 JSON
database/             # 11 图点位连边字典、7 图 98 条战术书、124 人选手外号表
audio_service/        # GPT-SoVITS 客户端与运行时配置
vision_service/       # 帧分类模型与 HUD 裁剪辅助
tools/                # demo Go 解析器（CS2 + CS:GO）与视频粗切片工具
tests/                # 轻量冒烟与契约校验
docs/                 # 维护者文档索引（架构、运维、感知层细节与排障顺序）
```

想钻进代码里改逻辑或者排障，直接从 [`docs/README.md`](docs/README.md) 顺着往下看，比硬啃源码快得多；Web 控制台的细则见 [`workbench/README.md`](workbench/README.md)。

---

## 贡献

如果喜欢，欢迎各位大佬提 PR 或 issue。

## 后记
本来就是想复刻下玩宝宝的解说风格的，但是一下子就干了几个月，只能说这口猪头肉太好吃了，可是还是复刻不出来玩宝宝的节奏，太可惜了😭😭😭

因为使用的cnb当作镜像站，所以顺手也将训练端代码发布在那边，这边只做调用端的发布，显得这边git记录有点少，反正大致就是偶尔进行一次大更新就是了）

估计也暂时告一段落，后续有机会再慢慢优化更新

此外Phase1相关的两个模型以及GPT-SoVITS的相关权重我放在release去，供大家下载自己导入使用吧

---

## 致谢与许可声明

第三方组件与许可证说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，特别感谢以下开源项目：

- [demoinfocs-golang](https://github.com/markus-wa/demoinfocs-golang) —— CS2 / CS:GO demo 解析能力构建于此（MIT License）
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) —— 语音合成能力构建于此（MIT License）
- [FFmpeg](https://ffmpeg.org) —— 视频切片与音画混流能力构建于此
