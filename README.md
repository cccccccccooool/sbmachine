# sbmachine

> “玩出又不播100t，if机器还认他爸刘农就好了...”

`sbmachine`（当前版本 **`v3.0.0`**）是一条把「一段 CS2 / CS:GO 比赛录像 + 它对应的 `.dem` 文件」搓成「一段带人声解说的视频」的离线流水线。

上个版本我老实交代过，以当时的水平，它本质上就是个**高级 demo 流水报告生成器**。这次 `v3.0.0` 直接把整套底盘掀了重焊：把爱瞎编的环节换成了铁板一块的规则引擎，把玄学自动切段改成了带浏览器工作台的「人机合流」，把 11 张地图的点位连边、7 张图的 98 套战术和 124 位职业哥的外号一股脑塞进脑子里，顺手还把那堆动不动把 `git clone` 变成宽带测速的 `models/` 权重和旧版 Docker 打包踢出了源码树。

现在它终于不太像对着记分牌念经的复读机了——虽然离正主那张嘴还差着十万八千里，但至少能自己认出谁在起大狙、谁在摸烟边、谁又在研发了，属于是**把猪头肉勉强炖熟了一半**。

---

## 这套流水线现在怎么干活

整个流程叫「人机合流」，主打一个**脏活累活程序干，拿不准的切片给人点两下鼠标**，免得程序把中场放歌当成 1v5 残局一顿激情狂吼：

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

简单说就是：**Phase 3a 再也不让大模型瞎猜局势了**，谁打死了谁、剩几颗烟、包掉在哪全靠 `.dem` 硬事实加地图/战术词典算死；大模型只负责一件事——把冷冰冰的战报说出人话、顺带讲两句俏皮话。

---

## v3.0.0 到底重焊了啥

- **Web 控制台上线（`workbench/`）**：不用再对着黑框终端盲改 YAML 了，浏览器里直接改配置、跑 Pass 1、人工选段对轴、点一键 Pass 2、盯实时日志。
- **确定性事实流 + 内置知识库（`database/`）**：自带 11 张地图的分层点位与实测连边字典、7 张图共 98 条常见战术规则、124 名职业选手的中文外号表（再也不会满嘴生硬念英文 ID）。
- **在线视觉看图（可选）**：开了之后 Phase 3a 会抽帧问云端多模态模型画面里谁在架枪、谁在捏雷，专治「demo 里没写出来但画面很有戏」的尴尬；关了也不影响主链跑通，一分图钱都不多花。
- **写稿拆分与成稿补洞**：支持 `entertainment`（整活嘴臭向）和 `standard`（正经解说向）两套风味，写完自带 `draft_revision` 扫静音空档，尽量不让解说半局不吭声。
- **源码瘦身、`models/` 剥离至 Release**：主仓库不再硬塞十几 MB 起步的 `.pt`/`.onnx` 权重和早就被淘汰的旧版 Docker 编排，拉代码秒完。

---

## 快速开干

### 1. 准备环境

- Python 3.10+
- `ffmpeg` 与 `ffprobe`（装进系统 `PATH`，或在配置里填路径；Phase 4 出片必备）
- 一个能调通的 **OpenAI 兼容云端 LLM API**（纯云端跑 Phase 3 文本阶段不需要本地大显存；如果开了在线视觉，模型需支持图片输入）
- Phase 4 配音需要另装 **GPT-SoVITS**（推荐官方一键整合包，把 `api_v2.py` 跑起来即可，本仓默认连 `127.0.0.1:19880`）

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

> 关于 `.dem` 解析器：`tools/demo/parse_demo_go/` 下已经顺手放好了编译完的 CS2 解析器（Linux / Windows）。如果你要解老 CS:GO demo，或者想自己重新编，去对应目录跑 `build.sh` / `build.bat` 即可（需要 Go 环境）。

### 2. 下载剥离出去的模型权重（Release）

从 `v3.0.0` 开始，`models/` 目录已从代码仓剥离，请到本仓库的 **GitHub Releases** 页面下载对应权重包，解压放到项目根目录下的 `models/`（也可以放别处，去 `config/pipeline.yaml` 或 Web 工作台把路径指过去就行）：

| 权重文件 | 默认放哪 | 干嘛用的 |
|---|---|---|
| 帧分类切片权重 | `models/frame_type_classifier.pt` | Phase 0b 识别实况画面 / 回放 / 暂停 |
| HUD 目标检测 YOLO 权重 | `models/yolo/best3.pt` | Phase 2 抓 HUD 倒计时、C4 与视角选手名 |
| GPT-SoVITS 音色权重与参考音频 | `models/gpt_sovits/` 与 `data/audio/` | Phase 4a 语音合成（路径在 `audio_service/gpt_sovits_runtime.yaml` 里配） |

### 3. 填好 `.env`

把 `.env.example` 复制一份改名 `.env`，里面就三个字段，没那么多弯弯绕：

```env
base_url=https://你的OpenAI兼容接口/v1
key=你的API_KEY
model=你要用的模型名
```

整条 Phase 3（在线视觉、写稿与修订、选版编辑）全线共用这三项。

### 4. 改配置（换场次只改四行）

主配置收口成唯一一份 `config/pipeline.yaml`。日常换一场新比赛，基本只要改 `paths:` 下面四行：

```yaml
paths:
  demo: data/match.dem          # 本场 .dem 路径
  video: data/match.mp4         # 本场原始录像路径
  map_name: Dust2               # 地图名（Dust2 / Mirage / Inferno / Ancient / Anubis / Nuke 等）
  output_root: output/match     # 产物唯一根目录，其余中间文件全自动推导
```

如果你用 GPT-SoVITS 配音，再去 `audio_service/gpt_sovits_runtime.yaml` 把模型权重、参考音频路径和端口核对一下（`config/pipeline.yaml` 里的 `runtime.services.sovits.start` 可选填成你本机拉起 `api_v2.py` 的命令，不放心自动托管就把 `runtime.manage_services` 改成 `false`，自己开个窗口挂后台最省心）。

### 5. 启动

**推荐：开 Web 工作台（人机合流一条龙）**

```bash
python workbench/server.py
```

默认监听 `http://127.0.0.1:8765`。打开浏览器之后：
1. 在配置页选好录像、demo、地图和输出目录；
2. 跑一次 **Pass 1**（自动解 demo + 扫录像粗切片）；
3. 进人工选段页把每回合边界点顺眼、保存；
4. 点 **Pass 2**，泡杯茶等它把对轴、事实流、写稿、配音和混流成片全部干完。

**或者：直接命令行跑（老派选手专用）**

```bash
python run.py                                  # 按 config/pipeline.yaml 里开的阶段跑
python run.py --config config/pipeline.yaml    # 指定配置文件
python run.py --dry-run                        # 只做预检，不调任何模型不花一分钱
python run.py --debug                          # 调试模式，保留全量诊断与暂存文件
python run.py --turbo                          # 关掉 CPU/内存节流护栏，风扇拉满全速跑
```

---

## 目录长啥样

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

## 丑话说在前头（已知毛病）

毕竟不是大厂百人团队，纯靠下班熬夜硬搓出来的项目，难免有我本机没撞上、你一跑就炸的神奇问题，撞见了欢迎带日志提 issue，有空就修：

1. **录像帧率与剪辑源**：录屏建议老老实实 30 / 60 fps 恒定帧率，带花活转场或疯狂跳切回放的录像，Phase 2 自动对轴可能会短暂发呆，所以强烈建议走 Web 工作台人工看一眼选段。
2. **自动托管本地服务**：`runtime.manage_services` 拉起 GPT-SoVITS 在不同系统/虚拟环境下偶发抽风，最稳的姿势还是自己开个终端把 `api_v2.py` 挂着，再把托管关掉。
3. **口播与整活稳定性**：大模型本质上还是在抽卡，娱乐风开大了偶尔会自己加戏，实在受不了可以去 `config/pipeline.yaml` 把 `semantic.style_flavor` 切回 `standard`，或者调低 `style_temperature`。
4. **模型权重别忘下**：clone 完直接跑 Phase 0b / Phase 2 报错说找不到 `.pt`，八成是忘了去 Release 下 `models/`。

---

## 后记

本来最初只是突发奇想，想复刻一下玩宝宝那种「一会儿专业复盘、一会儿突然破防、顺带还能甩两句成语」的解说味儿。结果一头扎进去硬生生搓了好几个月，代码拆了又合、字典补了又改、连战术书和外号表都一点点扒了出来——只能说这口猪头肉是真香，也是真费牙口。

仓库还是沿用老规矩：平时在 cnb 镜像站折腾开发和训练，GitHub 这边只整理干净的调用发布端，所以 commit 记录看起来像突然瞬移了一个大版本，别慌，确实是攒了一大波直接端上桌的。

至于这次的 `v3.0.0`：主体框架算是立稳了，后续模型权重全放 Release，代码库轻装上阵，有新点子或者有空再慢慢磨。喜欢的话欢迎点个 Star，或者提 PR / issue 一起把这个电子嘴替再养胖点。

---

## 致谢与许可声明

第三方组件与许可证说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，特别感谢以下开源项目：

- [demoinfocs-golang](https://github.com/markus-wa/demoinfocs-golang) —— CS2 / CS:GO demo 解析能力构建于此（MIT License）
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) —— 语音合成能力构建于此（MIT License）
- [FFmpeg](https://ffmpeg.org) —— 视频切片与音画混流能力构建于此
