# 一体化 Web 控制台与 P2 选段工作台

在仓库根目录运行。需要 Python 3.10+、FFmpeg 和支持源视频编码的浏览器（推荐 H.264/AAC MP4，亦支持 WebM）。

## 启动方式

```bash
# 默认模式：自动登记 config/pipeline.yaml（与 config/workbench/*.yaml，若存在）
python3 -B workbench/server.py

# 显式登记已有运行目录与自定义配置
python3 -B workbench/server.py \
  --run match1=output/match1 \
  --config pipeline=config/pipeline.yaml
```

浏览器打开 `http://127.0.0.1:18765/`。服务默认只监听回环地址；远程使用时通过 SSH 本地端口转发访问：

```bash
ssh -N -L 18765:127.0.0.1:18765 <user>@<host>
```

### 常用参数

- `--run NAME=PATH`：登记已有粗切运行根目录，读取 `<PATH>/sbmachine/p1_rough_segments.json` 取得原视频路径与粗片边界（`start_sec` / `end_sec`）；缺该交接文件时直接报错，不回落旧格式。
- `--video NAME=PATH`：覆盖对应 `--run` 记录的源视频绝对路径。
- `--config NAME=YAML`：显式登记可在线编辑并直接驱动运行的管线 YAML 文件。
- `--state-dir PATH`：草稿与提交清单持久目录（默认 `output/workbench/`），通过目录 inode 独占锁防止多实例并发覆盖。
- `--host` / `--port`：服务监听地址与端口（默认 `127.0.0.1:18765`）。

---

## 工作流与操作指南

1. **配置场次**：点击右上角「管线配置」打开配置抽屉（或直接访问 `/config`），填写录像、Demo、地图名与输出根目录等核心项并保存（详见 [CONFIG.md](CONFIG.md)）。
2. **启动 Pass 1（预处理与粗切）**：点击启动或先执行 Dry-Run 预检，控制台通过 SSE 实时推送阶段进度与日志；Pass 1 完成后自动注册该场次进入选段视图。
3. **预览与时长异常复核**：点击缩略图或「预览 / 拆分」播放该片段；时长低于下限或超过上限（默认 60 秒 / 180 秒）的条目会自动高亮提示，方便快速定位跨局合并段或零碎段。缩略图即时生成、视频走 HTTP Range 流式定位，均不产生服务端缓存文件。
4. **多切点拆分**：在预览页定位到局间切点，点击「在播放位置标记切点」或手工输入源视频秒数添加；可连续打点、点击回看或移除，点击「完成拆分」一次性替换为按时间排序的全部子片段。
5. **勾选、排序、改号与合并**：
   - 勾选片段默认按视频时间排序；使用「上移 / 下移」切换手动队列，点击「按视频时间排序」恢复默认。
   - 填写「起始局号」并应用，第 k 局默认按 `起始局号 + k - 1` 递推；单局可独立改号，清空改号字段可恢复自动编号。
   - 选择合并目标点击「合并到所选局」可将多段归入同一局（保留各段独立边界与间隙），也可随时「移出并单列为一局」。
6. **提交清单并继续 Pass 2~P4**：每次编辑自动原子保存 `<场次>.draft.json`；点击「提交 P2 清单」生成供 P2 消费的 `<场次>.p2-selection.json`（可随时下载最新已提交 JSON）。随后在控制台勾选要执行的下游阶段（P2 自动对轴 → P3a/P3b/P3c → P4a/P4b）并一键继续运行。

---

## P2 选段清单输入契约

提交后的 `<场次>.p2-selection.json` 结构如下：

```json
{
  "source_video": "/abs/path/to/match.mp4",
  "rounds": [
    {
      "round_no": 3,
      "segments": [
        {"start_sec": 64.0, "end_sec": 120.0},
        {"start_sec": 195.0, "end_sec": 283.0}
      ]
    }
  ]
}
```

- `source_video`：P2 可直接访问的源视频路径，运行时由 `sbmachine/perception/p2_selection.py` 校验与配置一致。
- `rounds`：按用户确认队列排列，`round_no` 为唯一正整数且须落在本场 DEM 回合集合内。
- `segments`：同一局的一个或多个 `[start_sec, end_sec)` 源视频秒区间，跨段合并保留间隙。

配置页的字段组织、原位保存与并发保护详见 [CONFIG.md](CONFIG.md)。
