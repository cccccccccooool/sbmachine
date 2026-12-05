# THIRD-PARTY NOTICES

本仓库通过外部调用或依赖使用以下第三方组件。**本仓库不包含第三方模型权重、语音素材或非授权二进制资产**，相关版权与许可以上游为准；如需再分发上游内容，请自行遵守其许可证义务。

| 组件 | 用途 | 使用方式 | 许可证 | 上游 |
|---|---|---|---|---|
| demoinfocs-golang | CS2 / CS:GO demo 解析 | Go 子进程工具 | MIT | https://github.com/markus-wa/demoinfocs-golang |
| GPT-SoVITS | TTS 语音合成 | HTTP API 外部调用 | MIT | https://github.com/RVC-Boss/GPT-SoVITS |
| FFmpeg / FFprobe | 视频切片与音画混流 | 命令行外部调用 | LGPL / GPL | https://ffmpeg.org |
| Python 依赖 | `requirements.txt` 所列包 | pip 安装 | 各包许可 | https://pypi.org |

## 说明

- 通过包管理器（`pip`）安装的依赖按各自 PyPI 许可证使用，不随本仓库再分发。
- 帧分类权重、YOLO 检测权重、语音参考音频与 GPT-SoVITS 微调权重不包含在源码树中，请通过 Release 或自行准备并确认对应授权。
