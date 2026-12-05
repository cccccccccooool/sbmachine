# 工作台管线配置页

在仓库根目录执行。配置页仅依赖 Python 标准库与项目已有的 PyYAML。

```bash
# 默认自动登记 config/pipeline.yaml（及 config/workbench/*.yaml）
python3 -B workbench/server.py

# 或显式登记指定的管线 YAML 文件
python3 -B workbench/server.py \
  --config pipeline=config/pipeline.yaml \
  --config custom=config/workbench/custom.yaml
```

浏览器打开 `http://127.0.0.1:18765/config`，或在控制台主页右上角点击「管线配置」打开滑出抽屉。

---

## 页面组织与中文展示

- **常用关键配置（默认展开）**：页面首屏仅外露日常换场次与调整解说/出片效果最常改的核心项（录像路径、Demo 路径、地图名、输出根目录、人工选段清单、解说风格口味、P3 统一并发总闸、在线视觉与成稿修订开关、成片视频开关、音量比例、原声人声压制模式）。
- **高级配置（默认收起）**：其余阶段开关、模型与设备、算法阈值与底层调参全部收起在下方「高级配置」折叠区中，支持按中文名、说明或字段路径即时全局搜索并自动展开匹配项；常用区与高级区同一字段实时双向同步。
- **中文元数据来源**：字段名与说明优先读取 YAML 文件自身的 `#` 注释；未写注释的字段由唯一 UI 配置表 [`workbench/config_schema.py`](config_schema.py) 提供中文名称、说明、首屏分组与枚举下拉选项兜底。

---

## 控件类型与原位保存行为

- 布尔值提供中文开关，枚举项提供中文下拉选择，整数、小数和文本使用各自校验输入控件；已存在的 `null` 字段支持显式切换类型并赋值。
- 路径与模型输入框自动汇总已登记配置中的候选值，也支持手工输入或通过 `--config-path-option` / `--config-model-option` 启动参数扩展候选项。
- 点击「保存配置」时，`workbench/config_editor.py` 原位更新 YAML 标量，**完整保留原有键顺序、列表结构与 `#` 注释**，使用同目录临时文件原子替换原文件（不留 `.bak` 旁路文件），并在写盘前通过 SHA-256 `revision` 校验防止并发覆盖。
