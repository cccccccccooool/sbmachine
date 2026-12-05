# 人机合流线配置说明

人机合流线由 `runtime.workbench_line: true` 显式启用，将同一场比赛分为两次运行（共享同一个 `paths.output_root`）：

1. **Pass 1（预处理与粗切）**：开启 `demo_parse`、`video_marking`、`preprocess_slice`，产出 `demo/`、`sbmachine/p0_segments.json` 与 `sbmachine/p1_rough_segments.json`。
2. **人工选段**：在 Web 控制台加载粗切片段，完成预览、拆分、改号与合并，提交 `<场次>.p2-selection.json`。
3. **Pass 2~P4（自动对轴与下游解说成片）**：设置 `runtime.p2_selection_json` 指向已提交清单，按需开启 `phase2_yolo` 及下游 P3/P4 阶段，产出 `sbmachine/p2_handoff.json` 与最终成片。

## 推荐方式：直接通过 Web 控制台驱动

使用主配置 `config/pipeline.yaml` 启动控制台后，控制台（`workbench/pipeline_runner.py`）会自动在内存中派生 Pass 1 与 Pass 2 有效配置，**无需手工维护两份 YAML**：

```bash
python3 -B workbench/server.py
```

如需长期保存多场独立配置，也可将自定义的场次 YAML 放入本目录（`config/workbench/*.yaml`），无参启动 `workbench/server.py` 时会自动扫描并登记，或使用命令行分别运行：

```bash
python3 -B run.py --config config/workbench/<场次>-pass1.yaml
python3 -B run.py --config config/workbench/<场次>-pass2.yaml
```

> 注意：`config/` 顶层由 `load_config('config/')` 合并加载，请勿在 `config/` 顶层放置会与 `config/pipeline.yaml` 键冲突的自定义场次 YAML；多场独立配置应放在本目录并通过 `--config <文件>` 显式指定。

## 交接文件一览

以下路径均相对 `paths.output_root`（选段清单默认在 `output/workbench/`）：

| 环节 | 交接文件 |
|---|---|
| P0 → P1 | `sbmachine/p0_segments.json` |
| P1 → 工作台 | `sbmachine/p1_rough_segments.json` |
| 工作台 → P2 | `runtime.p2_selection_json` 指定的 `<场次>.p2-selection.json` |
| P2 → P3a | `sbmachine/p2_handoff.json` |
