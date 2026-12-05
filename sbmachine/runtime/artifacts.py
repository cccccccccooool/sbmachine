"""唯一产物路径入口：从 `output_root` 推导全部内部产物路径。

布局约定（sbmachine-reorganization-critical-patch-20260924.md P1-01）：

    <root>/demo/
    <root>/sbmachine/rounds.json
    <root>/sbmachine/rounds_with_yolo.json
    <root>/sbmachine/rounds_with_yolo_semantic.json
    <root>/sbmachine/p2_rounds_list.json
    <root>/sbmachine/dem_data_rounds_list.json
    <root>/sbmachine/p2_handoff.json
    <root>/sbmachine/p0_segments.json
    <root>/sbmachine/p1_rough_segments.json
    <root>/sbmachine/rounds_with_rule_facts.json
    <root>/sbmachine/llmb_draft_package.json
    <root>/sbmachine/commentary_content_options.json
    <root>/sbmachine/commentary_render_package.json
    <root>/sbmachine/p4a_tts_assets/
    <root>/sbmachine/rounds/
    <root>/.cache/tts/
    <root>/.cache/clips/
    <root>/.staging/<run_id>/publish/{demo,sbmachine}/
    <root>/debug/<run_id>/          （仅 debug 开启；整场诊断与外挂调试同口径）
    <root>/error/

阶段与产物的对应关系只有一张表：`pipeline/context.py` 的 `_STAGE_ARTIFACTS`
（自动线/合流线两列，顺序即失效顺序）。

`paths.output_root`（默认 output）是一次完整运行的唯一根目录；内部中间
产物名由本模块固定。缓存是内容寻址、跨 run 复用（纯加速），放在
`<output_root>/.cache`，不在 staging 内。

业务 JSON 字段与文件内容不变，只迁移路径来源。
"""
from __future__ import annotations

from pathlib import Path

# ── 固定产物名（位于 <output_root>/sbmachine/ 下）──
PUBLISHED_FILES: dict[str, str] = {
    "rounds_json": "rounds.json",
    "rounds_with_yolo_json": "rounds_with_yolo.json",
    "rounds_with_yolo_semantic_json": "rounds_with_yolo_semantic.json",
    # P2 Reload 分段清单与按真实 DEM 回合组织的事实（spec §9.3/§9.4）。
    "p2_rounds_list_json": "p2_rounds_list.json",
    "p2_handoff_json": "p2_handoff.json",
    "dem_data_rounds_list_json": "dem_data_rounds_list.json",
    "p0_segments_json": "p0_segments.json",
    "p1_rough_segments_json": "p1_rough_segments.json",
    "rounds_with_rule_facts_json": "rounds_with_rule_facts.json",
    "llmb_draft_package_json": "llmb_draft_package.json",
    # 内容选项合同（C 交选项+权限，P4A 唯一最终排程）。
    "commentary_content_options_json": "commentary_content_options.json",
    "commentary_render_package_json": "commentary_render_package.json",
}

# 发布资产目录（位于 <output_root>/sbmachine/ 下）
PUBLISHED_DIRS: dict[str, str] = {
    "phase4a_asset_dir": "p4a_tts_assets",
    "output_dir": "rounds",
}

# 缓存目录（位于 <output_root>/.cache/ 下；内容寻址、跨 run 复用）
CACHE_DIRS: dict[str, str] = {
    "tts_cache_dir": "tts",
    "clip_cache_dir": "clips",
}

# 发布子树（相对 output_root）
PUBLISH_SUBTREES: tuple[str, ...] = ("demo", "sbmachine")


def published_path(output_root: Path, key: str) -> Path:
    """发布产物路径：<output_root>/sbmachine/<固定文件名>。"""
    return output_root / "sbmachine" / PUBLISHED_FILES[key]


def published_dir(output_root: Path, key: str) -> Path:
    """发布资产目录：<output_root>/sbmachine/<固定目录名>。"""
    return output_root / "sbmachine" / PUBLISHED_DIRS[key]


def cache_dir(output_root: Path, key: str) -> Path:
    """缓存目录：<output_root>/.cache/<固定目录名>。"""
    return output_root / ".cache" / CACHE_DIRS[key]


def demo_output_dir(output_root: Path) -> Path:
    """demo parser 外部产物目录：<output_root>/demo。"""
    return output_root / "demo"


def debug_run_dir(output_root: Path, run_id: str) -> Path:
    """调试落点：`<output_root>/debug/<run_id>/`（spec 3.3 规则 8）。

    整场运行的诊断随 staging 归档到该目录；外挂类调试（如自动线的小范围
    重试）也向同一口径落，不再写 `<root>/sbmachine/` 下的临时目录。
    """
    return output_root / "debug" / run_id


def all_published_files() -> tuple[str, ...]:
    """发布产物相对路径（含 sbmachine/ 前缀）。"""
    return tuple(dict.fromkeys(f"sbmachine/{name}" for name in PUBLISHED_FILES.values()))


def all_published_dirs() -> tuple[str, ...]:
    """发布资产目录相对路径（含 sbmachine/ 前缀）。"""
    return tuple(f"sbmachine/{name}" for name in PUBLISHED_DIRS.values())
