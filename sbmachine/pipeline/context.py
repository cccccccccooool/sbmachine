"""单次流水线运行的事务化输出：先暂存（staging）再提升（promote）到正式目录。

发布产物落在 `<output_root>/sbmachine/` 子树（demo 在 `<output_root>/demo/`），
本次缓存与诊断留在 `<output_root>/.staging/<run_id>/`，仅 debug 归档工作树。
路径由 `runtime.artifacts` 统一推导。
"""
from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from sbmachine.runtime import artifacts


_PATH_OUTPUTS = dict(artifacts.PUBLISHED_FILES)

# 阶段产物单表（顺序即语义：_invalidate_stale_outputs 取首个启用阶段起失效）。
# 每项为 (stage, 自动线工件, 合流线工件)：第三项缺省 = 合流线未登记，走整目录
# 提升；两线一致的阶段把同一集合写两遍。合流线跨两次运行复用同场 DEM、P1
# 粗切与人工清单，只文件级提升单文件交接产物，避免整目录 promote 把上游交接
# 文件替换回旧快照。
_STAGE_ARTIFACTS = (
    ("demo_parse", ("demo",)),
    ("video_marking", ("sbmachine/p0_segments.json",), ("sbmachine/p0_segments.json",)),
    ("phase1", ("sbmachine/p1_rough_segments.json",), ("sbmachine/p1_rough_segments.json",)),
    # 可选粗片导出（paths.clip_dir，缺省 null）随自动线出口 rounds.json 一并写出；
    # 合流线发布 dem_data_rounds_list.json 与 p2_handoff.json，其余 5 项仅自动线产出。
    ("phase2", (
        "sbmachine/rounds.json",
        "sbmachine/clips",
        "sbmachine/rounds_with_yolo.json",
        "sbmachine/rounds_with_yolo_semantic.json",
        "sbmachine/p2_rounds_list.json",
        "sbmachine/dem_data_rounds_list.json",
        "sbmachine/p2_handoff.json",
    ), ("sbmachine/dem_data_rounds_list.json", "sbmachine/p2_handoff.json")),
    # TTS 定稿资产与渲染包同域提升：若 checkpoint 走整目录 promote，主目录
    # sbmachine（含 C 运行时按默认路径写入的 c_tts_assets 新音频）会被替换
    # 回批次开始前的快照，新音频随备份被删，收尾校验 audio_asset not found。
    # 资产由 _effective_config 重定向进 publish 域，与包一起原子提升，不分家。
    ("phase3c", ("sbmachine/commentary_render_package.json", "sbmachine/c_tts_assets")),
    # P4A/P4B 阶段登记——若未登记，checkpoint 落入整目录
    # promote 分支，用 staging 快照替换主 sbmachine，域外直写的新产物
    # （P4A WAV）随备份被删。P4A 发布包与内容寻址资产文件级提升；
    # P4B 媒体交付（round_XXX.wav/mp4 同写 phase4.output_dir）。
    ("phase4a", ("sbmachine/commentary_render_package.json", "sbmachine/p4a_tts_assets")),
    ("phase4b", ("sbmachine/rounds",)),
)


def _workbench_stage_artifacts(stage: str) -> tuple[str, ...] | None:
    """合流线已发布工件的文件级登记；未登记时返回 None（走整目录提升）。

    checkpoint 与 stale 失效共用同一单表——合流线只提升单文件交接产物，
    避免整目录 promote 把上游交接文件替换回旧快照。
    """
    entry = next((item for item in _STAGE_ARTIFACTS if item[0] == stage), None)
    if entry is None or len(entry) < 3:
        return None
    return entry[2]


def _stage_artifacts(stage: str, pipeline_mode: str) -> tuple[str, ...] | None:
    """阶段的声明工件集合；None = 未登记（走整目录提升的旧阶段）。

    phase3a/phase3b/phase3c 按 pipeline_mode 分流——checkpoint 与 stale 失效必须
    共用同一分流，不能只在 checkpoint 特判而让失效表指向旧产物。
    """
    if stage == "phase3a" and pipeline_mode == "direct_round_v1":
        # direct 模式下 phase3a=规则 A——工件是 rounds_with_rule_facts.json
        # （neutral/llma_input 是 windowed 遗留）。
        return ("sbmachine/rounds_with_rule_facts.json",)
    if stage == "phase3b" and pipeline_mode == "direct_round_v1":
        # direct_round_v1：B 只产封存包，无 commentary/neutral
        return ("sbmachine/llmb_draft_package.json",)
    if stage == "phase3c" and pipeline_mode == "direct_round_v1":
        # direct 模式 C 出口是内容选项包（commentary_content_
        # options_v1）——旧 schedule 包键退役，checkpoint 身份随产物切换
        # （旧同名文件不因新 checkpoint 被当完成品：合同版本在消费侧核验）。
        return ("sbmachine/commentary_content_options.json",)
    entry = next((item for item in _STAGE_ARTIFACTS if item[0] == stage), None)
    return entry[1] if entry is not None else None


class RunContext:
    def __init__(self, output_root: Path, run_id: str | None = None, pipeline_mode: str = "windowed", *, debug_mode: bool = False) -> None:
        self.debug_mode = debug_mode
        self.pipeline_mode = pipeline_mode
        self.workbench_line = False
        self.output_root = output_root
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.run_id = run_id or f"{stamp}-{uuid.uuid4().hex[:8]}"
        self.staging_dir = output_root / ".staging" / self.run_id
        self.publish_dir = self.staging_dir / "publish"
        self.diagnostics_dir = self.staging_dir / "diagnostics"
        self.error_dir = output_root / "error" / self.run_id
        self.effective_config_path = self.diagnostics_dir / "effective_config.yaml"
        self.current_stage = "setup"
        self.started = False
        self.checkpointed_stages: list[str] = []
        self.cleanup_errors: list[dict[str, str]] = []

    def prepare(self, config: dict) -> tuple[dict, Path]:
        self._checked_staging_path(self.staging_dir)
        self.publish_dir.mkdir(parents=True, exist_ok=False)
        self.diagnostics_dir.mkdir(parents=True, exist_ok=False)
        # 发布子树快照进 publish 域（demo/ 与 sbmachine/），供失效/回滚语义使用。
        for name in artifacts.PUBLISH_SUBTREES:
            source = self.output_root / name
            target = self.publish_dir / name
            if source.exists():
                shutil.copytree(source, target)
        self._invalidate_stale_outputs(config)
        effective = self._effective_config(config)
        self.effective_config_path.write_text(
            yaml.safe_dump(effective, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        self.started = True
        return effective, self.effective_config_path

    def _invalidate_stale_outputs(self, config: dict) -> None:
        from sbmachine.pipeline.preflight import enabled_phases

        active = set(enabled_phases(config))
        first = next((index for index, entry in enumerate(_STAGE_ARTIFACTS) if entry[0] in active), None)
        if first is None:
            return
        if self.workbench_line:
            # 合流线跨两次运行复用同场 DEM、P1 粗切与人工清单；只失效本次
            # 真正会被重算的阶段产物，避免第二次仅 P2 的运行抹掉上游交接文件。
            for stage in ("demo_parse", "video_marking", "phase1"):
                if stage in active:
                    for relative in _workbench_stage_artifacts(stage) or ():
                        path = self.publish_dir / relative
                        if path.is_dir() and not path.is_symlink():
                            self._cleanup_tree(path)
                        elif path.exists() or path.is_symlink():
                            path.unlink()
            manifest = self.publish_dir / "sbmachine" / "run_manifest.json"
            if manifest.exists() or manifest.is_symlink():
                manifest.unlink()
            return
        # c_tts_assets 是内容寻址资产目录
        # （unit_key.指纹.wav），新旧指纹共存无冲突；invalidate 只针对
        # "会被本阶段整体重算的产物"（JSON/清单），资产目录豁免——
        # 否则快照里的历史资产在 publish 域被整删，promote 后主目录丢失。
        # p4a_tts_assets 同理（unit_id.指纹16位.wav）。
        _INVALIDATE_EXEMPT = {"sbmachine/c_tts_assets", "sbmachine/p4a_tts_assets"}
        for entry in _STAGE_ARTIFACTS[first:]:
            stage = entry[0]
            for relative in _stage_artifacts(stage, self.pipeline_mode) or ():
                if relative in _INVALIDATE_EXEMPT:
                    continue
                path = self.publish_dir / relative
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(self._checked_staging_path(path))
                elif path.exists() or path.is_symlink():
                    path.unlink()
        # 旧的整轮运行 manifest 无法描述这次部分 checkpoint 的运行，必须清掉。
        manifest = self.publish_dir / "sbmachine" / "run_manifest.json"
        if manifest.exists() or manifest.is_symlink():
            manifest.unlink()

    def _effective_config(self, config: dict) -> dict:
        effective = copy.deepcopy(config)
        demo_dir = self.publish_dir / "demo"
        sb_dir = self.publish_dir / "sbmachine"
        # 各阶段写入方拿到的是文件路径，并非都负责在首次运行时创建共享的父目录。
        sb_dir.mkdir(parents=True, exist_ok=True)

        paths = effective.setdefault("paths", {})
        demo = effective.setdefault("demo", {})
        paths["demo_output_dir"] = str(demo_dir)
        demo["parsed_dir"] = str(demo_dir)
        for key, relative in _PATH_OUTPUTS.items():
            paths[key] = str(sb_dir / relative)
        if paths.get("clip_dir"):
            paths["clip_dir"] = str(sb_dir / "clips")

        phase4 = effective.setdefault("phase4", {})
        phase4["output_dir"] = str(sb_dir / artifacts.PUBLISHED_DIRS["output_dir"])
        # C 的 TTS 定稿资产目录重定向
        # 进 publish 域（staging/publish/sbmachine/c_tts_assets），与渲染包
        # 同域，checkpoint 时一起提升。缺省相对路径 output/sbmachine/... 会
        # 绕过 staging 直写主目录，被整目录 promote 替换回旧快照后丢失。
        phase3c_cfg = effective.setdefault("semantic", {}).setdefault("phase3c", {})
        phase3c_cfg["tts_asset_dir"] = str(sb_dir / "c_tts_assets")
        # P4A 资产目录重定向进 publish 域——缺省
        # output/sbmachine/p4a_tts_assets 绕过 staging 直写主目录，
        # phase4a checkpoint 的文件级提升无法接管，资产随整目录快照回滚丢失。
        phase4["phase4a_asset_dir"] = str(sb_dir / artifacts.PUBLISHED_DIRS["phase4a_asset_dir"])
        # 缓存只用于本次运行加速；正式 render 引用独立的发布资产，不依赖缓存。
        cache_root = self.staging_dir / "cache"
        effective["semantic"]["cloud_cache_dir"] = str(cache_root / "cloud")
        phase4["tts_cache_dir"] = str(cache_root / artifacts.CACHE_DIRS["tts_cache_dir"])
        phase4["clip_cache_dir"] = str(cache_root / artifacts.CACHE_DIRS["clip_cache_dir"])

        # debug.phase3 由 --debug CLI 标志经 env var 控制；
        # 此处强制 False 防止旧配置文件残留字段静默激活 debug 落盘。
        debug = effective.setdefault("debug", {})
        debug["phase3"] = False
        return effective

    def write_diagnostic(self, name: str, payload: Any) -> Path:
        path = self.diagnostics_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _rewrite_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._rewrite_value(child) for key, child in value.items()}
        if isinstance(value, list):
            return [self._rewrite_value(child) for child in value]
        if isinstance(value, str):
            pub_win = str(self.publish_dir).replace("/", "\\")
            pub_posix = str(self.publish_dir).replace("\\", "/")
            out_win = str(self.output_root).replace("/", "\\")
            out_posix = str(self.output_root).replace("\\", "/")
            res = value.replace(pub_win, out_win).replace(pub_posix, out_posix)
            return res.replace(str(self.publish_dir), str(self.output_root))
        return value

    def rewrite_published_references(self) -> None:
        self._rewrite_references_in(self.publish_dir)

    def checkpoint(self, stage: str) -> None:
        """发布一个已经通过当前阶段门禁的工件集合。"""
        checkpoint_root = self.staging_dir / "checkpoints" / stage
        if checkpoint_root.exists():
            shutil.rmtree(self._checked_staging_path(checkpoint_root))

        handoff_artifacts = _workbench_stage_artifacts(stage) if self.workbench_line else None
        if handoff_artifacts is not None:
            # 合流线 P0/P1/P2 只文件级提升单文件交接产物（单表第三列）。
            for relative in handoff_artifacts:
                source = self.publish_dir / relative
                if not source.exists():
                    raise ValueError(f"checkpoint {stage} is missing declared artifact: {relative}")
                target = checkpoint_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            self._promote_stage_artifacts(checkpoint_root, handoff_artifacts)
        elif stage in {"phase3a", "phase3b", "phase3c", "phase4a", "phase4b"}:
            stage_artifacts = _stage_artifacts(stage, getattr(self, "pipeline_mode", "windowed"))
            if stage_artifacts is None:
                raise ValueError(f"checkpoint {stage} has no declared artifacts")
            for relative in stage_artifacts:
                source = self.publish_dir / relative
                if not source.exists():
                    raise ValueError(f"checkpoint {stage} is missing declared artifact: {relative}")
                target = checkpoint_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if stage == "phase4a" and relative == "sbmachine/p4a_tts_assets":
                    # 从待发布工作树移出未引用音频，避免最终整树提升将它们带回。
                    render = json.loads((self.publish_dir / "sbmachine/commentary_render_package.json")
                                        .read_text(encoding="utf-8"))
                    # 引用可位于不同历史合同层级；裁剪资产不能假设只有 v4 的布局。
                    referenced: set[Path] = set()
                    pending = [render]
                    while pending:
                        value = pending.pop()
                        if isinstance(value, dict):
                            audio_asset = value.get("audio_asset")
                            if isinstance(audio_asset, str) and audio_asset:
                                referenced.add(Path(audio_asset).resolve())
                            pending.extend(value.values())
                        elif isinstance(value, list):
                            pending.extend(value)
                    for asset in source.rglob("*"):
                        if asset.is_file() and asset.resolve() not in referenced:
                            checked = self._checked_staging_path(asset)
                            unused = self._checked_staging_path(
                                self.staging_dir / "cache/p4a_unused" / asset.relative_to(source))
                            unused.parent.mkdir(parents=True, exist_ok=True)
                            os.replace(checked, unused)
                if source.is_dir():
                    shutil.copytree(source, target)
                else:
                    shutil.copy2(source, target)
            if stage in {"phase3c", "phase4a", "phase4b"}:
                # p4r：新阶段工件携带绝对路径引用（render 包的 audio_asset
                # 指向 staging 资产），提升前重写到正式路径。
                self._rewrite_references_in(checkpoint_root)
            self._promote_stage_artifacts(checkpoint_root, stage_artifacts)
        else:
            names = ("demo",) if stage == "demo_parse" else ("sbmachine",)
            for name in names:
                source = self.publish_dir / name
                if source.exists():
                    shutil.copytree(source, checkpoint_root / name)
            if not any((checkpoint_root / name).exists() for name in names):
                raise ValueError(f"checkpoint {stage} has no publishable outputs")
            self._rewrite_references_in(checkpoint_root)
            self._promote_from(checkpoint_root, names)

        self.checkpointed_stages.append(stage)

    def _promote_stage_artifacts(self, source_root: Path, artifacts: tuple[str, ...]) -> None:
        """原子地提升一个阶段声明的文件，不替换整个 sbmachine 目录。"""
        # 清理失败的旧备份不能占住下一次 checkpoint 的备份目标。
        backups = self.diagnostics_dir / "previous_success" / uuid.uuid4().hex
        moved_old: list[tuple[Path, Path]] = []
        moved_new: list[tuple[Path, Path]] = []
        try:
            for relative in artifacts:
                source = source_root / relative
                target = self.output_root / relative
                if target.exists() or target.is_symlink():
                    backup = backups / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, backup)
                    moved_old.append((backup, target))
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
                moved_new.append((target, source))
        except Exception:
            for target, source in reversed(moved_new):
                if target.exists() or target.is_symlink():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, source)
            for backup, target in reversed(moved_old):
                if backup.exists() or backup.is_symlink():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(backup, target)
            raise
        if backups.exists():
            self._cleanup_tree(backups)

    def _rewrite_references_in(self, root: Path) -> None:
        for path in root.rglob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rewritten = self._rewrite_value(payload)
            if rewritten != payload:
                path.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2), encoding="utf-8")

    def complete(self, manifest: dict) -> dict:
        manifest = self._rewrite_value(manifest)
        sb_dir = self.publish_dir / "sbmachine"
        sb_dir.mkdir(parents=True, exist_ok=True)
        (sb_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._rewrite_references_in(self.publish_dir)
        self._promote_from(self.publish_dir, ("demo", "sbmachine"))
        self._finish_staging()
        self._write_cleanup_diagnostics(manifest, self.output_root / "sbmachine" / "run_manifest.json")
        return manifest

    def _replace_with_retry(self, source: Path, target: Path, *, attempts: int = 3) -> None:
        """Windows 瞬态占用（杀软/索引器扫描新落盘大文件）会让目录改名报
        WinError 5：短退避重试，避免整场运行毁于几秒的扫描窗口。"""
        delays = (0.0, 2.0, 5.0)
        last_error: Exception | None = None
        for index in range(max(1, attempts)):
            if index:
                time.sleep(delays[min(index, len(delays) - 1)])
            try:
                os.replace(source, target)
                return
            except PermissionError as error:
                last_error = error
        assert last_error is not None
        raise last_error

    def _promote_from(self, source_root: Path, requested_names: tuple[str, ...]) -> None:
        backups = self.diagnostics_dir / "previous_success" / uuid.uuid4().hex
        moved_old: list[str] = []
        moved_new: list[str] = []
        names = [name for name in requested_names if (source_root / name).exists()]
        try:
            for name in names:
                target = self.output_root / name
                if target.exists():
                    backups.mkdir(parents=True, exist_ok=True)
                    self._replace_with_retry(target, backups / name)
                    moved_old.append(name)
            for name in names:
                self._replace_with_retry(source_root / name, self.output_root / name)
                moved_new.append(name)
        except Exception:
            for name in reversed(moved_new):
                target = self.output_root / name
                if target.exists():
                    os.replace(target, source_root / name)
            for name in reversed(moved_old):
                backup = backups / name
                if backup.exists():
                    os.replace(backup, self.output_root / name)
            raise
        if backups.exists():
            self._cleanup_tree(backups)

    def fail(self, failed_stage: str, error: str, *, extra: dict | None = None) -> dict:
        failure = {
            "run_id": self.run_id,
            "status": "failed",
            "publishable": False,
            "failed_stage": failed_stage,
            "error": error,
            "previous_success_preserved": not self.checkpointed_stages,
            "checkpointed_stages": list(self.checkpointed_stages),
            "partial_outputs_published": bool(self.checkpointed_stages),
        }
        if extra:
            failure.update(extra)
        self.error_dir.mkdir(parents=True, exist_ok=True)
        failure["error_dir"] = str(self.error_dir)
        (self.error_dir / "failure.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._finish_staging()
        self._write_cleanup_diagnostics(failure, self.error_dir / "failure.json")
        return failure

    def _checked_staging_path(self, path: Path) -> Path:
        # 只删除本次运行拥有的树；不能沿 junction/symlink 进入冻结输入或正式资产。
        staging = self.output_root.resolve() / ".staging" / self.run_id
        resolved = path.resolve()
        if staging.parent != self.output_root.resolve() / ".staging" or not resolved.is_relative_to(staging):
            raise ValueError(f"cleanup path is outside run staging: {path}")
        return resolved

    def _cleanup_tree(self, path: Path) -> None:
        try:
            shutil.rmtree(self._checked_staging_path(path))
        except (OSError, ValueError) as exc:
            self._record_cleanup_error(path, exc)

    def _record_cleanup_error(self, path: Path, exc: Exception) -> None:
        self.cleanup_errors.append({"path": str(path), "error": str(exc), "exception_type": type(exc).__name__})
        logging.getLogger(__name__).warning("output cleanup failed for %s: %s", path, exc)

    def _write_cleanup_diagnostics(self, result: dict, path: Path) -> None:
        if not self.cleanup_errors:
            return
        result["cleanup_errors"] = list(self.cleanup_errors)
        try:
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            # 文件系统故障也可能阻断诊断落盘，返回值与 stderr 仍须保留证据。
            self._record_cleanup_error(path, exc)
            result["cleanup_errors"] = list(self.cleanup_errors)

    def _finish_staging(self) -> None:
        if not self.staging_dir.exists():
            return
        if not self.debug_mode:
            self._cleanup_tree(self.staging_dir)
            return
        debug_dir = self.output_root / "debug" / self.run_id
        try:
            staging = self._checked_staging_path(self.staging_dir)
            if debug_dir.resolve() != self.output_root.resolve() / "debug" / self.run_id:
                raise ValueError("debug archive must remain inside output root")
            debug_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, debug_dir)
        except (OSError, ValueError) as exc:
            self._record_cleanup_error(debug_dir, exc)
