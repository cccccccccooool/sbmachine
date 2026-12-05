"""第一阶段（预处理切片与特征提取 + 视频粗切分）。负责读取整局录像以及片段清单并切分成小局，把 P1 粗片清单还原成回合结构（内存 match 包），可选利用 ffmpeg 切出小局视频。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import read_json, write_json
from sbmachine.contracts.match import MatchPackage, RoundRecord, Score, save_match


def _segment_rows(payload):
    if isinstance(payload, dict) and isinstance(payload.get("segments"), list):
        return payload["segments"]
    if isinstance(payload, list):
        return payload
    raise ValueError("segments JSON 必须是 list 或包含 segments 字段。")


def load_or_build_segments(
    *,
    detections_path: Path | None,
    segments_path: Path | None,
    min_live_segment_sec: float,
    debug_path: Path | None,
) -> list[dict]:
    if segments_path is None:
        raise ValueError("切片预处理需要 --segments（由检测行兜底重建 segments 的路径已退役）。")
    return _segment_rows(read_json(segments_path))


def build_rounds_from_segments(video_path: Path, segments: list[dict], map_name: str) -> MatchPackage:
    """将 segments 列表转换为 MatchPackage。"""
    rounds: list[RoundRecord] = []
    previous_score = Score()
    for item in segments:
        kind = str(item.get("kind") or "live_round")
        if kind not in {"live_round", "live_postplant"}:
            continue
        score_after = Score.from_any(item.get("score")) if item.get("score") is not None else previous_score
        if kind == "live_postplant" and rounds:
            rounds[-1].end_sec = max(rounds[-1].end_sec, float(item.get("end_sec", rounds[-1].end_sec)))
            rounds[-1].score_after = score_after
            if item.get("reason"):
                rounds[-1].source_reason = "; ".join(part for part in [rounds[-1].source_reason, str(item["reason"])] if part)
            previous_score = score_after
            continue
        rounds.append(
            RoundRecord(
                round_no=len(rounds) + 1,
                start_sec=float(item.get("start_sec", 0)),
                end_sec=float(item.get("end_sec", 0)),
                score_before=previous_score,
                score_after=score_after,
                kind=kind,
                source_reason=str(item.get("reason", "")),
                demo_round_hint=item.get("demo_round_hint"),
                align_offset=float(item["align_offset"]) if item.get("align_offset") is not None else None,
                align_method=str(item.get("align_method", "")),
                align_confidence=float(item["align_confidence"]) if item.get("align_confidence") is not None else None,
            )
        )
        previous_score = score_after
    return MatchPackage(video_path=str(video_path), map_name=map_name, rounds=rounds, score_final=previous_score)


def load_rough_segments(path: Path) -> tuple[Path, list[dict]]:
    """读 P1 单文件交接（`p1_rough_segments.json`）：原视频路径 + 按原顺序的粗片边界。

    两线同一入口：自动线用同一 builder 在内存里组出 match 包，手工线交工作台。
    """
    payload = read_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError(f"P1 交接文件格式不正确：{path}")
    raw_video = payload.get("video_path")
    if not isinstance(raw_video, str) or not raw_video:
        raise ValueError(f"P1 交接文件缺少 video_path：{path}")
    if not Path(raw_video).is_absolute():
        raise ValueError(f"P1 交接文件的 video_path 不是绝对路径：{path}")
    return Path(raw_video), [dict(item) for item in payload["segments"] if isinstance(item, dict)]


def build_rounds_from_rough(path: Path, map_name: str) -> MatchPackage:
    """自动线入口：由 P1 单文件交接在内存里组 match 包（同一 builder，不落中间文件）。"""
    video_path, segments = load_rough_segments(path)
    return build_rounds_from_segments(video_path, segments, map_name)


def write_rough_segments(path: Path, video_path: Path, segments: list[dict]) -> Path:
    """P1 唯一出口：`p1_rough_segments.json`——原视频绝对路径和按原顺序排列的粗片边界。"""
    rows = []
    for index, segment in enumerate(segments, 1):
        try:
            start_sec = float(segment["start_sec"])
            end_sec = float(segment["end_sec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"P1 工作台出口第 {index} 条缺少有效 start_sec/end_sec。") from exc
        rows.append({"start_sec": start_sec, "end_sec": end_sec})
    return write_json(path, {"video_path": str(video_path), "segments": rows})


def cut_video_clip(video_path: Path, output_path: Path, start_sec: float, end_sec: float, *, reencode: bool = False, timeout_sec: float = 300.0) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.05, end_sec - start_sec)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
    ]
    if reencode:
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac"])
    else:
        cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
    cmd.append(str(output_path))
    # S7：可选导出有限等待，默认 300s（slicer.clip_timeout_sec 可调）；
    # 超时/失败向上抛，由调用方跳过该片导出，半成品不写入 RoundRecord。
    subprocess.run(cmd, check=True, timeout=max(1.0, float(timeout_sec)))


def attach_round_clips(match: MatchPackage, video_path: Path, clip_dir: Path | None, *, reencode: bool, timeout_sec: float = 300.0) -> None:
    if clip_dir is None:
        return
    for round_record in match.rounds:
        clip_path = clip_dir / f"round_{round_record.round_no:03d}.mp4"
        try:
            cut_video_clip(video_path, clip_path, round_record.start_sec, round_record.end_sec, reencode=reencode, timeout_sec=timeout_sec)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as exc:
            # 单片失败不重试、不登记半成品：原视频时间范围仍可消费。
            print(f"[preprocess_slice] clip export skipped for round {round_record.round_no}: {exc}", flush=True)
            continue
        round_record.segment_video = str(clip_path)


def write_auto_entry_rounds(
    match: MatchPackage,
    *,
    rounds_path: Path,
    clip_dir: Path | None = None,
    reencode_clips: bool = False,
) -> Path:
    """自动线入口：由内存 match 包写出自动线出口文件 `rounds.json`。

    `rounds.json` 是自动线出口（spec 1.2 例外表），不再是 Coarse Slicing 的阶段
    产物；可选的粗片导出随这份出口一起走。
    """
    if clip_dir is not None:
        attach_round_clips(match, Path(match.video_path), clip_dir, reencode=reencode_clips)
    return save_match(rounds_path, match)


def run_preprocess_slice(
    *,
    video_path: Path,
    output_rough_segments_path: Path,
    detections_path: Path | None = None,
    segments_path: Path | None = None,
    map_name: str = "Unknown",
    min_live_segment_sec: float = 6.0,
    debug_path: Path | None = None,
) -> MatchPackage:
    """Coarse Slicing：读 P0 交接，只写 `p1_rough_segments.json` 一份阶段产物。

    旧合同的 `rounds.json` / `round_list.json` / `segments.json` 副本不再是
    阶段产物：match 包只在内存里组，供调用方出口使用。
    """
    segments = load_or_build_segments(
        detections_path=detections_path,
        segments_path=segments_path,
        min_live_segment_sec=min_live_segment_sec,
        debug_path=debug_path,
    )
    write_rough_segments(output_rough_segments_path, video_path, segments)

    return build_rounds_from_segments(video_path, segments, map_name)
