"""将 A 的 POV 观测与规则关注区间压成 B 选材上下文，不生成可引用事件。"""
from __future__ import annotations

import heapq
import math


def _finite_time(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def build_view_context(stream: dict) -> dict:
    """输出本回合视频秒区间；真实观测优先，规则关注不冒充镜头。

    新 A 明确提供观测列表，空列表也表示没有可靠 POV，不从空间事实复活旧
    POV。仅对没有该字段的旧 A，从空间事实的来源及有效期恢复有限上下文。
    重复记录只影响扫描，不增加输出段；未知与来源切换不能被合并抹掉。
    """
    start_sec = float(stream["video_range"]["start_sec"])
    end_sec = float(stream["video_range"]["end_sec"])
    context: dict = {"time_basis": "video_seconds", "segments": []}
    if end_sec <= start_sec:
        return context

    has_observations = "pov_observations" in stream
    observations: dict[float, str] = {}
    for observation in stream.get("pov_observations") or []:
        at_sec = _finite_time(observation.get("at_sec"))
        if at_sec is not None and start_sec <= at_sec < end_sec:
            observations[at_sec] = str(observation.get("player") or "")

    # 在端点扫描有效关注区间，最新成立的关系优先；区间结束即失效。
    focus_starts: dict[float, list[tuple]] = {}
    boundaries = {start_sec, end_sec, *observations}
    for index, fact in enumerate(stream.get("facts") or []):
        payload = fact.get("payload") or {}
        if fact.get("kind") != "rule_relation" or payload.get("rule_id") != "spatial_focus":
            continue
        source = payload.get("selection_source")
        player = str(payload.get("focus_player") or "")
        if source == "pov":
            if has_observations or payload.get("pov_confirmed") is not True:
                continue
        elif source != "focus_rule_selected":
            continue
        established = _finite_time(fact.get("established_at_sec"))
        expires = _finite_time(fact.get("valid_until_sec"))
        if not player or established is None or expires is None:
            continue
        left, right = max(start_sec, established), min(end_sec, expires)
        if left >= right:
            continue
        focus_starts.setdefault(left, []).append((-established, -index, right, player, source))
        boundaries.update((left, right))

    active_focus: list[tuple] = []
    pov_player = ""
    segments = context["segments"]
    ordered = sorted(boundaries)
    for left, right in zip(ordered, ordered[1:]):
        if left in observations:
            pov_player = observations[left]
        for focus in focus_starts.get(left, []):
            heapq.heappush(active_focus, focus)
        while active_focus and active_focus[0][2] <= left:
            heapq.heappop(active_focus)
        if pov_player:
            player, source = pov_player, "pov"
        elif active_focus:
            player, source = active_focus[0][3:]
        else:
            player, source = None, "unknown"
        if segments and (segments[-1]["player"], segments[-1]["source"]) == (player, source):
            segments[-1]["end_sec"] = right
        else:
            segments.append({"start_sec": left, "end_sec": right, "player": player, "source": source})
    return context
