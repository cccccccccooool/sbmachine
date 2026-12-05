"""比分观测载荷归一化：实时调试记录与历史比分记录的统一字段口径。"""
from __future__ import annotations


def normalize_score_observation(observation: object, *, video_time: float = 0.0) -> dict:
    """Normalize live and legacy score debug payloads without promoting them to facts."""
    if not isinstance(observation, dict):
        return {
            "kind": "score_observation",
            "video_time": round(float(video_time), 3),
            "left": None,
            "right": None,
            "pair_status": "not_scheduled",
            "observation_status": "not_scheduled",
            "ct": None,
            "t": None,
            "source": "not_scheduled",
            "confidence": 0.0,
            "variant_inference_calls": 0,
        }
    result = dict(observation)
    is_live_observation = (
        result.get("kind") == "score_observation"
        or "left" in result
        or "right" in result
    )
    if not is_live_observation and ("ct" in result or "t" in result):
        result.update({
            "kind": "score_observation",
            "video_time": round(float(result.get("video_time", video_time)), 3),
            "left": None,
            "right": None,
            "pair_status": "legacy_unverified",
            "observation_status": "legacy_unverified",
            "legacy_ct": result.get("ct"),
            "legacy_t": result.get("t"),
        })
    else:
        result.setdefault("kind", "score_observation")
        result.setdefault("video_time", round(float(video_time), 3))
        result.setdefault("left", None)
        result.setdefault("right", None)
        result.setdefault("pair_status", "incomplete")
        result.setdefault("observation_status", "observed")
    result["ct"] = None
    result["t"] = None
    # 调度/诊断专用键只进 p2_rounds_list 的 diagnostics（spec v2 §8.2），
    # 不随每帧 events.score_ocr 重复落盘。
    for private_key in ("_regions", "_text_boxes", "_attempts", "_trigger", "attempted_sides"):
        result.pop(private_key, None)
    result.setdefault("source", "score_observation")
    result.setdefault("confidence", 0.0)
    result.setdefault("variant_inference_calls", 0)
    return result
