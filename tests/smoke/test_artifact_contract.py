"""冒烟：黄金样本能否通过当前链的产物校验器。

样本只保留与现行链对得上的 demo 与 P2 两份；phase3b/phase4 的旧样本
（commentary_v3 / final_voice_task / rounds_final）随退役链一并删除。
"""
import pytest

from sbmachine.pipeline.stage_contracts import validate_demo_artifacts, validate_vision_timeline


@pytest.mark.smoke
def test_demo_fixture_matches_contract(load_fixture):
    payload = {
        "rounds": load_fixture("demo/rounds.json"),
        "kills": load_fixture("demo/kills.json"),
        "grenades": load_fixture("demo/grenades.json"),
        "roster": load_fixture("demo/roster.json"),
    }

    assert validate_demo_artifacts(payload) == []


@pytest.mark.smoke
def test_phase2_fixture_matches_contract(load_fixture):
    payload = load_fixture("phase2/rounds_with_yolo.json")
    semantic = load_fixture("phase2/rounds_with_yolo_semantic.json")

    assert validate_vision_timeline(payload, semantic=semantic) == []
