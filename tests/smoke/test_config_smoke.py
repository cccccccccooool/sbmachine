"""冒烟：配置能否加载、阶段编排能否算出启用阶段。

只检查结构接通，不校验具体数值（数值属于真实运行验收）。
"""
import pytest

from core.config_loader import load_config
from sbmachine.pipeline.preflight import enabled_phases, preflight_config

CONFIG_DIR = "config/"

# 编排依赖的顶层配置段；缺段说明配置结构已改而代码没跟上。
REQUIRED_SECTIONS = ["phases", "paths", "runtime", "semantic", "yolo"]


@pytest.mark.smoke
def test_config_loads_and_has_required_sections():
    config = load_config(CONFIG_DIR)
    missing = [name for name in REQUIRED_SECTIONS if name not in config]
    assert missing == [], f"配置缺少段落: {missing}"


@pytest.mark.smoke
def test_enabled_phases_is_ordered_and_known():
    config = load_config(CONFIG_DIR)
    phases = enabled_phases(config)
    assert isinstance(phases, list)
    known = {
        "demo_parse", "video_marking", "preprocess_slice", "phase2",
        "phase3a", "phase3b", "phase3c", "phase4a", "phase4b",
    }
    unknown = [name for name in phases if name not in known]
    assert unknown == [], f"出现未登记阶段: {unknown}"


@pytest.mark.smoke
def test_preflight_reports_structure():
    config = load_config(CONFIG_DIR)
    report = preflight_config(config, root=".")
    for key in ("config_valid", "enabled_phases", "required_inputs", "errors"):
        assert key in report, f"preflight 报告缺少 {key}"
    for item in report["required_inputs"]:
        assert {"name", "path", "exists"} <= set(item), f"必需输入条目结构异常: {item}"
