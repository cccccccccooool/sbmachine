"""冒烟：主链模块能否导入，关键公开入口是否仍存在。

只回答"代码还能不能跑起来"，不断言任何业务语义。
"""
import importlib

import pytest

# 主链阶段入口所在的模块。少一个都意味着链路断开。
CHAIN_MODULES = [
    "core.config_loader",
    "sbmachine.run_all",
    "sbmachine.pipeline.preflight",
    "sbmachine.pipeline.context",
    "sbmachine.demo.jobs",
    "sbmachine.demo.preprocessing",
    "sbmachine.perception.runner",
    "sbmachine.commentary.facts.rule_facts",
    "sbmachine.commentary.style.style",
    "sbmachine.commentary.editing.llmc",
    "sbmachine.media.synthesize",
    "sbmachine.media.mux",
    "sbmachine.runtime.artifacts",
    "sbmachine.runtime.services",
]

# 编排实际调用的公开符号：改名/删除即链路断。
CHAIN_SYMBOLS = {
    "sbmachine.run_all": ["run_all"],
    "sbmachine.pipeline.preflight": [
        "enabled_phases",
        "preflight_config",
        "validate_content_options_package",
        "validate_render_package",
    ],
    "sbmachine.pipeline.stage_contracts": [
        "validate_demo_artifacts",
        "validate_vision_timeline",
    ],
    "sbmachine.demo.preprocessing": ["run_preprocess_slice"],
    "sbmachine.perception.runner": ["run_phase2"],
    "sbmachine.commentary.editing.llmc": ["run_phase3c"],
    "sbmachine.media.synthesize": ["synthesize_content_options"],
    "sbmachine.media.mux": ["mux_rounds"],
    "core.config_loader": ["load_config"],
}


@pytest.mark.smoke
@pytest.mark.parametrize("module_name", CHAIN_MODULES)
def test_chain_module_imports(module_name):
    importlib.import_module(module_name)


@pytest.mark.smoke
def test_chain_entrypoints_exist():
    missing = []
    for module_name, symbols in CHAIN_SYMBOLS.items():
        module = importlib.import_module(module_name)
        for symbol in symbols:
            if not hasattr(module, symbol):
                missing.append(f"{module_name}.{symbol}")
    assert missing == [], f"主链入口缺失: {missing}"
