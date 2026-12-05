"""pytest 冒烟配置：只回答"能否导入运行、链路是否接得上"。

这里不再按文件名映射业务 marker，也不再提供 fake 后端自动接线。
完整断言口径已退役；真实交付质量以实际跑通 `run.py` 的产物为准。
"""
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: 导入/配置/产物契约的冒烟检查")


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def load_fixture(fixtures_dir):
    def _load(name: str):
        path = fixtures_dir / name
        if path.suffix == ".jsonl":
            return [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
        return json.loads(path.read_text(encoding="utf-8-sig"))

    return _load
