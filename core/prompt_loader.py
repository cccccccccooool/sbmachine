"""从 Prompt/ 目录加载提示词文本。

被 sbmachine/commentary/style/cloud_prompts.py 运行时导入调用；
读取 Prompt/{name}.txt，供调用方做 .replace() 模板填充。

用法示例：
    from core.prompt_loader import load_prompt
    text = load_prompt("style_system_cloud")   # 加载 Prompt/style_system_cloud.txt
    filled = text.replace("{persona_hint}", persona)
"""
from __future__ import annotations

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROMPT_DIR = _PROJECT_ROOT / "Prompt"


def load_prompt(name: str) -> str:
    """读取 Prompt/{name}.txt 文件内容并返回去除首尾空白的字符串。

    Raises
    ------
    FileNotFoundError
        当 Prompt/{name}.txt 不存在时抛出，错误信息包含目录下可用的文件列表。
    """
    path = _PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}. Available: {[p.stem for p in _PROMPT_DIR.glob('*.txt')]}")
    return path.read_text(encoding="utf-8").strip()
