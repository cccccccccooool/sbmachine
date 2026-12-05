"""自动线包：整段与局号的自动识别。实验性、不稳定，仅供自动线使用。

包外只允许 `sbmachine/perception/runner.py` 的那一处延迟分发导入本包。
手工线（`runtime.workbench_line: true`）不经过本包任何代码：删掉本包
与那处分发分支，手工线的 `p2_handoff.json` 逐字节不变。
"""
