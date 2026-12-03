"""数据集工具集（dataset_utils）。

统一存放与「数据集」相关的分析 / 提取 / 转换组件，与训练运行时（env/）解耦：
- 本包内的脚本**默认不 import env/、不 import pcbnew**，可在任何装了 Python 的机器上跑；
- 需要 KiCad DLL 的步骤必须显式声明（见各脚本 docstring 的「需 KiCad」标记）。

入口约定：每个脚本都能 `python dataset_utils/<name>.py --help` 独立运行。
"""
