此目录存放 PCB 数据集、构建指标分布图与相关交付物。

================================================================
一、目录内容
================================================================
dataset_overall/          整体数据集（24193 块）的 5 张指标分布图
    dataset_M1_area.png        M1 PCB area
    dataset_M2_nets.png        M2 Number of Nets
    dataset_M3_pads.png        M3 Number of Pads
    dataset_M4_components.png  M4 Number of Components
    dataset_M5_layers.png      M5 Number of Layers

dataset_split/            划分后 10 组（test/val/b0-b7）对比图，每张 png 内含 10 个子图
    split_M1_area.png / split_M2_nets.png / split_M3_pads.png
    split_M4_comp.png / split_M5_layers.png

old_data/                 **归档的旧数据**（2026-12 之前用的 20 板子集，不再参与训练）
    kicad-native-batch/         16 块板的 .kicad_pcb（旧数据集）
    kicad-native-batch-vision/  20 张专家布局可视化图（生成脚本已删除）
    model_cache/                16 板 pkl 缓存（pcbnew 时代产物，纯文本解析的验证真值源）

数据集构建说明.md          筛选规则 R1-R8、构建指标 M1-M5、格子法划分、train/val/test 划分
README.txt                本说明


================================================================
二、在服务器上运行（无 KiCad 环境）
================================================================
所有分析脚本均为**纯文本 S-expression 解析**，不 import pcbnew、不读 KICAD_PATH。

--- 2.1 需要拷贝的代码 ---
dataset_utils/            6 个 .py，约 67 KB
utils/kicad_board_scan.py 58 KB（extract_pad_stats.py 依赖它的解析器与固定件判定）

依赖包：numpy、matplotlib（仅画图脚本需要）
    pip install numpy matplotlib

--- 2.2 运行时工作目录 ---
所有脚本的默认路径都是**相对路径**，必须在**仓库根目录**执行，例如：
    cd /path/to/PCB_RL
    python dataset_utils/select_dataset.py

--- 2.3 路径修改位置（服务器上必须改的地方） ---
[必改] dataset_utils/extract_pad_stats.py  第 32 行
       DEF_SRC = os.path.join("E:\\PCB_AI\\环境重构\\kicad-native-batch_extracted", "kicad-native-batch")
       → 改成服务器上的数据集根目录，例如：
       DEF_SRC = "/data/pcb_dataset"
       （或运行时不用默认值，显式传 --src /data/pcb_dataset）

[可选] dataset_utils/analyze_distribution.py  第 29、30 行
       DEF_SCAN / DEF_OUT    默认 result/kicad_board_scan/... 与 result/kicad_board_scan
       目录结构一致就不用改，否则用 --scan / --out 传参

[可选] dataset_utils/select_dataset.py  第 48-51 行
       DEF_SCAN / DEF_EXTRA / DEF_OUT / DEF_IMG
       目录结构一致就不用改，否则用 --scan / --extra / --out / --img-dir 传参

[可选] dataset_utils/plot_distributions.py  第 37-39 行
       DEF_SCAN / DEF_EXTRA / DEF_OUT

[注意] utils/kicad_board_scan.py  第 66 行
       _DEFAULT_KICAD_PATH = r"E:\Kicad"
       该常量**只在需要 pcbnew 的分支里用到**，纯文本路线不会触发，服务器上不用改

--- 2.4 中文显示（Linux 服务器） ---
matplotlib 默认找不到中文字体时，图里的中文会变成方块。
要么装一个中文字体（如 fonts-noto-cjk），要么接受方块；数据统计不受影响。

--- 2.5 执行顺序（最简写法：只传一个路径） ---
# 步骤 0（全量前必跑）：冒烟测试，7 项自检通过才上全量
python3 dataset_utils/smoke_scan_metrics.py <数据集根>
# 数据根下有 manifest.csv 时会自动发现并做交叉对拍

# 步骤 1：全量扫描（多进程 + 断点续跑；默认输出 result/scan_metrics）
python3 dataset_utils/scan_metrics.py <数据集根>
# 中断后重跑同一条命令即可续扫；--no-resume 才是从头来；--workers N 可指定进程数

# 步骤 2：按 R1-R5 筛选 + 统计 5 个指标 + 画图
python3 dataset_utils/select_dataset.py --scan result/scan_metrics/scan_all.json --extra result/scan_metrics/scan_extra.json

# 可选：分布分析与 7 条判据
python3 dataset_utils/analyze_distribution.py --scan result/scan_metrics/scan_all.json

--- 2.5b 老串行路线（兼容保留，慢约 30 倍，一般不用） ---
python -c "import sys;sys.path.insert(0,'.');from utils.kicad_board_scan import scan_dir;scan_dir('<数据集根>','result/kicad_board_scan')"
python dataset_utils/extract_pad_stats.py --src <数据集根>

--- 2.6 产物 ---
result/scan_metrics/scan_all.json      逐板全量指标（唯一事实来源）
result/scan_metrics/scan_extra.json    pad / 层数 / 单件最大 pad·net
result/scan_metrics/scan_metrics.jsonl 断点续跑记录（逐板一行，可删）
result/scan_metrics/scan_errors.jsonl  失败清单（正常应为空）
result/dataset/selection.json          逐板 R1-R5 判定结果（含剔除原因）
result/dataset/metrics_summary.md      5 个指标的上下界统计
data/dataset_M*.png                    5 张分布图
