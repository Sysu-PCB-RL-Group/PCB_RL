"""把划分后的 10 个组（test / val / b0–b7）画成「一张图 10 个子图」的对比图。

每个构建指标产出 **一张 png**，图内是 2×5 网格，每格一个组：
  - 灰色宽柱 = 全集 24193 块的分布（基准背景）
  - 彩色窄柱 = 该组的分布
  - 10 个子图共享 x/y 轴，便于直接比形状

用法：
  python dataset_utils/plot_split_distributions.py --out-dir data/dataset_split
  python dataset_utils/plot_split_distributions.py --layout 5x2    # 换成 5 行 2 列
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import numpy as np                     # noqa: E402

DEF_SCAN = os.path.join("result", "scan30k", "scan_all.json")
DEF_SELECT = os.path.join("result", "dataset_final", "selection.json")
DEF_SPLIT = os.path.join("result", "split_85_5_10", "splits.json")
DEF_OUT = os.path.join("data", "dataset_split")

C_ALL = "#BDBDBD"
C_TEST = "#D32F2F"
C_VAL = "#F57C00"
BATCH_CMAP = plt.get_cmap("Blues")

METRICS = [
    ("M1_area", "M1", "PCB area", "板面积", "mm²", True),
    ("M2_nets", "M2", "Number of Nets", "网络数", "条", True),
    ("M3_pads", "M3", "Number of Pads", "焊盘数", "个", True),
    ("M4_comp", "M4", "Number of Components", "元件数", "个", True),
    ("M5_layers", "M5", "Number of Layers", "铜层数", "层", False),
]

# 展示上限（超出并入末档），沿用 PCBBench 颗粒度但放宽尾部
X_MAX = {"M1_area": 20000.0, "M2_nets": 300.0, "M3_pads": 1500.0, "M4_comp": 300.0}

GROUP_ORDER = ["test", "val"] + [f"b{i}" for i in range(8)]


def metric_of(r: Dict[str, Any]) -> Dict[str, float]:
    return {
        "M1_area": float(r.get("bbox_w_mm") or 0) * float(r.get("bbox_h_mm") or 0),
        "M2_nets": float(r.get("net_total") or 0),
        "M3_pads": float(r.get("pad_total") or 0),
        "M4_comp": float(r.get("fp_total") or 0),
        "M5_layers": float(r.get("copper_layer_count") or 0),
    }


def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def group_color(g: str) -> str:
    if g == "test":
        return C_TEST
    if g == "val":
        return C_VAL
    i = int(g[1:]) if g[1:].isdigit() else 0
    return BATCH_CMAP(0.35 + 0.6 * i / 7)


def shares(vals: Sequence[float], lo: float, hi: float, nbins: int) -> np.ndarray:
    """等宽分箱占比（%），> hi 并入最后一箱。返回长度 nbins+1。"""
    w = (hi - lo) / nbins
    counts = np.zeros(nbins + 1)
    for v in vals:
        if v > hi:
            counts[nbins] += 1
        else:
            i = int((v - lo) / w) if w > 0 else 0
            counts[min(max(i, 0), nbins - 1)] += 1
    return counts / max(len(vals), 1) * 100


def draw_continuous(key: str, short: str, full: str, cn: str, unit: str,
                    grouped: Dict[str, List[float]], all_vals: List[float],
                    out_path: str, rows: int, cols: int) -> None:
    lo, hi, nb = 0.0, X_MAX[key], 24
    w = (hi - lo) / nb
    centers = np.array([lo + (i + .5) * w for i in range(nb)])
    over_x = hi + w * .5
    base = shares(all_vals, lo, hi, nb)

    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.5 * rows),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes).ravel()
    for ax, g in zip(axes, GROUP_ORDER):
        vals = grouped.get(g, [])
        sh = shares(vals, lo, hi, nb)
        # 全集背景（宽灰柱）
        ax.bar(centers, base[:-1], width=w * .92, color=C_ALL, alpha=.75, zorder=1)
        ax.bar([over_x], [base[-1]], width=w * .92, color=C_ALL, alpha=.75, zorder=1)
        # 该组（窄彩柱）
        c = group_color(g)
        ax.bar(centers, sh[:-1], width=w * .45, color=c, alpha=.95, zorder=2)
        ax.bar([over_x], [sh[-1]], width=w * .45, color=c, alpha=.95, zorder=2)
        ax.set_title(f"{g}　n={len(vals)}", fontsize=11, fontweight="bold", color=c)
        ax.grid(alpha=.2, ls="--", lw=.5, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    for ax in axes[len(GROUP_ORDER):]:
        ax.set_visible(False)

    fig.suptitle(f"{short} {full} 分布 · 10 组对比（{cn}）　"
                 f"灰柱=全集 {len(all_vals)} 块基准，彩柱=该组", fontsize=15, fontweight="bold")
    fig.supxlabel(f"{full}（{cn}，{unit}）　末档为 \">{hi:g}\" 汇总", fontsize=12)
    fig.supylabel("该档占比（%）", fontsize=12)
    fig.tight_layout(rect=(0.01, 0.03, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def draw_layers(grouped: Dict[str, List[float]], all_vals: List[float],
                out_path: str, rows: int, cols: int) -> None:
    keys = sorted({int(v) for v in all_vals})
    x = np.arange(len(keys))
    tot_all = max(len(all_vals), 1)
    base = [100 * sum(1 for v in all_vals if int(v) == k) / tot_all for k in keys]

    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.5 * rows),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes).ravel()
    for ax, g in zip(axes, GROUP_ORDER):
        vals = grouped.get(g, [])
        tot = max(len(vals), 1)
        sh = [100 * sum(1 for v in vals if int(v) == k) / tot for k in keys]
        ax.bar(x, base, width=.72, color=C_ALL, alpha=.75, zorder=1)
        ax.bar(x, sh, width=.38, color=group_color(g), alpha=.95, zorder=2)
        for i, k in enumerate(keys):
            if sh[i] >= 1:
                ax.text(x[i], sh[i], f"{sh[i]:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{g}　n={len(vals)}", fontsize=11, fontweight="bold", color=group_color(g))
        ax.grid(alpha=.2, ls="--", lw=.5, axis="y")
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}" for k in keys], fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(GROUP_ORDER):]:
        ax.set_visible(False)

    fig.suptitle(f"M5 Number of Layers 分布 · 10 组对比（铜层数）　"
                 f"灰柱=全集 {len(all_vals)} 块基准，彩柱=该组", fontsize=15, fontweight="bold")
    fig.supxlabel("铜层数（层）", fontsize=12)
    fig.supylabel("该档占比（%）", fontsize=12)
    fig.tight_layout(rect=(0.01, 0.03, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="10 组分布对比（一张图 10 个子图）")
    ap.add_argument("--scan", default=DEF_SCAN)
    ap.add_argument("--select", default=DEF_SELECT)
    ap.add_argument("--split", default=DEF_SPLIT)
    ap.add_argument("--out-dir", default=DEF_OUT)
    ap.add_argument("--layout", default="2x5", help="子图布局，如 2x5 或 5x2")
    args = ap.parse_args(argv)

    try:
        rows, cols = (int(x) for x in args.layout.lower().split("x"))
        assert rows * cols >= len(GROUP_ORDER)
    except Exception:
        ap.error("--layout 需形如 2x5 / 5x2，且格子数 ≥ 10")

    for p in (args.scan, args.select, args.split):
        if not os.path.exists(p):
            print(f"[plot] 找不到 {p}")
            return 2
    with open(args.scan, "r", encoding="utf-8") as fh:
        scan_rows = json.load(fh)["rows"]
    with open(args.select, "r", encoding="utf-8") as fh:
        sel = json.load(fh)["boards"]
    with open(args.split, "r", encoding="utf-8") as fh:
        splits = json.load(fh)["boards"]

    keep = {x["rel"] for x in sel if x.get("verdict") == "keep"}
    split_of = {b["rel"]: b["split"] for b in splits}
    rows_all = [r for r in scan_rows if r["rel"] in keep]
    mets = {r["rel"]: metric_of(r) for r in rows_all}

    os.makedirs(args.out_dir, exist_ok=True)
    setup_font()
    made: List[str] = []
    for key, short, full, cn, unit, continuous in METRICS:
        grouped: Dict[str, List[float]] = {}
        for r in rows_all:
            g = split_of.get(r["rel"])
            if g:
                grouped.setdefault(g, []).append(mets[r["rel"]][key])
        all_vals = [mets[r["rel"]][key] for r in rows_all]
        p = os.path.join(args.out_dir, f"split_{key}.png")
        if continuous:
            draw_continuous(key, short, full, cn, unit, grouped, all_vals, p, rows, cols)
        else:
            draw_layers(grouped, all_vals, p, rows, cols)
        made.append(p)
        print(f"[plot] {p}")
    print(f"[plot] 共 {len(made)} 张（每张 {rows}×{cols} 子图），输出 {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
