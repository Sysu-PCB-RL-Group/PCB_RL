"""数据集四项基础指标的分布图（元器件数 / pad 数 / net 数 / 铜层数）。

数据来源（都是纯文本解析产物，**不需要 KiCad**）：
  --scan   `result/kicad_board_scan/scan_all.json`（元器件数 / net 数）
  --extra  `result/kicad_board_scan/scan_extra.json`（pad 数 / 铜层数）

每张图叠两组：
  灰 = 全部 436 块；蓝 = 通过全部硬条件的 166 块（可用候选）。
重尾指标（元器件数 / pad 数 / net 数）用对数横轴；值为 0 的板在对数轴上无法显示，
单独在图上标注块数（不丢数据）。铜层数是离散值，用对数纵轴的柱状图。

用法：
  python dataset_utils/plot_distributions.py                # 输出到 data/
  python dataset_utils/plot_distributions.py --out-dir xxx
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib                      # noqa: E402
matplotlib.use("Agg")                  # 无界面后端（脚本/服务器可用）
import matplotlib.pyplot as plt        # noqa: E402

from dataset_utils.analyze_distribution import (  # noqa: E402
    _merge_extra,
    load_rows,
    recompute_flags,
)

DEF_SCAN = os.path.join("result", "kicad_board_scan", "scan_all.json")
DEF_EXTRA = os.path.join("result", "kicad_board_scan", "scan_extra.json")
DEF_OUT = "data"

C_ALL = "#9E9E9E"      # 全部板（灰）
C_PASS = "#1E88E5"     # 可用板（蓝）
C_LINE = "#D32F2F"


def setup_font() -> None:
    """按「最通用优先」的顺序探测中文字体（Linux / Windows / macOS 都覆盖）。

    顺序：Noto Sans CJK（Linux 最常见）→ 文泉驿 → 雅黑 / 黑体（Windows）
          → PingFang（macOS）→ DejaVu Sans（无中文兜底，缺失时中文显示为方块）。
    """
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC", "Noto Sans SC",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "Microsoft YaHei", "SimHei",
        "PingFang SC", "Heiti SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    v = sorted(vals)
    n = len(v)
    if not n:
        return {}
    def q(p: float) -> float:
        return v[min(n - 1, int(round(p * (n - 1))))]
    return {"n": n, "min": v[0], "p50": q(.5), "p90": q(.9), "max": v[-1],
            "mean": sum(v) / n}


def _hist_panel(ax, all_vals, pass_vals, title: str, xlabel: str,
                logx: bool = True, bins: int = 28) -> None:
    """重尾指标：对数横轴直方图 + 双组叠加 + 中位数线。"""
    a_pos = [x for x in all_vals if x > 0]
    p_pos = [x for x in pass_vals if x > 0]
    a_zero = len(all_vals) - len(a_pos)
    p_zero = len(pass_vals) - len(p_pos)

    if logx:
        lo = min(a_pos) if a_pos else 1
        hi = max(a_pos) if a_pos else 10
        import math
        lo_e = math.log10(max(lo, 0.9))
        hi_e = math.log10(max(hi, lo * 1.01))
        edges = [10 ** (lo_e + (hi_e - lo_e) * i / bins) for i in range(bins + 1)]
    else:
        edges = bins

    ax.hist(a_pos, bins=edges, color=C_ALL, alpha=.55, edgecolor="white",
            linewidth=.4, label=f"全部 {len(all_vals)} 块")
    if p_pos:
        ax.hist(p_pos, bins=edges, color=C_PASS, alpha=.62, edgecolor="white",
                linewidth=.4, label=f"可用（通过硬条件）{len(pass_vals)} 块")

    sa = _stats(all_vals)
    sp = _stats(pass_vals)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("板数", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(alpha=.25, linestyle="--", linewidth=.6)
    ax.set_axisbelow(True)
    if sa.get("p50"):
        ax.axvline(sa["p50"], color=C_LINE, linestyle="--", linewidth=1.2,
                   label=f"全部中位数 {sa['p50']:.0f}")

    txt = (f"全部 {len(all_vals)} 块：min {sa.get('min', 0):.0f} / p50 {sa.get('p50', 0):.0f} / "
           f"p90 {sa.get('p90', 0):.0f} / max {sa.get('max', 0):.0f}"
           f"      可用 {len(pass_vals)} 块：min {sp.get('min', 0):.0f} / p50 {sp.get('p50', 0):.0f} / "
           f"p90 {sp.get('p90', 0):.0f} / max {sp.get('max', 0):.0f}")
    if a_zero or p_zero:
        txt += f"\n注意：值为 0 的板不在对数轴上（全部 {a_zero} 块 / 可用 {p_zero} 块）"
    ax.legend(loc="upper right", fontsize=8.5, framealpha=.9)
    return txt


def _layer_panel(ax, all_vals: Sequence[int], pass_vals: Sequence[int]) -> None:
    """铜层数：离散柱状图（纵轴对数，因为 2 层占绝大多数）。"""
    def count(vals):
        d: Dict[int, int] = {}
        for v in vals:
            d[v] = d.get(v, 0) + 1
        return d
    ca, cp = count(all_vals), count(pass_vals)
    keys = sorted(set(ca) | set(cp))
    import numpy as np
    x = np.arange(len(keys))
    w = .38
    ax.bar(x - w / 2, [ca.get(k, 0) for k in keys], w, color=C_ALL, alpha=.75,
           edgecolor="white", label=f"全部 {len(all_vals)} 块")
    ax.bar(x + w / 2, [cp.get(k, 0) for k in keys], w, color=C_PASS, alpha=.85,
           edgecolor="white", label=f"可用 {len(pass_vals)} 块")
    for i, k in enumerate(keys):
        va, vp = ca.get(k, 0), cp.get(k, 0)
        if va:
            ax.text(x[i] - w / 2, va, str(va), ha="center", va="bottom", fontsize=8)
        if vp:
            ax.text(x[i] + w / 2, vp, str(vp), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k} 层" for k in keys])
    ax.set_yscale("log")
    ax.set_ylabel("板数（对数）", fontsize=11)
    ax.set_xlabel("铜层数", fontsize=11)
    ax.set_title("铜层数分布", fontsize=13, fontweight="bold")
    ax.grid(alpha=.25, linestyle="--", linewidth=.6, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)
    n_multi = sum(v for k, v in cp.items() if k > 2)
    return (f"可用板中多层（>2 层）{n_multi} 块；现有 PcbModel 只覆盖 F/B 两层，内层铜不建模")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="数据集四项指标分布图")
    ap.add_argument("--scan", default=DEF_SCAN)
    ap.add_argument("--extra", default=DEF_EXTRA)
    ap.add_argument("--out-dir", default=DEF_OUT)
    ap.add_argument("--movable-min", type=int, default=None,
                    help="覆盖可动元件数下限（默认沿用扫描阈值 5）")
    ap.add_argument("--movable-max", type=int, default=None,
                    help="覆盖可动元件数上限；0 = 不限上限（默认沿用扫描阈值 100）")
    ap.add_argument("--ignore", nargs="*", default=[],
                    choices=["ok_rect", "ok_conv", "ok_net", "ok_range"],
                    help="整条忽略某项硬条件")
    args = ap.parse_args(argv)

    if not os.path.exists(args.scan):
        print(f"[plot] 找不到 {args.scan}；先跑扫描阶段")
        return 2
    meta, rows = load_rows(args.scan)
    rows, hit = _merge_extra(rows, args.extra)
    if not hit:
        print(f"[plot] 未合并到补充字段（{args.extra}），pad/层数图会缺数据")
    recompute_flags(rows, ignore=args.ignore, movable_min=args.movable_min,
                    movable_max=args.movable_max, meta=meta)
    passed = [r for r in rows if r.get("pass")]
    print(f"[plot] 全部 {len(rows)} 块｜可用 {len(passed)} 块｜合并补充字段 {hit} 块")

    setup_font()
    os.makedirs(args.out_dir, exist_ok=True)

    def col(rs, key):
        return [float(r.get(key) or 0) for r in rs]

    panels = [
        ("dataset_dist_components.png", "元器件数分布（footprint 总数，含固定件）",
         "元器件数（个）", col(rows, "fp_total"), col(passed, "fp_total"), True),
        ("dataset_dist_pads.png", "pad / 引脚数分布（整板焊盘总数）",
         "pad 数（个）", col(rows, "pad_total"), col(passed, "pad_total"), True),
        ("dataset_dist_nets.png", "net 数分布（整板去重网络数）",
         "net 数（条）", col(rows, "net_total"), col(passed, "net_total"), True),
    ]

    made: List[str] = []
    for fname, title, xlabel, av, pv, logx in panels:
        if not av:
            print(f"[plot] 跳过 {fname}（没有数据）")
            continue
        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        note = _hist_panel(ax, av, pv, title, xlabel, logx=logx)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.text(.5, .015, note, ha="center", va="bottom", fontsize=8.2,
                 bbox=dict(boxstyle="round,pad=.4", fc="#FAFAFA", ec="#BDBDBD"))
        p = os.path.join(args.out_dir, fname)
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
        print(f"[plot] 写出 {p}")

    # 铜层数
    la = [int(r.get("copper_layer_count") or 0) for r in rows]
    lp = [int(r.get("copper_layer_count") or 0) for r in passed]
    if any(la):
        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        note = _layer_panel(ax, la, lp)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.text(.5, .015, note, ha="center", va="bottom", fontsize=8.2, color="#B71C1C",
                 bbox=dict(boxstyle="round,pad=.4", fc="#FAFAFA", ec="#BDBDBD"))
        p = os.path.join(args.out_dir, "dataset_dist_layers.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
        print(f"[plot] 写出 {p}")
    else:
        print("[plot] 跳过层数图（没有 copper_layer_count 数据）")

    print(f"[plot] 共 {len(made)} 张图，输出目录 {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
