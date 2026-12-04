"""按《data/数据集构建说明.md》的 R1–R5 筛选数据集，并统计 5 个构建指标。

筛选规则（实现口径与文档逐条对应）：
  R1 无任何 net        → 整板 net 总数 = 0
  R2 重复 PCB          → 排除 .history 备份；再按几何指纹全库去重（保留路径序第一块）
  R3 完全不需要布线    → 没有任何被 ≥2 个元件连接的 net（net_ge2_cnt = 0）
  R4 板框近似矩形      → 必须存在 Edge.Cuts 且 rect_ratio ≥ 阈值（默认 0.75）
  R5 至少一个可摆放元件 → 非固定件数 ≥ 1（且该件有连 net 的 pad，即扫描口径的 movable_cnt）

构建指标（M1–M5）：
  M1 PCB area          bbox_w × bbox_h (mm²)
  M2 Number of Nets    net_total
  M3 Number of Pads    pad_total
  M4 Number of Components fp_total
  M5 Number of Layers  copper_layer_count

输入（纯文本解析产物，**不需要 KiCad**）：
  result/kicad_board_scan/scan_all.json + scan_extra.json

输出：
  result/dataset/selection.json        逐板判定结果（含剔除原因）与 5 指标
  result/dataset/metrics_summary.md    5 指标统计 + 上下界
  data/dataset_M*_*.png                5 张分布图

用法：
  python dataset_utils/select_dataset.py                     # 默认阈值
  python dataset_utils/select_dataset.py --rect-min 0.8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402

from dataset_utils.analyze_distribution import _merge_extra, load_rows  # noqa: E402

DEF_SCAN = os.path.join("result", "kicad_board_scan", "scan_all.json")
DEF_EXTRA = os.path.join("result", "kicad_board_scan", "scan_extra.json")
DEF_OUT = os.path.join("result", "dataset")
DEF_IMG = "data"

C_ALL = "#BDBDBD"
C_SEL = "#2E7D32"
C_BOUND = "#D32F2F"

# 指标：(键, 短名, 全名, 中文, 单位)
METRICS: List[Tuple[str, str, str, str, str]] = [
    ("area", "M1", "PCB area", "板面积", "mm²"),
    ("nets", "M2", "Number of Nets", "网络数", "条"),
    ("pads", "M3", "Number of Pads", "焊盘数", "个"),
    ("components", "M4", "Number of Components", "元件数", "个"),
    ("layers", "M5", "Number of Layers", "铜层数", "层"),
]

# ===================== R6-R8 可用性阈值（Owner 2026-12-04 拍定） =====================
# R6 可动件数区间：下限剔「摆不出布局」的极小件，上限控 episode 步数
MOVABLE_LO = 5
MOVABLE_HI = 300
# R7 板框外接矩形面积上限（mm²）：只用来挡坐标错乱的坏板（实测 p99 = 17808）
AREA_MAX_MM2 = 40000.0
# R8 铜层数区间：实测无内层元件，2-4 层对布局任务完全同构；6 层以上多为可疑导出
LAYER_LO = 2
LAYER_HI = 4


# 分箱颗粒度：沿用 PCBBench 的固定箱宽（lo, 箱宽 w, 截断值 cap），超过 cap 的并入末档 ">cap"
# 每张图统一约 10 档 + 1 个溢出档；nets / pads 的 cap 比 PCBBench 调高（他们的数据尾部比我们短）
BIN_CFG: Dict[str, Tuple[float, float, float]] = {
    "area": (0.0, 1000.0, 10000.0),
    "nets": (0.0, 30.0, 300.0),
    "pads": (0.0, 150.0, 1500.0),
    "components": (0.0, 20.0, 200.0),
}


def metric_of(row: Dict[str, Any]) -> Dict[str, float]:
    return {
        "area": float(row.get("bbox_w_mm") or 0) * float(row.get("bbox_h_mm") or 0),
        "nets": float(row.get("net_total") or 0),
        "pads": float(row.get("pad_total") or 0),
        "components": float(row.get("fp_total") or 0),
        "layers": float(row.get("copper_layer_count") or 0),
    }


def _q(vals: Sequence[float], p: float) -> float:
    v = sorted(vals)
    if not v:
        return float("nan")
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def _fingerprint(r: Dict[str, Any]) -> str:
    """几何指纹：用于 R2 全库去重。字段足够多 ⇒ 不同板撞车概率可忽略。"""
    parts = [
        int(r.get("fp_total") or 0),
        int(r.get("fixed_cnt") or 0),
        int(r.get("movable_cnt") or 0),
        int(r.get("net_total") or 0),
        int(r.get("net_ge2_cnt") or 0),
        int(r.get("pad_total") or 0),
        int(r.get("vias") or 0),
        int(r.get("tracks") or 0),
        round(float(r.get("rect_ratio") or 0), 4),
        round(float(r.get("bbox_w_mm") or 0), 2),
        round(float(r.get("bbox_h_mm") or 0), 2),
    ]
    return "|".join(str(p) for p in parts)


def apply_rules(rows: List[Dict[str, Any]], rect_min: float,
                movable_lo: int = MOVABLE_LO, movable_hi: int = MOVABLE_HI,
                area_max: float = AREA_MAX_MM2,
                layer_lo: int = LAYER_LO, layer_hi: int = LAYER_HI
                ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """逐条应用 R1–R8，返回 (带判定结果的 rows, 每条规则剔除数)。"""
    rej = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0,
           "R6": 0, "R7": 0, "R8": 0}

    # R2 前置：先排除 .history 历史备份目录（KiCad 自动生成，非独立设计）
    hist = [r for r in rows if ".history" in (r.get("rel") or "")]
    for r in hist:
        r["verdict"] = "reject"
        r["reason"] = "R2 重复 PCB（.history 历史备份）"
        rej["R2"] += 1

    # R2 去重：全库几何指纹，保留路径序第一块
    seen: Dict[str, str] = {}
    for r in sorted(rows, key=lambda x: x.get("rel") or ""):
        if r.get("verdict") == "reject":
            continue
        fp = _fingerprint(r)
        if fp in seen:
            r["verdict"] = "reject"
            r["reason"] = f"R2 重复 PCB（与 {seen[fp]} 几何完全一致）"
            rej["R2"] += 1
        else:
            seen[fp] = r.get("rel") or ""

    # 注意：fn 一律是「**通过**条件」（返回 True 表示保留），下面用 `if not fn(r)` 剔除
    checks = [
        ("R1", "无任何 net", lambda r: int(r.get("net_total") or 0) > 0),
        ("R3", "完全不需要布线", lambda r: int(r.get("net_ge2_cnt") or 0) > 0),
        ("R4", "板框近似矩形", lambda r: bool(r.get("has_edge_cuts"))
            and float(r.get("rect_ratio") or 0) >= rect_min),
        ("R5", "至少一个可摆放元件", lambda r: int(r.get("movable_cnt") or 0) >= 1),
        ("R6", "可动件数区间", lambda r: movable_lo <= int(r.get("movable_cnt") or 0) <= movable_hi),
        ("R7", "面积上限", lambda r: (float(r.get("bbox_w_mm") or 0)
                                    * float(r.get("bbox_h_mm") or 0)) <= area_max),
        ("R8", "铜层数区间", lambda r: layer_lo <= int(r.get("copper_layer_count") or 0) <= layer_hi),
    ]
    for rid, name, fn in checks:
        for r in rows:
            if r.get("verdict") == "reject":
                continue
            if not fn(r):
                r["verdict"] = "reject"
                r["reason"] = f"{rid} {name}"
                rej[rid] += 1

    for r in rows:
        r.setdefault("verdict", "keep")
        r["metrics"] = metric_of(r)
    return rows, rej


def bucketize(vals: Sequence[float], lo: float, w: float, n: int, cap: float) -> List[int]:
    """线性等宽分箱计数；`> cap` 的一律并入最后一档（溢出档）。"""
    counts = [0] * (n + 1)
    for v in vals:
        if v > cap:
            counts[n] += 1
            continue
        i = int(math.floor((v - lo) / w)) if w > 0 else 0
        counts[max(0, min(n - 1, i))] += 1
    return counts


def _thin_labels(labels: List[str], max_show: int = 16) -> List[str]:
    """标签过密时稀疏显示（保留首尾）。"""
    if len(labels) <= max_show:
        return labels
    step = int(math.ceil(len(labels) / max_show))
    return [s if (i % step == 0 or i == len(labels) - 1) else ""
            for i, s in enumerate(labels)]


def draw_hist(vals: Sequence[float], all_vals: Sequence[float], title: str,
              xlabel: str, unit: str, path: str,
              lo: float, w: float, cap: float) -> None:
    """单指标分布图（**线性等宽分箱**，箱宽沿用 PCBBench）：灰 = 全量，绿 = 选中。"""
    import numpy as np
    pos = [v for v in vals if v is not None]
    apos = [v for v in all_vals if v is not None]
    if not pos:
        return

    n = max(1, int(round((cap - lo) / w)))
    c_all = bucketize(apos, lo, w, n, cap)
    c_sel = bucketize(pos, lo, w, n, cap)

    x = np.arange(n + 1)
    bw = .38
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.bar(x - bw / 2, c_all, bw, color=C_ALL, alpha=.8, edgecolor="white",
           linewidth=.4, label=f"全部 {len(all_vals)} 块")
    ax.bar(x + bw / 2, c_sel, bw, color=C_SEL, alpha=.9, edgecolor="white",
           linewidth=.4, label=f"入选数据集 {len(vals)} 块")

    labels = [f"{lo + i * w:g}" for i in range(n)] + [f">{cap:g}"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_xlim(-.7, n + .7)

    mn, mx = min(pos), max(pos)
    p5, p50, p95 = _q(pos, .05), _q(pos, .5), _q(pos, .95)

    def xi(v: float) -> float:
        """数值 → x 轴位置（箱索引；> cap 的落到溢出档）。"""
        if v > cap:
            return float(n)
        return max(-.45, min(n - .55, (v - lo) / w - .5))

    ax.axvline(xi(mn), color=C_BOUND, ls="--", lw=1.2, label=f"下界 min = {mn:g}")
    ax.axvline(xi(p5), color="#FB8C00", ls=":", lw=1.1, label=f"p5 = {p5:g}")
    ax.axvline(xi(p50), color="#1565C0", ls="-.", lw=1.1, label=f"中位 p50 = {p50:g}")
    ax.axvline(xi(p95), color="#FB8C00", ls=":", lw=1.1, label=f"p95 = {p95:g}")
    if mx <= cap:
        ax.axvline(xi(mx), color=C_BOUND, ls="--", lw=1.2, label=f"上界 max = {mx:g}")

    ax.set_xlabel(f'{xlabel}　线性刻度，箱宽 {w:g}；末档 ">{cap:g}" 为溢出汇总', fontsize=10)
    ax.set_ylabel("板数", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(alpha=.22, ls="--", lw=.6, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=.92)

    over = c_sel[n]
    note = (f"入选 {len(vals)} 块：min {mn:g} / p5 {p5:g} / p50 {p50:g} / p95 {p95:g} / max {mx:g}"
            + (f"　|　>{cap:g} 的 {over} 块并入末档" if over else ""))
    fig.tight_layout(rect=(0, .075, 1, 1))
    fig.text(.5, .012, note, ha="center", va="bottom", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=.4", fc="#FAFAFA", ec="#BDBDBD"))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_layers(vals: Sequence[float], all_vals: Sequence[float], path: str) -> None:
    def cnt(vs):
        d: Dict[int, int] = {}
        for v in vs:
            d[int(v)] = d.get(int(v), 0) + 1
        return d
    ca, cs = cnt(all_vals), cnt(vals)
    keys = sorted(set(ca) | set(cs))
    import numpy as np
    x = np.arange(len(keys))
    w = .38
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.bar(x - w / 2, [ca.get(k, 0) for k in keys], w, color=C_ALL, alpha=.75,
           edgecolor="white", label=f"全部 {len(all_vals)} 块")
    ax.bar(x + w / 2, [cs.get(k, 0) for k in keys], w, color=C_SEL, alpha=.85,
           edgecolor="white", label=f"入选数据集 {len(vals)} 块")
    for i, k in enumerate(keys):
        for off, d in ((-w / 2, ca), (w / 2, cs)):
            n = d.get(k, 0)
            if n:
                ax.text(x[i] + off, n, str(n), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}" for k in keys])
    ax.set_xlabel("铜层数（层）· 线性刻度", fontsize=11)
    ax.set_ylabel("板数", fontsize=11)
    ax.set_title("M5 Number of Layers 分布（铜层数）", fontsize=13, fontweight="bold")
    ax.grid(alpha=.22, ls="--", lw=.6, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.text(.5, .012, f"入选 {len(vals)} 块：最小 {min(vals):g} 层 / 最大 {max(vals):g} 层",
             ha="center", va="bottom", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=.4", fc="#FAFAFA", ec="#BDBDBD"))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="按 R1–R5 筛选数据集并统计 5 个构建指标")
    ap.add_argument("--scan", default=DEF_SCAN)
    ap.add_argument("--extra", default=DEF_EXTRA)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--img-dir", default=DEF_IMG)
    ap.add_argument("--rect-min", type=float, default=0.75,
                    help="R4 的矩形度阈值（默认 0.75）")
    ap.add_argument("--movable-lo", type=int, default=MOVABLE_LO,
                    help=f"R6 可动件数下限（默认 {MOVABLE_LO}）")
    ap.add_argument("--movable-hi", type=int, default=MOVABLE_HI,
                    help=f"R6 可动件数上限（默认 {MOVABLE_HI}）")
    ap.add_argument("--area-max", type=float, default=AREA_MAX_MM2,
                    help=f"R7 板框外接矩形面积上限 mm²（默认 {AREA_MAX_MM2:.0f}）")
    ap.add_argument("--layer-lo", type=int, default=LAYER_LO,
                    help=f"R8 铜层数下限（默认 {LAYER_LO}）")
    ap.add_argument("--layer-hi", type=int, default=LAYER_HI,
                    help=f"R8 铜层数上限（默认 {LAYER_HI}）")
    args = ap.parse_args(argv)

    if not os.path.exists(args.scan):
        print(f"[select] 找不到 {args.scan}")
        return 2
    meta, rows = load_rows(args.scan)
    rows, hit = _merge_extra(rows, args.extra)
    if not hit:
        print(f"[select] 未合并补充字段（{args.extra}），M3/M5 会缺失")
    total = len(rows)

    rows, rej = apply_rules(rows, args.rect_min, args.movable_lo, args.movable_hi,
                            args.area_max, args.layer_lo, args.layer_hi)
    kept = [r for r in rows if r.get("verdict") == "keep"]
    print(f"[select] 全量 {total}｜入选 {len(kept)}｜剔除 {total - len(kept)}")
    for k in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
        print(f"        {k} 剔除 {rej[k]} 块")

    # ---- 落盘 selection.json ----
    os.makedirs(args.out, exist_ok=True)
    sel_path = os.path.join(args.out, "selection.json")
    payload = {
        "meta": {"total": total, "kept": len(kept), "rejected": total - len(kept),
                 "rect_min": args.rect_min, "rejected_by": rej,
                 "source_scan": os.path.abspath(args.scan)},
        "boards": [
            {"rel": r.get("rel"), "board": (r.get("rel") or "").replace("/", os.sep).split(os.sep)[0],
             "verdict": r.get("verdict"), "reason": r.get("reason", ""), **r["metrics"]}
            for r in rows
        ],
    }
    with open(sel_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    # ---- 5 指标统计 + 上下界 ----
    all_vals = {k: [metric_of(r)[k] for r in rows] for k, *_ in METRICS}
    sel_vals = {k: [metric_of(r)[k] for r in kept] for k, *_ in METRICS}

    lines = ["# 数据集构建指标统计\n",
             f"- 全量 **{total}** 块｜入选 **{len(kept)}** 块｜剔除 **{total - len(kept)}** 块",
             f"- R1 无任何 net 剔除 {rej['R1']}｜R2 重复剔除 {rej['R2']}｜"
             f"R3 无需布线剔除 {rej['R3']}｜R4 板框剔除 {rej['R4']}｜R5 无可用元件剔除 {rej['R5']}",
             f"- R6 可动件数剔除 {rej['R6']}｜R7 面积剔除 {rej['R7']}｜R8 铜层数剔除 {rej['R8']}",
             f"- 生效阈值：矩形度 ≥{args.rect_min}｜可动件 {args.movable_lo}–{args.movable_hi}｜"
             f"面积 ≤{args.area_max:.0f} mm²｜铜层 {args.layer_lo}–{args.layer_hi}\n",
             "## 五指标与上下界\n"]
    head = "| # | 指标 | min（下界） | p5 | p50 | p95 | max（上界） | 均值 |"
    lines.append(head)
    lines.append("|---|---|---|---|---|---|---|---|")
    for key, short, full, cn, unit in METRICS:
        v = sel_vals[key]
        if not v:
            continue
        lines.append(f"| {short} | {full}（{cn}） | {min(v):.4g} | {_q(v,.05):.4g} | "
                     f"{_q(v,.5):.4g} | {_q(v,.95):.4g} | {max(v):.4g} | {sum(v)/len(v):.4g} |")
    os.makedirs(args.out, exist_ok=True)
    md_path = os.path.join(args.out, "metrics_summary.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- 画图 ----
    from dataset_utils.plot_distributions import setup_font
    setup_font()
    os.makedirs(args.img_dir, exist_ok=True)
    made: List[str] = []
    for key, short, full, cn, unit in METRICS:
        if key == "layers":
            p = os.path.join(args.img_dir, f"dataset_{short}_layers.png")
            if sel_vals[key]:
                draw_layers(sel_vals[key], all_vals[key], p)
                made.append(p)
            continue
        p = os.path.join(args.img_dir, f"dataset_{short}_{key}.png")
        lo, w, cap = BIN_CFG[key]
        draw_hist(sel_vals[key], all_vals[key], f"{short} {full} 分布（{cn}）",
                  f"{full}（{cn}）", unit, p, lo, w, cap)
        made.append(p)

    print(f"[select] 产物：{sel_path}")
    print(f"[select] 产物：{md_path}")
    for p in made:
        print(f"[select] 产物：{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
