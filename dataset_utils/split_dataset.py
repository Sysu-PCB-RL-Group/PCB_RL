"""按「1250 格子法」划分数据集为 train batches / val / test。

核心思路（见 `data/数据集构建说明.md` 第三节）：
  1. 把 5 个构建指标各离散成档（M1–M4 各 5 档等频、M5 取 2 档）⇒ 5×5×5×5×2 = **1250 格**；
     每块板在 5 个指标上各落一档，元组唯一 ⇒ 互斥完备划分。
  2. **大格**（格子大小 > 阈值，默认 15）：格内按目标比例精确拆分到各组（最大余数法）。
     格内所有板在 5 个指标上同档，拆多少比例就贡献多少比例的样本 ⇒ 边际分布守恒。
  3. **碎片格**（≤ 阈值）：不拆，逐板按「放入后分布偏差增量最小」贪心分配（增量维护直方图）。

输出：
  <out>/splits.json        每块板的组归属 + 格子键
  <out>/split_report.md    各组规模 + 逐指标 × 逐组的分布份额偏差（百分点）

用法：
  python dataset_utils/split_dataset.py --ratios 85/5/10 --out result/split_85_5_10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

DEF_SCAN = os.path.join("result", "scan30k", "scan_all.json")
DEF_SELECT = os.path.join("result", "dataset_final", "selection.json")
DEF_OUT = os.path.join("result", "split")

METRIC_KEYS = ["M1_area", "M2_nets", "M3_pads", "M4_comp", "M5_layers"]
METRIC_LABEL = {
    "M1_area": "M1 PCB area", "M2_nets": "M2 Number of Nets",
    "M3_pads": "M3 Number of Pads", "M4_comp": "M4 Number of Components",
    "M5_layers": "M5 Number of Layers",
}

GLOBAL_SHARE: Dict[str, List[float]] = {}


def metric_of(r: Dict[str, Any]) -> Dict[str, float]:
    return {
        "M1_area": float(r.get("bbox_w_mm") or 0) * float(r.get("bbox_h_mm") or 0),
        "M2_nets": float(r.get("net_total") or 0),
        "M3_pads": float(r.get("pad_total") or 0),
        "M4_comp": float(r.get("fp_total") or 0),
        "M5_layers": float(r.get("copper_layer_count") or 0),
    }


# ===================== 分档（等频） =====================

def quantile_edges(vals: Sequence[float], nbins: int) -> List[float]:
    v = sorted(vals)
    n = len(v)
    return [v[min(n - 1, int(n * i / nbins))] for i in range(1, nbins)]


def bin_index(x: float, edges: Sequence[float]) -> int:
    for i, t in enumerate(edges):
        if x < t:
            return i
    return len(edges)


def cell_key(m: Dict[str, float], edges: Dict[str, List[float]]) -> Tuple[int, ...]:
    return (
        bin_index(m["M1_area"], edges["M1_area"]),
        bin_index(m["M2_nets"], edges["M2_nets"]),
        bin_index(m["M3_pads"], edges["M3_pads"]),
        bin_index(m["M4_comp"], edges["M4_comp"]),
        0 if m["M5_layers"] < 2.5 else 1,
    )


# ===================== 组定义 =====================

def build_group_targets(test: float, val: float, batches: int) -> Dict[str, float]:
    train_share = 1.0 - test - val
    groups: Dict[str, float] = {"test": test}
    if val > 0:
        groups["val"] = val
    per = train_share / max(batches, 1)
    for i in range(batches):
        groups[f"b{i}"] = per
    return groups


# ===================== 大格拆分（最大余数法） =====================

def split_cell(rows: List[Dict[str, Any]], groups: Dict[str, float],
               rng: random.Random) -> Dict[str, List[Dict[str, Any]]]:
    size = len(rows)
    exact = {g: size * p for g, p in groups.items()}
    base = {g: int(math.floor(v)) for g, v in exact.items()}
    rest = size - sum(base.values())
    if rest > 0:
        order = sorted(exact.keys(), key=lambda g: -(exact[g] - base[g]))
        for i in range(rest):
            base[order[i % len(order)]] += 1
    shuffled = list(rows)
    rng.shuffle(shuffled)
    out: Dict[str, List[Dict[str, Any]]] = {g: [] for g in groups}
    pos = 0
    for g, n in base.items():
        out[g].extend(shuffled[pos:pos + n])
        pos += n
    return out


# ===================== 直方图工具 =====================

def hist_counts(mets: Sequence[Dict[str, float]], edges: Dict[str, List[float]]
                ) -> Dict[str, List[int]]:
    counts = {k: [0] * (len(edges[k]) + 1) for k in METRIC_KEYS}
    for m in mets:
        for k in METRIC_KEYS:
            counts[k][bin_index(m[k], edges[k])] += 1
    return counts


def shares_from_counts(counts: Dict[str, List[int]], n: int) -> Dict[str, List[float]]:
    n = max(n, 1)
    return {k: [c / n for c in v] for k, v in counts.items()}


# ===================== 碎片格：增量贪心 =====================

def assign_fragments(frag: List[Dict[str, Any]], groups: Dict[str, float],
                     member: Dict[str, List[Dict[str, Any]]],
                     metrics_of: Dict[str, Dict[str, float]],
                     edges_hist: Dict[str, List[float]],
                     rng: random.Random) -> None:
    """碎片板逐块分配：增量维护每组直方图，选「放入后偏差增量最小」的组。

    复杂度 O(碎片数 × 组数 × 指标数)，24193 规模下秒级。
    """
    total_all = len(frag) + sum(len(v) for v in member.values())
    target_n = {g: p * total_all for g, p in groups.items()}
    n_g = {g: len(v) for g, v in member.items()}
    counts = {g: hist_counts([metrics_of[r["rel"]] for r in member[g]], edges_hist) for g in groups}

    order = list(frag)
    rng.shuffle(order)
    for row in order:
        m = metrics_of[row["rel"]]
        bids = {k: bin_index(m[k], edges_hist[k]) for k in METRIC_KEYS}
        best_g, best_cost = None, None
        for g in groups:
            n_before = max(n_g[g], 1)
            n_after = n_g[g] + 1
            cost = 0.0
            for k in METRIC_KEYS:
                c = counts[g][k]
                b = bids[k]
                tgt = GLOBAL_SHARE[k][b]
                before = abs(c[b] / n_before - tgt)
                after = abs((c[b] + 1) / n_after - tgt)
                cost += after - before
            cost -= 0.002 * (target_n[g] - n_g[g]) / max(total_all, 1)   # 轻微补缺口
            if best_cost is None or cost < best_cost:
                best_g, best_cost = g, cost
        # 落到 best_g
        for k in METRIC_KEYS:
            counts[best_g][k][bids[k]] += 1
        n_g[best_g] += 1
        member[best_g].append(row)


# ===================== 报告 =====================

def deviation_report(member: Dict[str, List[Dict[str, Any]]],
                     metrics_of: Dict[str, Dict[str, float]],
                     edges_hist: Dict[str, List[float]],
                     n_all: int) -> Tuple[str, float]:
    base_counts = hist_counts(list(metrics_of.values()), edges_hist)
    base = shares_from_counts(base_counts, n_all)
    lines = ["| 指标 | " + " | ".join(member.keys()) + " |",
             "|---|" + "|".join(["---"] * len(member)) + "|"]
    worst = 0.0
    for k in METRIC_KEYS:
        cells = []
        for g, rs in member.items():
            cnt = hist_counts([metrics_of[r["rel"]] for r in rs], edges_hist)
            sh = shares_from_counts(cnt, len(rs))
            dev = max(abs(a - b) for a, b in zip(sh[k], base[k])) * 100
            worst = max(worst, dev)
            cells.append(f"{dev:.2f}")
        lines.append(f"| {METRIC_LABEL[k]} | " + " | ".join(cells) + " |")
    return "\n".join(lines), worst


# ===================== main =====================

def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="按格子法划分 train batches / val / test",
                                 epilog="例：--ratios 85/5/10 --batches 8")
    ap.add_argument("--scan", default=DEF_SCAN)
    ap.add_argument("--select", default=DEF_SELECT)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--ratios", default="85/5/10", help="train/val/test 或 train/test，如 85/5/10")
    ap.add_argument("--batches", type=int, default=8, help="train 切成几个 batch")
    ap.add_argument("--cell-threshold", type=int, default=15, help="大格阈值（>N 块算大格）")
    ap.add_argument("--seed", type=int, default=114514)
    ap.add_argument("--hist-bins", type=int, default=10, help="报告里每指标的档数")
    args = ap.parse_args(argv)

    parts = [float(x) for x in args.ratios.replace(":", "/").split("/") if x.strip()]
    if len(parts) == 2:
        if abs(sum(parts) - 100) > 1e-6:
            ap.error("两段比例应相加 = 100")
        test, val = parts[1] / 100, 0.0
    elif len(parts) == 3:
        if abs(sum(parts) - 100) > 1e-6:
            ap.error("三段比例应相加 = 100")
        test, val = parts[2] / 100, parts[1] / 100
    else:
        ap.error("--ratios 需形如 85/5/10 或 90/10")

    if not (os.path.exists(args.scan) and os.path.exists(args.select)):
        print(f"[split] 找不到输入：{args.scan} / {args.select}")
        return 2
    with open(args.scan, "r", encoding="utf-8") as fh:
        scan_rows = json.load(fh)["rows"]
    with open(args.select, "r", encoding="utf-8") as fh:
        sel = json.load(fh)["boards"]
    keep = {x["rel"] for x in sel if x.get("verdict") == "keep"}
    rows = [r for r in scan_rows if r["rel"] in keep]
    if not rows:
        print("[split] 筛选后没有板子")
        return 2

    metrics_of = {r["rel"]: metric_of(r) for r in rows}
    vals = {k: [metrics_of[r["rel"]][k] for r in rows] for k in METRIC_KEYS}
    edges_cell = {k: quantile_edges(vals[k], 5) for k in METRIC_KEYS[:4]}
    edges_hist = {k: quantile_edges(vals[k], args.hist_bins) for k in METRIC_KEYS}
    global GLOBAL_SHARE
    GLOBAL_SHARE = shares_from_counts(hist_counts(list(metrics_of.values()), edges_hist), len(rows))

    cells: Dict[Tuple[int, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault(cell_key(metrics_of[r["rel"]], edges_cell), []).append(r)
    big = {k: v for k, v in cells.items() if len(v) > args.cell_threshold}
    frag = [r for k, v in cells.items() if len(v) <= args.cell_threshold for r in v]
    print(f"[split] 入选 {len(rows)} 块｜比例 {args.ratios}｜batch {args.batches}｜"
          f"大格 >{args.cell_threshold}")
    print(f"[split] 格子 {len(cells)} 个（非空）｜大格 {len(big)} 个覆盖 "
          f"{sum(len(v) for v in big.values())} 块｜碎片 {len(frag)} 块")

    groups_t = build_group_targets(test, val, args.batches)
    rng = random.Random(args.seed)
    member: Dict[str, List[Dict[str, Any]]] = {g: [] for g in groups_t}
    for _key, cell_rows in sorted(big.items(), key=lambda kv: -len(kv[1])):
        for g, picked in split_cell(cell_rows, groups_t, rng).items():
            member[g].extend(picked)
    if frag:
        assign_fragments(frag, groups_t, member, metrics_of, edges_hist, rng)

    os.makedirs(args.out, exist_ok=True)
    split_of: Dict[str, str] = {}
    for g, rs in member.items():
        for r in rs:
            split_of[r["rel"]] = g
    key_of = {r["rel"]: k for k, v in cells.items() for r in v}
    payload = {
        "meta": {"total": len(rows), "ratios": args.ratios, "batches": args.batches,
                 "cell_threshold": args.cell_threshold, "seed": args.seed,
                 "n_cells": len(cells), "n_big_cells": len(big), "frag_boards": len(frag)},
        "boards": [{"rel": r["rel"], "cell": list(key_of[r["rel"]]),
                    "split": split_of[r["rel"]]} for r in rows],
    }
    p = os.path.join(args.out, "splits.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)

    lines = ["# 数据集划分报告\n",
             f"- 划分基数 **{len(rows)}** 块｜比例 **{args.ratios}**（train 切 {args.batches} 个 batch）",
             f"- 格子 {len(cells)} 个（非空）｜大格（>{args.cell_threshold} 块）**{len(big)}** 个覆盖 "
             f"**{sum(len(v) for v in big.values())}** 块｜碎片 **{len(frag)}** 块",
             f"- 随机种子 {args.seed}\n", "## 各组规模\n", "| 组 | 板数 | 占比 |", "|---|---|---|"]
    for g in groups_t:
        n = len(member[g])
        lines.append(f"| {g} | {n} | {100 * n / len(rows):.2f}% |")
    lines.append("")
    md, worst = deviation_report(member, metrics_of, edges_hist, len(rows))
    lines.append("## 分布偏差（各档占比与全集之差，单位：百分点）\n")
    lines.append(md)
    lines.append("")
    lines.append(f"**全部指标 × 全部组 的最大偏差：{worst:.2f} 个百分点**")
    rp = os.path.join(args.out, "split_report.md")
    with open(rp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"[split] 产物：{p}")
    print(f"[split] 产物：{rp}")
    for g in groups_t:
        print(f"        {g:>5s}: {len(member[g])} 块 ({100 * len(member[g]) / len(rows):.2f}%)")
    print(f"[split] 最大分布偏差：{worst:.2f} 个百分点")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
