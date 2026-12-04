"""全量数据集分布分析 + benchmark 合格性判定。

输入：`result/kicad_board_scan/scan_all.json`（由 `scripts/kicad_board_scan.py scan` 产出，
      纯文本解析、**无需 KiCad**）。
输出：`--out` 目录下 `distribution_report.md`（分布表）与 `benchmark_verdict.md`（判据表 + 结论）。

用途：在「选板 / 划分 train-test」之前，用同一份扫描数据回答两个问题：
  ① 这 436 个源文件的分布长什么样；
  ② 它们能否构成一个合格的 benchmark（逐条判据给数字 + PASS/FAIL）。

设计约束：
- 只读 scan_all.json，不碰 `.kicad_pcb`，不需要 KiCad DLL；
- 判据阈值集中在 `CRITERIA`，改阈值后重跑即出新结论（便于 Owner 调口径）；
- 阈值是**建议值**，最终口径由 Owner 拍定后回填此文件。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from typing import Any, Dict, List, Optional, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

DEF_SCAN = os.path.join("result", "kicad_board_scan", "scan_all.json")
DEF_OUT = os.path.join("result", "kicad_board_scan")

# ===================== 判据阈值（建议值，待 Owner 拍定） =====================
# 括号内是本判定想回答的问题；改这里 ⇒ 重跑即刷新结论。
CRITERIA = {
    # ① 可加载率：坏文件太多说明源池质量差
    "C1_load_rate_min": 0.95,
    # ② 可用板规模：低于此数不足以训练出一个不靠记忆的模型
    "C2_usable_min": 100,
    # ③ 分档覆盖：每档至少这么多块（防止某一难度档样本过少）
    "C3_tier_min": 10,
    # ④ 板族独立性：可用板中「独立项目数 / 可用板数」下限，防同源泄漏
    "C4_indep_ratio_min": 0.50,
    # ⑤ 尺寸跨度：长边 p95 / 长边 p5 的比值上限（太大则归一化难统一）
    "C5_size_p95_p5_max": 10.0,
    # ⑥ 尺寸绝对上限（mm）：超过后单板网格/观测成本失控
    "C6_longest_side_max_mm": 200.0,
}

# 训练需要的字段是否齐全（当前扫描**不含** pad 数 / net→pad 明细 / 层数）
REQUIRED_TRAIN_FIELDS = ["pad_total", "net_pad_pairs", "copper_layer_count"]

# 现行 obs 归一化常数（`env/obs_spec.py:58-59`，按旧 16 板实测）。
# 仅用于本报告对照「若换数据集，常数要不要重测」，**此处不改动它们**。
CUR_PAD_MAX = 80
CUR_NET_MAX = 28


def _q(vals: Sequence[float], p: float) -> float:
    v = sorted(vals)
    if not v:
        return float("nan")
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def _fmt(x: float, nd: int = 1) -> str:
    try:
        if x != x:  # NaN
            return "-"
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)


def _hist(vals: Sequence[float], edges: Sequence[float]) -> List[int]:
    """按左闭右开分箱计数，最后一箱含右端点。"""
    out = [0] * (len(edges) - 1)
    for v in vals:
        placed = False
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            if (lo <= v < hi) or (i == len(edges) - 2 and v == hi):
                out[i] += 1
                placed = True
                break
        if not placed and v < edges[0]:
            out[0] += 1
    return out


def _table(header: Sequence[str], body: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in body:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _project_of(row: Dict[str, Any]) -> str:
    """源项目名：优先用扫描阶段记录的 src_group，否则从相对路径第一段取。"""
    g = row.get("src_group")
    if g:
        return str(g)
    rel = row.get("rel") or row.get("file") or ""
    return rel.replace("/", os.sep).split(os.sep)[0]


def _board_dir_of(row: Dict[str, Any]) -> str:
    rel = row.get("rel") or ""
    parts = rel.replace("/", os.sep).split(os.sep)
    return parts[0] if parts else ""


def load_rows(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return data.get("meta", {}), data.get("rows", [])
    return {}, data


def _merge_extra(rows: List[Dict[str, Any]], extra_path: Optional[str]):
    """把 extract_pad_stats.py 的补充字段按 rel 并入 rows；返回 (rows, 命中数)。"""
    if not extra_path or not os.path.exists(extra_path):
        return rows, 0
    with open(extra_path, "r", encoding="utf-8") as fh:
        ex = json.load(fh)
    by_rel = {r["rel"]: r for r in ex.get("rows", []) if r.get("rel")}
    hit = 0
    for r in rows:
        e = by_rel.get(r.get("rel"))
        if not e:
            continue
        hit += 1
        for k, v in e.items():
            if k != "rel":
                r[k] = v
    return rows, hit


ALL_FLAGS = ("ok_rect", "ok_conv", "ok_net", "ok_range")
FLAG_LABEL = {
    "ok_rect": "① 板框大致矩形",
    "ok_range": "② 可动元件 5-100",
    "ok_conv": "②' 含常规元件",
    "ok_net": "③ 有效 net > 3",
}


SCAN_MOVABLE_MIN = 5
SCAN_MOVABLE_MAX = 100


def recompute_flags(rows: List[Dict[str, Any]], ignore: Sequence[str] = (),
                    movable_min: Optional[int] = None,
                    movable_max: Optional[int] = None,
                    meta: Optional[Dict[str, Any]] = None) -> None:
    """按「忽略列表 + 可动件阈值覆盖」重算 `ok_range` 与 `pass`（就地改）。

    - `pass` 原值保留在 `pass_orig`，便于对照；
    - `movable_max <= 0` 表示**不设上限**；
    - 其余三条硬条件（矩形 / 常规元件 / 有效 net）不受影响，除非列进 `ignore`。
    """
    ign = set(ignore or ())
    th = (meta or {}).get("thresholds") or {}
    lo0 = int(th.get("MOVABLE_MIN", SCAN_MOVABLE_MIN))
    hi0 = int(th.get("MOVABLE_MAX", SCAN_MOVABLE_MAX))
    lo = lo0 if movable_min is None else int(movable_min)
    hi = hi0 if movable_max is None else int(movable_max)
    override = movable_min is not None or movable_max is not None
    for r in rows:
        if "pass_orig" not in r:
            r["pass_orig"] = r.get("pass")
        if override:
            m = int(r.get("movable_cnt") or 0)
            r["ok_range"] = (m >= lo) and (hi <= 0 or m <= hi)
        r["pass"] = all(bool(r.get(k)) for k in ALL_FLAGS if k not in ign)


def analyze(rows: List[Dict[str, Any]], meta: Dict[str, Any],
            known_boards: Optional[set] = None,
            ignore: Sequence[str] = (),
            movable_min: Optional[int] = None,
            movable_max: Optional[int] = None) -> Dict[str, Any]:
    ign = set(ignore or ())
    total = len(rows)
    passed = [r for r in rows if r.get("pass")]

    th = (meta or {}).get("thresholds") or {}
    lo_e = int(movable_min if movable_min is not None else th.get("MOVABLE_MIN", SCAN_MOVABLE_MIN))
    hi_e = int(movable_max if movable_max is not None else th.get("MOVABLE_MAX", SCAN_MOVABLE_MAX))
    range_txt = f"可动件 ≥ {lo_e}（不限上限）" if hi_e <= 0 else f"可动件 {lo_e}-{hi_e}"
    eff = {"movable_min": lo_e, "movable_max": hi_e,
           "range_txt": range_txt, "ignore": sorted(ign)}

    # ---- 漏斗 ----
    funnel = {
        "板框矩形": sum(1 for r in rows if r.get("ok_rect")),
        range_txt: sum(1 for r in rows if r.get("ok_range")),
        "含常规元件": sum(1 for r in rows if r.get("ok_conv")),
        "有效 net > 3": sum(1 for r in rows if r.get("ok_net")),
        "生效口径下全过": len(passed),
    }

    # ---- 分档 ----
    tiers = [(5, 12), (13, 25), (26, 45), (46, 70), (71, 100)]
    tier_all, tier_pass = [], []
    for lo, hi in tiers:
        tier_all.append(sum(1 for r in rows if lo <= r.get("movable_cnt", 0) <= hi))
        tier_pass.append(sum(1 for r in passed if lo <= r.get("movable_cnt", 0) <= hi))

    # ---- 通过板的数值分布 ----
    def col(key: str) -> List[float]:
        return [float(r.get(key) or 0) for r in passed]

    movable = col("movable_cnt")
    net = col("net_ge2_cnt")
    rect = col("rect_ratio")
    area = [float(r.get("bbox_w_mm") or 0) * float(r.get("bbox_h_mm") or 0) for r in passed]
    longest = [max(float(r.get("bbox_w_mm") or 0), float(r.get("bbox_h_mm") or 0)) for r in passed]
    padlike_ratio = [
        (float(r.get("padlike_cnt") or 0) / float(r["movable_cnt"])) if r.get("movable_cnt") else 0.0
        for r in passed
    ]

    stats = {
        "movable": (min(movable), _q(movable, .5), _q(movable, .95), max(movable)),
        "net": (min(net), _q(net, .5), _q(net, .95), max(net)),
        "rect": (min(rect), _q(rect, .5), _q(rect, .05), max(rect)),
        "area": (min(area), _q(area, .5), _q(area, .95), max(area)),
        "longest": (min(longest), _q(longest, .5), _q(longest, .95), max(longest)),
        "padlike": (min(padlike_ratio), _q(padlike_ratio, .5), _q(padlike_ratio, .95), max(padlike_ratio)),
    }

    # ---- 训练必需字段（由 extract_pad_stats.py 补全后才存在）----
    has_extra = bool(passed) and "pad_total" in passed[0]
    pad_stats = None
    layer_hist: Dict[int, int] = {}
    if has_extra:
        pad = [float(r.get("pad_total") or 0) for r in passed]
        pad_stats = (min(pad), _q(pad, .5), _q(pad, .95), max(pad))
        for r in passed:
            v = int(r.get("copper_layer_count") or 0)
            layer_hist[v] = layer_hist.get(v, 0) + 1
        # 单件粒度（obs 归一化常数 PAD_MAX / NET_MAX 的实际口径）
        mp = [float(r.get("mov_max_pads") or 0) for r in passed]
        mn = [float(r.get("mov_max_nets") or 0) for r in passed]
        piece_stats = {
            "mov_max_pads": (min(mp), _q(mp, .5), _q(mp, .95), max(mp)),
            "mov_max_nets": (min(mn), _q(mn, .5), _q(mn, .95), max(mn)),
        }
        over_pad = sum(1 for r in passed if int(r.get("mov_max_pads") or 0) > CUR_PAD_MAX)
        over_net = sum(1 for r in passed if int(r.get("mov_max_nets") or 0) > CUR_NET_MAX)
    else:
        piece_stats, over_pad, over_net = {}, 0, 0

    # ---- 板族 ----
    all_proj = {_project_of(r) for r in rows}
    pass_proj = {_project_of(r) for r in passed}
    per_proj_all: Dict[str, int] = {}
    per_proj_pass: Dict[str, int] = {}
    for r in rows:
        per_proj_all[_project_of(r)] = per_proj_all.get(_project_of(r), 0) + 1
    for r in passed:
        per_proj_pass[_project_of(r)] = per_proj_pass.get(_project_of(r), 0) + 1
    top_proj = sorted(per_proj_pass.items(), key=lambda kv: -kv[1])[:10]

    # ---- 现有 16 板对照（可选） ----
    known = sorted(known_boards or set())
    known_hit, known_miss = [], []
    dir_to_row = {_board_dir_of(r): r for r in rows}
    for b in known:
        r = dir_to_row.get(b)
        if r is None:
            known_miss.append((b, "扫描中不存在"))
        elif not r.get("pass"):
            known_miss.append((b, "未通过硬条件"))
        else:
            known_hit.append(b)

    # ---- 判据 ----
    load_rate = (meta.get("ok", total) / total) if total else 0.0
    indep_ratio = (len(pass_proj) / len(passed)) if passed else 0.0
    size_ratio = (_q(longest, .95) / _q(longest, .05)) if longest and _q(longest, .05) > 0 else float("inf")
    missing_fields = [f for f in REQUIRED_TRAIN_FIELDS if f not in (rows[0] if rows else {})]

    verdicts = [
        ("C1 可加载率", f"≥ {CRITERIA['C1_load_rate_min']:.0%}",
         f"{load_rate:.1%}（{meta.get('ok', total)}/{total}）",
         load_rate >= CRITERIA["C1_load_rate_min"]),
        ("C2 可用板规模", f"≥ {CRITERIA['C2_usable_min']} 块",
         f"{len(passed)} 块", len(passed) >= CRITERIA["C2_usable_min"]),
        ("C3 分档最小档", f"≥ {CRITERIA['C3_tier_min']} 块/档",
         ("不适用（已忽略可动件区间，分档失去意义）" if "ok_range" in ign
          else " / ".join(str(n) for n in tier_pass)),
         True if "ok_range" in ign else (min(tier_pass) >= CRITERIA["C3_tier_min"] if tier_pass else False)),
        ("C4 板族独立性", f"独立项目/可用板 ≥ {CRITERIA['C4_indep_ratio_min']:.2f}",
         f"{len(pass_proj)}/{len(passed)} = {indep_ratio:.2f}",
         indep_ratio >= CRITERIA["C4_indep_ratio_min"]),
        ("C5 尺寸跨度", f"长边 p95/p5 ≤ {CRITERIA['C5_size_p95_p5_max']:.1f}",
         f"{_fmt(_q(longest, .95))} / {_fmt(_q(longest, .05))} = {_fmt(size_ratio, 2)}",
         size_ratio <= CRITERIA["C5_size_p95_p5_max"]),
        ("C6 尺寸上限", f"长边 ≤ {CRITERIA['C6_longest_side_max_mm']:.0f} mm",
         f"最大 {_fmt(max(longest) if longest else 0)} mm",
         (max(longest) if longest else 0) <= CRITERIA["C6_longest_side_max_mm"]),
        ("C7 训练字段完整", "pad 数 / net→pad / 层数 齐全",
         ("缺 " + ", ".join(missing_fields)) if missing_fields else "齐全",
         not missing_fields),
    ]

    return dict(total=total, passed=passed, funnel=funnel, tiers=tiers,
                tier_all=tier_all, tier_pass=tier_pass, stats=stats,
                all_proj=all_proj, pass_proj=pass_proj,
                per_proj_all=per_proj_all, per_proj_pass=per_proj_pass,
                top_proj=top_proj, known=known, known_hit=known_hit,
                known_miss=known_miss, load_rate=load_rate,
                indep_ratio=indep_ratio, size_ratio=size_ratio,
                missing_fields=missing_fields, verdicts=verdicts,
                has_extra=has_extra, pad_stats=pad_stats, layer_hist=layer_hist,
                piece_stats=piece_stats, over_pad=over_pad, over_net=over_net,
                eff=eff, meta=meta)


def render_distribution(a: Dict[str, Any]) -> str:
    total, passed = a["total"], a["passed"]
    L: List[str] = []
    L.append("# 全量数据集分布报告\n")
    L.append(f"- 扫描源：`{a['meta'].get('src_dir', '-')}`")
    L.append(f"- 引擎：`{a['meta'].get('engine', '-')}`（纯文本解析，无需 KiCad）")
    L.append(f"- 文件总数：**{total}**｜解析成功：**{a['meta'].get('ok', total)}**｜失败：**{a['meta'].get('failed', 0)}**")
    L.append(f"- 通过全部硬条件：**{len(passed)}**（{len(passed)/total:.1%}）\n" if total else "")
    eff = a.get("eff") or {}
    if eff:
        L.append(f"- **生效口径**：{eff.get('range_txt', '-')}"
                 f"{'；已忽略 ' + ', '.join(eff['ignore']) if eff.get('ignore') else ''}\n")

    L.append("## 1. 淘汰漏斗\n")
    L.append(_table(["条件", "通过数", "占全量"],
                    [[k, v, f"{v/total:.1%}" if total else "-"] for k, v in a["funnel"].items()]))
    L.append("")

    L.append("## 2. 可动元件数分档覆盖\n")
    L.append(_table(["分档", "全量", "通过", "通过率"],
                    [[f"{lo}-{hi}", a["tier_all"][i], a["tier_pass"][i],
                      f"{a['tier_pass'][i]/a['tier_all'][i]:.0%}" if a["tier_all"][i] else "-"]
                     for i, (lo, hi) in enumerate(a["tiers"])]))
    off = [r for r in passed if not (5 <= int(r.get("movable_cnt") or 0) <= 100)]
    if off:
        L.append("")
        L.append(f"> 另有 **{len(off)}** 块通过板落在上述 5 档之外（可动件 <5 或 >100），分档统计不含它们。")
    L.append("")

    L.append("## 3. 通过硬条件的板：数值分布\n")
    s = a["stats"]
    L.append(_table(["指标", "min", "p50", "p95", "max"], [
        ["可动元件数", *[_fmt(v, 0) for v in s["movable"]]],
        ["有效 net(≥2 pad)", *[_fmt(v, 0) for v in s["net"]]],
        ["板框矩形度", *[_fmt(v, 3) for v in s["rect"]]],
        ["板面积 mm²", *[_fmt(v, 0) for v in s["area"]]],
        ["板长边 mm", *[_fmt(v, 1) for v in s["longest"]]],
        ["pad-like 占比", *[_fmt(v, 2) for v in s["padlike"]]],
    ]))
    L.append("")
    L.append("> 注：`pad-like 占比` = 位号像测试点(TP/PAD/MP…)或封装无网络的元件占可动元件比例；>0.3 时说明该板「元件」很多是测试点，训练价值低。\n")

    if a.get("has_extra"):
        ps = a["pad_stats"]
        pcs = a.get("piece_stats") or {}
        L.append("### 训练必需字段补全后（`extract_pad_stats.py`）\n")
        L.append(_table(["指标", "min", "p50", "p95", "max"], [
            ["pad 总数（整板）", *[_fmt(v, 0) for v in ps]],
        ]))
        L.append("")
        L.append("**单件粒度**（这才是 obs 归一化常数的口径 —— `PAD_MAX` / `NET_MAX` 都指**单个元件**）：\n")
        rows2 = []
        if pcs:
            rows2.append(["单件最大 pad 数", *[_fmt(v, 0) for v in pcs["mov_max_pads"]]])
            rows2.append(["单件最大 net 数（含电源）", *[_fmt(v, 0) for v in pcs["mov_max_nets"]]])
        if rows2:
            L.append(_table(["指标", "min", "p50", "p95", "max"], rows2))
            L.append("")
            L.append(f"- 现行常数 `PAD_MAX={CUR_PAD_MAX}` / `NET_MAX={CUR_NET_MAX}`（`env/obs_spec.py:58-59`，按旧 16 板实测）")
            L.append(f"- {len(passed)} 块可用板中，单件最大 pad > {CUR_PAD_MAX} 的：**{a.get('over_pad', 0)} 块**；"
                     f"单件最大 net > {CUR_NET_MAX} 的：**{a.get('over_net', 0)} 块**")
            L.append("- 注意：此处 net 数**含电源网**，而 `NET_MAX` 只统计**非电源** net。"
                     "判断 `NET_MAX` 是否要改，需要另跑一次排除电源网的统计。")
            L.append("")
        L.append("铜层数分布（通过硬条件的板）：\n")
        L.append(_table(["铜层数", "板数"],
                        [[k, v] for k, v in sorted(a["layer_hist"].items())]))
        L.append("")

    L.append("## 4. 板族（源项目）结构\n")
    L.append(f"- 全量独立项目数：**{len(a['all_proj'])}**（{total} 个文件）")
    L.append(f"- 可用板独立项目数：**{len(a['pass_proj'])}**（{len(passed)} 块可用板）")
    L.append(f"- 板族独立性 ratio：**{a['indep_ratio']:.2f}**（1.0 = 每个项目恰好一块可用板）\n")
    L.append("可用板最多的项目（同源多板 ⇒ 划分 train/test 时必须整组同侧，否则泄漏）：\n")
    L.append(_table(["项目", "可用板数", "全量文件数"],
                    [[k, v, a["per_proj_all"].get(k, 0)] for k, v in a["top_proj"]]))
    L.append("")

    if a["known"]:
        L.append("## 5. 现有 16 板对照\n")
        L.append(f"- 现有板在扫描结果中通过硬条件的：**{len(a['known_hit'])}/{len(a['known'])}**")
        if a["known_miss"]:
            L.append("- 未通过/缺失的：")
            for b, why in a["known_miss"]:
                L.append(f"  - `{b}` —— {why}")
        L.append("")

    L.append("## 6. 字段缺口（影响能否直接进训练管线）\n")
    if a["missing_fields"]:
        L.append("当前 `scan_all.json` 缺少下列字段，因此**本报告无法判定训练可行性，只能判定「候选池质量」**：\n")
        for f in a["missing_fields"]:
            L.append(f"- `{f}` —— 缺失")
        L.append("")
        L.append("> 影响：`env/obs_spec.py` 的 `PAD_MAX=80` 依赖 pad 总数；HPWL 奖励依赖 net→pad 归属；"
                 "层数决定布线空间与观测通道数。三项都拿不到 ⇒ 无法在选板阶段排除「元件多但 pad 全空」或「多层板」的板。\n")
    else:
        L.append("字段齐全。\n")
    return "\n".join(L)


def render_verdict(a: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append("# 436 板源池：benchmark 合格性判定\n")
    ok_cnt = sum(1 for *_x, ok in a["verdicts"] if ok)
    L.append(f"**结论：{ok_cnt}/{len(a['verdicts'])} 条判据通过。**"
             f"{'构成合格 benchmark 的候选池。' if ok_cnt == len(a['verdicts']) else '尚不构成完整 benchmark，缺口见下。'}\n")
    L.append("## 判据表（阈值集中在 `dataset_utils/analyze_distribution.py: CRITERIA`）\n")
    body = []
    for name, want, got, ok in a["verdicts"]:
        body.append([name, want, got, "PASS" if ok else "**FAIL**"])
    L.append(_table(["判据", "阈值", "实测", "结果"], body))
    L.append("")
    L.append("## 说明\n")
    L.append("- 判据阈值是**建议值**，Owner 拍定后回填脚本 `CRITERIA` 并重跑即可复现本结论。")
    L.append("- 实测数据来自 `scripts/kicad_board_scan.py scan`（纯文本解析 436 文件，0 失败），"
             "不含任何 KiCad DLL 依赖。")
    L.append("- 本判定只覆盖「源池是否够格」；具体选多少块、怎么分 train/test，属于下一阶段（任务 1），"
             "不在本文件结论范围内。")
    return "\n".join(L)


def _load_known_boards(cache_index: str) -> Optional[set]:
    if not cache_index or not os.path.exists(cache_index):
        return None
    try:
        with open(cache_index, "r", encoding="utf-8") as fh:
            idx = json.load(fh)
        return {b.get("board") for b in idx.get("boards", []) if b.get("board")}
    except Exception:
        return None


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="全量数据集分布分析 + benchmark 合格性判定")
    ap.add_argument("--scan", default=DEF_SCAN, help=f"scan_all.json 路径（默认 {DEF_SCAN}）")
    ap.add_argument("--out", default=DEF_OUT, help=f"输出目录（默认 {DEF_OUT}）")
    ap.add_argument("--cache-index", default=os.path.join("data", "old_data", "model_cache", "index.json"),
                    help="现有板清单（用于对照，不存在则跳过该节）")
    ap.add_argument("--extra", default=os.path.join("result", "kicad_board_scan", "scan_extra.json"),
                    help="extract_pad_stats.py 产出的补充字段 json（按 rel 合并；不存在则跳过）")
    ap.add_argument("--movable-min", type=int, default=None,
                    help="覆盖可动元件数下限（默认沿用扫描阈值 5）")
    ap.add_argument("--movable-max", type=int, default=None,
                    help="覆盖可动元件数上限；0 = 不限上限（默认沿用扫描阈值 100）")
    ap.add_argument("--ignore", nargs="*", default=[], choices=list(ALL_FLAGS),
                    help="整条忽略某项硬条件（ok_rect / ok_conv / ok_net / ok_range）")
    ap.add_argument("--tag", default="",
                    help="产物文件名后缀（例如 drop_range），便于与旧口径并存对比")
    args = ap.parse_args(argv)

    if not os.path.exists(args.scan):
        print(f"[analyze] 找不到 {args.scan}；先跑 scripts/kicad_board_scan.py scan")
        return 2
    meta, rows = load_rows(args.scan)
    if not rows:
        print(f"[analyze] {args.scan} 没有 rows")
        return 2
    rows, hit = _merge_extra(rows, args.extra)
    if hit:
        print(f"[analyze] 已合并补充字段：{hit}/{len(rows)} 块（来自 {args.extra}）")
    else:
        print(f"[analyze] 未找到补充字段（{args.extra}），C7 判据将为 FAIL")

    recompute_flags(rows, ignore=args.ignore, movable_min=args.movable_min,
                    movable_max=args.movable_max, meta=meta)

    known = _load_known_boards(args.cache_index)
    a = analyze(rows, meta, known, ignore=args.ignore,
                movable_min=args.movable_min, movable_max=args.movable_max)

    os.makedirs(args.out, exist_ok=True)
    tag = f"__{args.tag}" if args.tag else ""
    p1 = os.path.join(args.out, f"distribution_report{tag}.md")
    p2 = os.path.join(args.out, f"benchmark_verdict{tag}.md")
    with open(p1, "w", encoding="utf-8") as fh:
        fh.write(render_distribution(a))
    with open(p2, "w", encoding="utf-8") as fh:
        fh.write(render_verdict(a))

    ok_cnt = sum(1 for *_x, ok in a["verdicts"] if ok)
    print(f"[analyze] 全量 {a['total']}｜可用 {len(a['passed'])}｜独立项目 {len(a['pass_proj'])}"
          f"｜判据 {ok_cnt}/{len(a['verdicts'])} 通过")
    print(f"[analyze] 产物：{p1}")
    print(f"[analyze] 产物：{p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
