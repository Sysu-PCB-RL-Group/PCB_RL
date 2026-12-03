"""`scan_metrics.py` 的冒烟测试（**上全量前必须先跑通**）。

六项检查，全部通过才建议跑全量：
  T1 基础跑通       —— 抽样 N 块能跑完、产物文件齐全、退出码正常
  T2 字段完整性     —— 下游需要的每个字段都在、类型对、非 None
  T3 坏文件容错     —— 空文件 / 非 kicad 文件 / 截断文件：不崩溃、被记录、不污染结果
  T4 断点续跑       —— 分批跑两次，总数正确、无重复、无丢失
  T5 manifest 对拍  —— （可选）与数据提供方 manifest.csv 逐项比对，报告口径差异
  T6 下游兼容       —— 产物能被 analyze_distribution / select_dataset 直接消费

用法（服务器上）：
  python3 dataset_utils/smoke_scan_metrics.py --src ~/work/pcbdata/board_archive_35348
  python3 dataset_utils/smoke_scan_metrics.py --src ... --manifest .../manifest.csv
退出码：0 = 全部通过（或仅 WARN）；1 = 有 FAIL。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dataset_utils import scan_metrics as sm  # noqa: E402

# 下游（select_dataset / analyze_distribution）真正会读的字段
REQUIRED_FIELDS: Dict[str, type] = {
    "file": str, "rel": str, "src_group": str, "name": str,
    "fp_total": int, "fixed_cnt": int, "movable_cnt": int,
    "conv_cnt": int, "padlike_cnt": int, "other_cnt": int,
    "net_total": int, "net_ge2_cnt": int,
    "has_edge_cuts": bool, "rect_ratio": float,
    "bbox_w_mm": float, "bbox_h_mm": float,
    "pass": bool,
    "pad_total": int, "pads_with_net": int, "copper_layer_count": int,
    "tracks": int, "vias": int, "zones": int,
    "mov_max_pads": int, "mov_max_nets": int,
}

RESULTS: List[Tuple[str, str, str]] = []   # (名称, PASS/FAIL/WARN/SKIP, 说明)


def record(name: str, status: str, msg: str) -> None:
    RESULTS.append((name, status, msg))
    print(f"  [{status}] {name}：{msg}", flush=True)


def _read_json(p: str) -> Any:
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _count_lines(p: str) -> int:
    if not os.path.exists(p):
        return 0
    n = 0
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


# ===================== T1 基础跑通 =====================

def t1_basic(src: str, n: int, tmp: str) -> Optional[str]:
    out = os.path.join(tmp, "t1")
    t0 = time.time()
    try:
        rc = sm.main(["--src", src, "--out", out, "--limit", str(n),
                      "--workers", "2", "--progress-every", "0", "--write-every", "0"])
    except Exception:
        record("T1 基础跑通", "FAIL", f"调用抛异常：{traceback.format_exc(limit=2)}")
        return None
    el = time.time() - t0
    need = ["scan_all.json", "scan_extra.json", sm.JSONL_ROWS]
    missing = [f for f in need if not os.path.exists(os.path.join(out, f))]
    if rc != 0:
        record("T1 基础跑通", "FAIL", f"退出码 {rc}（应为 0）")
        return None
    if missing:
        record("T1 基础跑通", "FAIL", f"缺产物：{missing}")
        return None
    data = _read_json(os.path.join(out, "scan_all.json"))
    rows = data.get("rows", [])
    if not rows:
        record("T1 基础跑通", "FAIL", "scan_all.json 里 rows 为空")
        return None
    record("T1 基础跑通", "PASS", f"{len(rows)} 块 / {el:.1f} 秒 / 产物齐全")
    return out


# ===================== T2 字段完整性 =====================

def t2_fields(out: str) -> None:
    data = _read_json(os.path.join(out, "scan_all.json"))
    rows = data.get("rows", [])
    bad: List[str] = []
    for r in rows[:50]:
        for k, tp in REQUIRED_FIELDS.items():
            if k not in r:
                bad.append(f"{r.get('rel', '?')[:30]} 缺字段 {k}")
                continue
            v = r[k]
            if v is None:
                bad.append(f"{r.get('rel', '?')[:30]} 字段 {k} 为 None")
                continue
            if tp is bool:
                if not isinstance(v, bool):
                    bad.append(f"{r.get('rel', '?')[:30]} 字段 {k} 应为 bool，实为 {type(v).__name__}")
            elif tp is int:
                if not isinstance(v, int) or isinstance(v, bool):
                    bad.append(f"{r.get('rel', '?')[:30]} 字段 {k} 应为 int，实为 {type(v).__name__}")
            elif tp is float:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    bad.append(f"{r.get('rel', '?')[:30]} 字段 {k} 应为数值，实为 {type(v).__name__}")
    if bad:
        record("T2 字段完整性", "FAIL", f"{len(bad)} 处问题，示例：{bad[:3]}")
    else:
        record("T2 字段完整性", "PASS", f"{len(rows)} 行 × {len(REQUIRED_FIELDS)} 字段全部合格")

    # 额外：meta.thresholds 必须存在（recompute_flags 依赖它）
    th = data.get("meta", {}).get("thresholds") or {}
    if "MOVABLE_MIN" not in th or "MOVABLE_MAX" not in th:
        record("T2b meta.thresholds", "FAIL", "meta.thresholds 缺 MOVABLE_MIN/MAX")
    else:
        record("T2b meta.thresholds", "PASS", f"MOVABLE {th['MOVABLE_MIN']}~{th['MOVABLE_MAX']}")


# ===================== T3 坏文件容错 =====================

def t3_bad_files(tmp: str) -> None:
    src = os.path.join(tmp, "bad_src")
    shutil.rmtree(src, ignore_errors=True)
    board = os.path.join(src, "broken_board")
    os.makedirs(board, exist_ok=True)
    cases = {
        "empty.kicad_pcb": "",
        "garbage.kicad_pcb": "this is not a kicad file at all\n",
        "truncated.kicad_pcb": "(kicad_pcb (version 20240101) (generator \"x\")\n(footprint \"A\"",
    }
    for fn, content in cases.items():
        with open(os.path.join(board, fn), "w", encoding="utf-8") as fh:
            fh.write(content)
    out = os.path.join(tmp, "t3")
    try:
        rc = sm.main(["--src", src, "--out", out, "--workers", "1",
                      "--progress-every", "0", "--write-every", "0"])
    except Exception:
        record("T3 坏文件容错", "FAIL", f"解析坏文件时抛异常：{traceback.format_exc(limit=2)}")
        return
    errs = _count_lines(os.path.join(out, sm.JSONL_ERRS))
    data = _read_json(os.path.join(out, "scan_all.json"))
    rows = data.get("rows", [])
    if rows:
        record("T3 坏文件容错", "FAIL", f"坏文件不应产出结果，但得到 {len(rows)} 行")
    elif errs != len(cases):
        record("T3 坏文件容错", "FAIL", f"错误记录 {errs} 条，应为 {len(cases)}")
    elif rc == 0:
        record("T3 坏文件容错", "WARN", "有失败但退出码为 0（信息性，不影响正确性）")
    else:
        record("T3 坏文件容错", "PASS", f"{len(cases)} 个坏文件全部被记录且未崩溃（退出码 {rc}）")


# ===================== T4 断点续跑 =====================

def t4_resume(src: str, n: int, tmp: str) -> None:
    out = os.path.join(tmp, "t4")
    half = max(1, n // 2)
    try:
        sm.main(["--src", src, "--out", out, "--limit", str(half), "--workers", "2",
                 "--progress-every", "0", "--write-every", "0"])
        c1 = _count_lines(os.path.join(out, sm.JSONL_ROWS))
        sm.main(["--src", src, "--out", out, "--limit", str(n), "--workers", "2",
                 "--progress-every", "0", "--write-every", "0"])
        data = _read_json(os.path.join(out, "scan_all.json"))
        rows = data.get("rows", [])
        rels = [r.get("rel") for r in rows]
    except Exception:
        record("T4 断点续跑", "FAIL", f"抛异常：{traceback.format_exc(limit=2)}")
        return
    if c1 != half:
        record("T4 断点续跑", "FAIL", f"第一批应扫 {half} 块，实际 {c1} 块")
    elif len(rows) != n:
        record("T4 断点续跑", "FAIL", f"合并后应为 {n} 块，实际 {len(rows)} 块")
    elif len(set(rels)) != len(rels):
        dup = len(rels) - len(set(rels))
        record("T4 断点续跑", "FAIL", f"存在 {dup} 条重复记录")
    else:
        record("T4 断点续跑", "PASS", f"分批 {half}+{n - half}={n} 块，无重复无丢失")


# ===================== T5 manifest 对拍（可选） =====================

def t5_manifest(out: str, manifest: str) -> None:
    """与数据提供方 manifest.csv 比对。**不判 FAIL**（口径可能不同），只报告偏差。"""
    if not manifest or not os.path.exists(manifest):
        record("T5 manifest 对拍", "SKIP", "未提供 --manifest")
        return
    try:
        with open(manifest, "r", encoding="utf-8-sig", newline="") as fh:
            mm = {r.get("board"): r for r in csv.DictReader(fh)}
    except Exception as exc:
        record("T5 manifest 对拍", "FAIL", f"读 manifest 失败：{exc}")
        return

    data = _read_json(os.path.join(out, "scan_all.json"))
    rows = data.get("rows", [])
    pairs = [
        ("component_count", "fp_total", int),
        ("movable_components", "movable_cnt", int),
        ("net_count", "net_total", int),
        ("total_pad_count", "pad_total", int),
        ("copper_layer_count", "copper_layer_count", int),
        ("trace_count", "tracks", int),
        ("via_count", "vias", int),
    ]
    lines: List[str] = []
    matched = 0
    for r in rows:
        board = (r.get("rel") or "").replace("\\", "/").split("/")[0]
        m = mm.get(board)
        if not m:
            continue
        matched += 1
        for mkey, skey, cast in pairs:
            try:
                a = int(float(m.get(mkey) or 0))
                b = int(r.get(skey) or 0)
            except (TypeError, ValueError):
                continue
            lines.append(f"{mkey}|{a}|{b}")
        # 面积（浮点，容差 1%）
        try:
            ma = float(m.get("board_area_mm2") or 0)
            sa = float(r.get("bbox_w_mm") or 0) * float(r.get("bbox_h_mm") or 0)
            ok = abs(ma - sa) <= max(1.0, 0.01 * max(ma, sa))
            lines.append(f"board_area_mm2|{ma:.1f}|{sa:.1f}|{'OK' if ok else 'DIFF'}")
        except (TypeError, ValueError):
            pass

    if not matched:
        sample = [(_board_dir(r.get("rel", "")) or "?")[:40] for r in rows[:3]]
        mk = list(mm.keys())[:2]
        record("T5 manifest 对拍", "WARN",
               f"抽样板在 manifest 里一个都没匹配上｜我方板名示例 {sample}｜manifest 板名示例 {mk}")
        return

    agg: Dict[str, List[int]] = {}
    for ln in lines:
        parts = ln.split("|")
        if len(parts) < 3:
            continue
        key = parts[0]
        if key in ("board_area_mm2",):
            agg.setdefault(key, [0, 0])
            agg[key][0 if parts[3] == "OK" else 1] += 1
            continue
        a, b = int(float(parts[1])), int(float(parts[2]))
        agg.setdefault(key, [0, 0])
        agg[key][0 if a == b else 1] += 1

    detail = "；".join(f"{k} 一致 {v[0]}/{v[0] + v[1]}" for k, v in agg.items())
    total_ok = sum(v[0] for v in agg.values())
    total = sum(sum(v) for v in agg.values())
    rate = total_ok / total if total else 0
    status = "PASS" if rate >= 0.95 else "WARN"
    record("T5 manifest 对拍", status, f"匹配 {matched} 块｜逐项一致率 {rate:.1%}｜{detail}")


# ===================== T6 下游兼容 =====================

def t6_downstream(out: str) -> None:
    """产物能否被 analyze_distribution / select_dataset 直接消费。"""
    scan_p = os.path.join(out, "scan_all.json")
    extra_p = os.path.join(out, "scan_extra.json")
    try:
        from dataset_utils.analyze_distribution import _merge_extra, load_rows, recompute_flags
        meta, rows = load_rows(scan_p)
        rows, hit = _merge_extra(rows, extra_p)
        recompute_flags(rows, movable_min=1, movable_max=0, meta=meta)
        kept = [r for r in rows if r.get("pass")]
    except Exception:
        record("T6 下游兼容", "FAIL", f"analyze_distribution 消费失败：{traceback.format_exc(limit=2)}")
        return
    if hit != len(rows):
        record("T6 下游兼容", "FAIL", f"scan_extra 只合并到 {hit}/{len(rows)}，字段会缺")
        return
    # select_dataset.metric_of 需要的字段
    need = ["bbox_w_mm", "bbox_h_mm", "net_total", "pad_total", "fp_total", "copper_layer_count"]
    miss = [k for k in need if k not in (rows[0] if rows else {})]
    if miss:
        record("T6 下游兼容", "FAIL", f"select_dataset 所需字段缺失：{miss}")
        return
    record("T6 下游兼容", "PASS",
           f"合并 {hit} 行｜重算 pass 后保留 {len(kept)} 块｜6 个指标字段齐全")


# ===================== T7 与既有产物逐字段对拍 =====================

REF_FIELDS: List[str] = [
    "fp_total", "fixed_cnt", "movable_cnt", "conv_cnt", "padlike_cnt", "other_cnt",
    "net_total", "net_ge2_cnt", "has_edge_cuts", "rect_ratio",
    "edge_perimeter_mm", "aligned_len_mm", "bbox_w_mm", "bbox_h_mm",
    "curved_len_mm", "curved_frac",
    "pad_total", "pads_with_net", "pads_no_net", "net_pad_pairs", "net_with_pad",
    "copper_layer_count", "tracks", "vias", "zones", "fp_without_pad",
    "mov_max_pads", "mov_max_nets", "all_max_pads", "all_max_nets",
]


def _board_dir(rel: str) -> str:
    """板标识 = 文件名去掉 `.kicad_pcb` 扩展名。

    **不用路径首段**：服务器数据是三层结构 `level_X/<板名>/<板名>.kicad_pcb`，
    首段是 level 目录名（level_1_beginner 等），与 manifest 的 `board` 字段对不上。
    """
    base = os.path.basename((rel or "").replace("\\", "/"))
    return os.path.splitext(base)[0]


def t7_reference(out: str, ref_scan: str, ref_extra: str = "") -> None:
    """新扫描结果 vs 既有 scan_all.json / scan_extra.json 逐字段对拍（板名匹配）。

    这是**最高强度的正确性验证**：同一套解析函数、同一批板，结果必须逐字段相等。
    """
    if not ref_scan or not os.path.exists(ref_scan):
        record("T7 旧产物对拍", "SKIP", "未提供 --reference")
        return
    try:
        ref_rows = _read_json(ref_scan).get("rows", [])
        if ref_extra and os.path.exists(ref_extra):
            ex_rows = _read_json(ref_extra).get("rows", [])
            ex_by = {_board_dir(r.get("rel", "")): r for r in ex_rows}
            for r in ref_rows:
                r.update({k: v for k, v in ex_by.get(_board_dir(r.get("rel", "")), {}).items()
                          if k not in r})
        ref_by = {_board_dir(r.get("rel", "")): r for r in ref_rows}
        new_rows = _read_json(os.path.join(out, "scan_all.json")).get("rows", [])
    except Exception:
        record("T7 旧产物对拍", "FAIL", f"读文件失败：{traceback.format_exc(limit=2)}")
        return

    matched, diffs, missing = 0, [], []
    for nr in new_rows:
        b = _board_dir(nr.get("rel", ""))
        rr = ref_by.get(b)
        if rr is None:
            missing.append(b)
            continue
        matched += 1
        for k in REF_FIELDS:
            if k not in rr:
                continue
            a, c = rr.get(k), nr.get(k)
            same = (a == c)
            if not same and isinstance(a, (int, float)) and isinstance(c, (int, float)):
                same = abs(float(a) - float(c)) <= 1e-9
            if not same:
                diffs.append(f"{b[:24]}.{k}: 旧={a} 新={c}")
    if not matched:
        record("T7 旧产物对拍", "WARN", f"{len(new_rows)} 块新结果在旧产物里一个都没匹配上")
    elif diffs:
        record("T7 旧产物对拍", "FAIL",
               f"匹配 {matched} 块｜{len(diffs)} 处不一致，示例：{diffs[:3]}")
    else:
        record("T7 旧产物对拍", "PASS",
               f"匹配 {matched} 块 × {len(REF_FIELDS)} 字段，逐字段完全一致"
               + (f"（{len(missing)} 块旧产物中不存在，跳过）" if missing else ""))


# ===================== main =====================

def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="scan_metrics 冒烟测试（全量前必跑）",
        epilog="最简用法：python3 dataset_utils/smoke_scan_metrics.py <数据集根目录>")
    ap.add_argument("src_pos", nargs="?", default="",
                    help="数据集根目录（位置参数，最简写法）")
    ap.add_argument("--src", default="", help="数据集根目录（与位置参数等价）")
    ap.add_argument("--n", type=int, default=20, help="抽样块数（默认 20）")
    ap.add_argument("--manifest", default="",
                    help="manifest.csv 路径（默认为 <数据集根>/manifest.csv，存在就用）")
    ap.add_argument("--reference", default="",
                    help="可选：既有 scan_all.json（逐字段对拍，最高强度验证）")
    ap.add_argument("--reference-extra", default="",
                    help="可选：既有 scan_extra.json")
    ap.add_argument("--keep", action="store_true", help="保留临时目录（排查用）")
    args = ap.parse_args(argv)
    args.src = args.src or args.src_pos or os.environ.get("PCB_DATASET_SRC", "")
    if not args.src:
        ap.error("未指定数据集根目录：给位置参数，或用 --src，或设环境变量 PCB_DATASET_SRC")
    if not args.manifest:
        cand = os.path.join(args.src, "manifest.csv")
        if os.path.exists(cand):
            args.manifest = cand
            print(f"[smoke] 自动发现 manifest：{cand}", flush=True)

    files = sm.find_pcb_files(args.src)
    if not files:
        print(f"[smoke] {args.src} 下没有 .kicad_pcb，无法测试")
        return 2
    n = min(args.n, len(files))
    print(f"[smoke] 源 {args.src}")
    print(f"[smoke] 共 {len(files)} 个 .kicad_pcb，抽样 {n} 块做测试\n", flush=True)

    tmp = tempfile.mkdtemp(prefix="smoke_scan_")
    try:
        out = t1_basic(args.src, n, tmp)
        if out:
            t2_fields(out)
        t3_bad_files(tmp)
        t4_resume(args.src, n, tmp)
        if out:
            t5_manifest(out, args.manifest)
            t6_downstream(out)
            t7_reference(out, args.reference, args.reference_extra)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"[smoke] 临时目录保留：{tmp}")

    print("\n" + "=" * 70)
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_warn = sum(1 for _, s, _ in RESULTS if s == "WARN")
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    for name, status, msg in RESULTS:
        print(f"{name:<20} {status:<5} {msg}")
    print("=" * 70)
    print(f"汇总：PASS {n_pass}｜WARN {n_warn}｜FAIL {n_fail}｜SKIP {n_skip}")
    if n_fail:
        print("结论：**不通过**，先修问题再跑全量。")
        return 1
    print("结论：通过，可以跑全量。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
