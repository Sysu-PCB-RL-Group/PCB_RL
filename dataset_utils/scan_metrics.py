"""大规模数据集扫描器（纯文本解析 / 多进程 / 断点续跑 / 无需 KiCad）。

解决的三个问题：
  1. **两遍解析 → 一遍**：`analyze_pcb_text` 与 `extract_one` 共用同一次 `_sexp_parse`
     结果（两者都支持 `root=` 入参），解析开销减半；
  2. **单进程 → 多进程**：每块板互相独立，按 CPU 核数并行；
  3. **中断即全丢 → 断点续跑**：每完成一块立即追加一行 jsonl，重跑自动跳过已完成。

输出与现有 `scripts/kicad_board_scan.py scan` + `extract_pad_stats.py` **完全兼容**：
  <out>/scan_all.json      (meta + rows)   ← 可直接喂 analyze_distribution / select_dataset
  <out>/scan_extra.json    (meta + rows + errors)
  <out>/scan_metrics.jsonl 断点续跑用（逐板一行，含 ok 标记）
  <out>/scan_errors.jsonl  失败清单

用法：
  python dataset_utils/scan_metrics.py --src <数据根> --out result/scan30k
  python dataset_utils/scan_metrics.py --src <数据根> --out result/scan30k --workers 32
  python dataset_utils/scan_metrics.py --src <数据根> --out result/scan30k --limit 20   # 冒烟
  python dataset_utils/scan_metrics.py --src <数据根> --out result/scan30k --no-resume  # 重跑全量
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.kicad_board_scan import (  # noqa: E402
    CONV_ABS_MIN, CONV_RATIO_MIN, EDGE_TOL_MM, MAX_CANDIDATES, MOVABLE_MAX, MOVABLE_MIN,
    NET_MIN, RECT_RATIO_MIN, TIER_QUOTA, TIERS,
    _SCAN_FIELDS, _sexp_parse, analyze_pcb_text, pass_flags, passes, src_group_of,
)
from dataset_utils.extract_pad_stats import extract_one  # noqa: E402

JSONL_ROWS = "scan_metrics.jsonl"
JSONL_ERRS = "scan_errors.jsonl"

# extract_one 额外产出的字段（与 scan_extra.json 保持一致）
EXTRA_FIELDS: List[str] = [
    "pad_total", "pads_with_net", "pads_no_net", "net_pad_pairs", "net_with_pad",
    "copper_layer_count", "copper_layers", "tracks", "vias", "zones", "fp_without_pad",
    "mov_max_pads", "mov_max_nets", "all_max_pads", "all_max_nets",
]


# ===================== 完整性检查（截断文件检测） =====================

def _paren_balanced(text: str) -> bool:
    """精确括号平衡检查（正确处理字符串与转义）。慢路径，仅在快速检查可疑时调用。"""
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not in_str


def looks_truncated(text: str) -> bool:
    """判断文件是否疑似截断/损坏。

    `_sexp_parse` 对未闭合的括号是**静默容忍**的（少几个 `)` 也能解析出树），
    会把截断文件当正常板子分析 ⇒ 必须在这里拦掉。

    策略：先用 C 级 `str.count` 快速比对括号总数（健康文件走这条路，开销可忽略）；
    数量不等时再做精确检查（排除字符串内不成对括号的假阳性）。
    """
    if text.count("(") == text.count(")"):
        return False
    return not _paren_balanced(text)


# ===================== 单个文件扫描（worker 内执行，必须可 pickle） =====================

def scan_one(job: Tuple[str, str, str]) -> Dict[str, Any]:
    """扫一块板。`job = (abs_path, rel, src_dir)`。

    任何异常都被捕获并作为 error 记录返回，**绝不向上抛**（一块坏板不能中断整批）。
    """
    path, rel, src_dir = job
    try:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"文件不存在：{path}")
        # 保护：超大文件先看体积（正常板子 < 50 MB，超过多半是异常导出）
        size = os.path.getsize(path)
        if size == 0:
            raise ValueError("空文件（0 字节）")
        if size > 200 * 1024 * 1024:
            raise ValueError(f"文件过大（{size / 1024 / 1024:.0f} MB），跳过分解析")
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if not text.strip():
            raise ValueError("文件无有效内容")
        if looks_truncated(text):
            raise ValueError("文件疑似截断/损坏（S-expression 括号不平衡）")
        root = _sexp_parse(text)
        del text                      # 及时释放原文（AST 里的字符串是切片副本）
        a = analyze_pcb_text(path, root=root)   # ← 复用同一棵树
        e = extract_one(path, root=root)        # ← 复用同一棵树（不再解析第二遍）

        row: Dict[str, Any] = {k: a[k] for k in _SCAN_FIELDS if k in a}
        row["file"] = path
        row["rel"] = rel
        row["src_group"] = src_group_of(path, src_dir)
        row["name"] = os.path.basename(path)
        row.update(pass_flags(a))
        row["pass"] = passes(a)
        for k in EXTRA_FIELDS:
            row[k] = e.get(k)
        return {"ok": True, "rel": rel, "row": row}
    except Exception as exc:  # noqa: BLE001  坏文件不中断整批
        return {"ok": False, "rel": rel, "file": path,
                "error": f"{type(exc).__name__}: {exc}"}


# ===================== 文件枚举 / 断点续跑 =====================

def find_pcb_files(src_dir: str, skip_history: bool = True,
                   limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """枚举 `*.kicad_pcb`，返回 [(abs_path, rel)]，按相对路径排序（确定性）。

    - 默认跳过 `.history/`（KiCad 自动历史备份，与正式文件重复）；
    - 按 `realpath` 去重（防符号链接重复扫描）。
    """
    if not os.path.isdir(src_dir):
        raise SystemExit(f"[scan] 源目录不存在：{src_dir}")
    seen_real: set = set()
    out: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        if skip_history:
            dirs[:] = [d for d in dirs if d != ".history"]
        for f in sorted(files):
            if not f.lower().endswith(".kicad_pcb"):
                continue
            p = os.path.join(root, f)
            try:
                real = os.path.realpath(p)
            except OSError:
                real = p
            if real in seen_real:
                continue
            seen_real.add(real)
            out.append((p, os.path.relpath(p, src_dir)))
    out.sort(key=lambda t: t[1])
    return out[:limit] if limit else out


def load_done(out_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set]:
    """读断点：返回 (rows, errors, done_rels)。损坏的行会被跳过并计数。"""
    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    done: set = set()
    p_rows = os.path.join(out_dir, JSONL_ROWS)
    p_errs = os.path.join(out_dir, JSONL_ERRS)
    bad = 0
    if os.path.exists(p_rows):
        with open(p_rows, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1          # 上次被打断时写坏的最后一行
                    continue
                if obj.get("ok") and obj.get("row"):
                    rows.append(obj["row"])
                    if obj["row"].get("rel"):
                        done.add(obj["row"]["rel"])
                elif obj.get("rel"):
                    errors.append(obj)
                    done.add(obj["rel"])
    if os.path.exists(p_errs):
        with open(p_errs, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                errors.append(obj)
                if obj.get("rel"):
                    done.add(obj["rel"])
    if bad:
        print(f"[scan] 注意：断点文件里有 {bad} 行损坏（上次中断残留），已跳过", flush=True)
    return rows, errors, done


def _append_line(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ===================== 合并输出 =====================

def write_outputs(out_dir: str, rows: List[Dict[str, Any]], errors: List[Dict[str, Any]],
                  meta_extra: Dict[str, Any]) -> None:
    """写出与现有脚本兼容的 scan_all.json / scan_extra.json。"""
    os.makedirs(out_dir, exist_ok=True)
    thresholds = {
        "RECT_RATIO_MIN": RECT_RATIO_MIN,
        "EDGE_TOL_MM": EDGE_TOL_MM,
        "MOVABLE_MIN": MOVABLE_MIN,
        "MOVABLE_MAX": MOVABLE_MAX,
        "CONV_ABS_MIN": CONV_ABS_MIN,
        "CONV_RATIO_MIN": CONV_RATIO_MIN,
        "NET_MIN": NET_MIN,
        "TIERS": [list(t) for t in TIERS],
        "TIER_QUOTA": TIER_QUOTA,
        "MAX_CANDIDATES": MAX_CANDIDATES,
    }
    all_meta = {"engine": "sexp-text-mp", "ok": len(rows), "failed": len(errors),
                "thresholds": thresholds, **meta_extra}
    all_p = os.path.join(out_dir, "scan_all.json")
    with open(all_p, "w", encoding="utf-8") as fh:
        json.dump({"meta": all_meta, "rows": rows}, fh, ensure_ascii=False, indent=1)

    extra_meta = {"engine": "sexp-text-mp", "ok": len(rows), "failed": len(errors),
                  **meta_extra}
    ex_p = os.path.join(out_dir, "scan_extra.json")
    with open(ex_p, "w", encoding="utf-8") as fh:
        json.dump({"meta": extra_meta, "rows": rows, "errors": errors}, fh,
                  ensure_ascii=False, indent=1)
    print(f"[scan] 写出 {all_p}（{len(rows)} 行）", flush=True)
    print(f"[scan] 写出 {ex_p}（{len(rows)} 行）", flush=True)


def iter_jobs(files: Sequence[Tuple[str, str]], done: set, src_dir: str) -> Iterator[Tuple[str, str, str]]:
    for path, rel in files:
        if rel in done:
            continue
        yield (path, rel, src_dir)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="大规模数据集扫描（纯文本 / 多进程 / 断点续跑）",
        epilog="最简用法：python3 dataset_utils/scan_metrics.py <数据集根目录>")
    ap.add_argument("src_pos", nargs="?", default="",
                    help="数据集根目录（位置参数，最简写法）")
    ap.add_argument("--src", default="", help="数据集根目录（与位置参数等价）")
    ap.add_argument("--out", default=os.path.join("result", "scan_metrics"),
                    help="输出目录（默认 result/scan_metrics）")
    ap.add_argument("--workers", type=int, default=0,
                    help="进程数（0 = min(32, CPU 核数)）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只扫前 N 个文件（冒烟用；0 = 全部）。注意与断点续跑叠加时按去重后顺序")
    ap.add_argument("--no-resume", action="store_true", help="忽略断点，从头扫（会重写 jsonl）")
    ap.add_argument("--keep-history", action="store_true", help="不跳过 .history 目录")
    ap.add_argument("--progress-every", type=int, default=100, help="每 N 块打印一次进度")
    ap.add_argument("--write-every", type=int, default=200,
                    help="每 N 块落一次合并产物（中途断电也能拿到大部分结果）")
    args = ap.parse_args(argv)
    args.src = args.src or args.src_pos or os.environ.get("PCB_DATASET_SRC", "")
    if not args.src:
        ap.error("未指定数据集根目录：给位置参数，或用 --src，或设环境变量 PCB_DATASET_SRC")

    t0 = time.time()
    files = find_pcb_files(args.src, skip_history=not args.keep_history,
                           limit=args.limit or None)
    total = len(files)
    if not total:
        print(f"[scan] {args.src} 下没有 .kicad_pcb，退出")
        return 2
    os.makedirs(args.out, exist_ok=True)

    if args.no_resume:
        for f in (JSONL_ROWS, JSONL_ERRS):
            p = os.path.join(args.out, f)
            if os.path.exists(p):
                os.remove(p)
    rows, errors, done = load_done(args.out)

    todo = list(iter_jobs(files, done, args.src))
    workers = args.workers or min(32, os.cpu_count() or 4)
    print(f"[scan] 源目录 {args.src}")
    print(f"[scan] 文件 {total}｜已完成 {len(done)}｜待扫 {len(todo)}｜并行 {workers} 进程",
          flush=True)
    if not todo:
        write_outputs(args.out, rows, errors,
                      {"total": total, "src_dir": os.path.abspath(args.src),
                       "elapsed_s": round(time.time() - t0, 1)})
        print("[scan] 没有待扫文件（全部已完成）", flush=True)
        return 0

    p_rows = os.path.join(args.out, JSONL_ROWS)
    p_errs = os.path.join(args.out, JSONL_ERRS)
    n_err = len(errors)
    processed = 0
    t1 = time.time()

    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(scan_one, job): job for job in todo}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001  worker 崩溃（内存/被杀等）
                    res = {"ok": False, "rel": job[1], "file": job[0],
                           "error": f"worker 崩溃：{type(exc).__name__}: {exc}"}
                if res.get("ok"):
                    rows.append(res["row"])
                    _append_line(p_rows, res)
                else:
                    errors.append(res)
                    n_err += 1
                    _append_line(p_errs, res)
                processed += 1
                if args.progress_every and processed % args.progress_every == 0:
                    el = time.time() - t1
                    rate = processed / el if el > 0 else 0
                    eta = (len(todo) - processed) / rate if rate > 0 else 0
                    print(f"[scan] {processed}/{len(todo)}  ok={len(rows)} failed={n_err} "
                          f"| {rate:.1f} 块/秒 | 预计剩余 {eta / 60:.1f} 分钟", flush=True)
                if args.write_every and processed % args.write_every == 0:
                    write_outputs(args.out, rows, errors,
                                  {"total": total, "src_dir": os.path.abspath(args.src),
                                   "elapsed_s": round(time.time() - t0, 1)})
    except KeyboardInterrupt:
        print(f"\n[scan] 收到中断：已完成 {len(rows)} 块已落盘（{p_rows}），重跑可续扫", flush=True)
        write_outputs(args.out, rows, errors,
                      {"total": total, "src_dir": os.path.abspath(args.src),
                       "elapsed_s": round(time.time() - t0, 1), "interrupted": True})
        return 130

    el = time.time() - t0
    write_outputs(args.out, rows, errors,
                  {"total": total, "src_dir": os.path.abspath(args.src),
                   "elapsed_s": round(el, 1), "workers": workers})
    print(f"[scan] 完成：共 {total} 块｜成功 {len(rows)}｜失败 {n_err}｜"
          f"用时 {el / 60:.1f} 分钟（{el / max(len(todo), 1):.3f} 秒/块）", flush=True)
    if n_err:
        print(f"[scan] 失败清单：{p_errs}", flush=True)
    return 0 if not n_err else 1


if __name__ == "__main__":
    raise SystemExit(main())
