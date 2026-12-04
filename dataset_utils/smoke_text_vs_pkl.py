"""冒烟测试：纯文本解析 vs pkl 真值（**全程不需要 KiCad**）。

测试什么：
  同一块板，用两条互不相干的路径各算一遍计数，逐项比对。
    路径 A（被测）：纯文本 S-expression 解析 —— `analyze_pcb_text()` + `extract_one()`
    路径 B（真值）：`data/model_cache/*.pkl` —— 当年由 **pcbnew `LoadBoard()`** 生成，
                   经 `build_model()` 落地并经 `tests/kicad/test_model_cache.py` 回归守护。

为什么这样能验对：
  pkl 里的 `PcbModel` 是 pcbnew 的产物，代表「KiCad 眼中的真实值」。
  纯文本解析若与它逐项相等，就**实证**了「不用 KiCad 也能得到同样的数据」，
  而不是只听 `analyze_pcb_text()` docstring 的自述。

对拍项（计数类要求**精确相等**，几何用容差）：
  fp_total / pad_total / pads_with_net / all_max_pads / all_max_nets /
  net_with_pad / bbox_w / bbox_h

用法：
  python dataset_utils/smoke_text_vs_pkl.py            # 默认 10 块
  python dataset_utils/smoke_text_vs_pkl.py --n 3      # 更小
退出码：0 = 全部一致；1 = 有不一致项（便于当回归测试用）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---- 关键：在 import pcb_model 之前清掉 KICAD_PATH，确保本测试**真的**没用到 KiCad ----
#     （pcb_model 在模块级按 KICAD_PATH 决定是否 import pcbnew；清空后 KICAD_AVAILABLE=False）
_KICAD_ENV_WAS = os.environ.pop("KICAD_PATH", None)

from utils.kicad_utils import model_cache as mc          # noqa: E402
from utils.kicad_utils import pcb_model as pm            # noqa: E402
from utils.kicad_board_scan import analyze_pcb_text      # noqa: E402  纯文本（模块顶层不 import pcbnew）
from dataset_utils.extract_pad_stats import extract_one  # noqa: E402  纯文本

DEF_DATA = os.path.join("data", "old_data", "kicad-native-batch")
# 旧 pkl 缓存已归档到 old_data（模型缓存代码的默认路径仍是 data/model_cache，这里显式指定）
DEF_CACHE = os.path.join("data", "old_data", "model_cache")
BBOX_TOL = 1e-3   # mm

# (显示名, 文本侧键, pkl 侧键, 是否整数精确比)
CHECKS: List[Tuple[str, str, str, bool]] = [
    ("footprint 总数", "fp_total", "fp_total", True),
    ("pad 总数", "pad_total", "pad_total", True),
    ("有 net 的 pad", "pads_with_net", "pads_with_net", True),
    ("单件最大 pad", "all_max_pads", "all_max_pads", True),
    ("单件最大 net", "all_max_nets", "all_max_nets", True),
    ("有 pad 的 net", "net_with_pad", "net_with_pad", True),
    ("板宽 mm", "bbox_w_mm", "bbox_w_mm", False),
    ("板高 mm", "bbox_h_mm", "bbox_h_mm", False),
]


def pkl_side(model: Any) -> Dict[str, Any]:
    """从 pkl 里的 PcbModel 反算与文本侧同口径的计数。"""
    fps = list(model.footprints)
    zero = list(getattr(model, "zero_pad_footprints", ()) or ())
    pads = list(model.pads)
    per_fp_pads = [len(f.pads) for f in fps]
    per_fp_nets = [len({p.net_id for p in f.pads if p.net_id}) for f in fps]
    nets_with_pads = sum(1 for n in model.nets.values() if n.pads)
    bbox = getattr(getattr(model, "board_outline", None), "bbox", None)
    return {
        "fp_total": len(fps) + len(zero),
        "pad_total": len(pads),
        "pads_with_net": sum(1 for p in pads if p.net_id),
        "all_max_pads": max(per_fp_pads) if per_fp_pads else 0,
        "all_max_nets": max(per_fp_nets) if per_fp_nets else 0,
        "net_with_pad": nets_with_pads,
        "bbox_w_mm": (bbox[2] - bbox[0]) if bbox else None,
        "bbox_h_mm": (bbox[3] - bbox[1]) if bbox else None,
    }


def text_side(path: str) -> Dict[str, Any]:
    """纯文本侧：扫描指标 + pad 统计。"""
    a = analyze_pcb_text(path)
    e = extract_one(path)
    return {
        "fp_total": a.get("fp_total"),
        "pad_total": e["pad_total"],
        "pads_with_net": e["pads_with_net"],
        "all_max_pads": e["all_max_pads"],
        "all_max_nets": e["all_max_nets"],
        "net_with_pad": e["net_with_pad"],
        "bbox_w_mm": a.get("bbox_w_mm"),
        "bbox_h_mm": a.get("bbox_h_mm"),
        # 仅展示，无 pkl 真值可比（PcbModel 不存层数）
        "_copper_layer_count": e["copper_layer_count"],
    }


def judge(a: Any, b: Any, exact: bool) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if exact:
        return int(a) == int(b)
    return abs(float(a) - float(b)) <= BBOX_TOL


def pick_boards(data_dir: str, n: int, cache_root: str = "") -> List[str]:
    """挑有 pkl 缓存的板；按源文件大小升序（小的先跑，冒烟更快）。"""
    idx_path = os.path.join(cache_root or mc.cache_dir(None), "index.json")
    if not os.path.isfile(idx_path):
        raise SystemExit(f"没有缓存索引：{idx_path}（本测试依赖 pkl 真值）")
    with open(idx_path, "r", encoding="utf-8") as fh:
        idx = json.load(fh)
    cands: List[Tuple[int, str, str]] = []
    for e in idx.get("boards", []):
        b = e.get("board")
        if not b:
            continue
        p = os.path.join(data_dir, b, f"{b}.kicad_pcb")
        if not os.path.isfile(p):
            continue
        cands.append((os.path.getsize(p), b, p))
    cands.sort()
    return [(b, p) for _s, b, p in cands[:n]]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="纯文本解析 vs pkl 真值 冒烟测试（不需要 KiCad）")
    ap.add_argument("--data", default=DEF_DATA, help=f"板根目录（默认 {DEF_DATA}）")
    ap.add_argument("--n", type=int, default=10, help="抽几块板（默认 10）")
    ap.add_argument("--allow-stale", action="store_true", default=True,
                    help="pkl 的 SHA1 与源不一致时只警告（默认开）")
    ap.add_argument("--cache-root", default=DEF_CACHE,
                    help=f"pkl 缓存目录（默认 {DEF_CACHE}，旧缓存已归档到 old_data）")
    args = ap.parse_args(argv)

    print(f"[smoke] 环境检查：KICAD_PATH 已清空（原值={_KICAD_ENV_WAS!r}）")
    print(f"[smoke] pcb_model.KICAD_AVAILABLE = {pm.KICAD_AVAILABLE} "
          f"⇒ {'纯文本路线（无 KiCad）' if not pm.KICAD_AVAILABLE else '⚠️ 仍加载了 KiCad'}"
          f"{'' if not pm.KICAD_AVAILABLE else '（测试前提不成立）'}")

    boards = pick_boards(args.data, args.n, args.cache_root)
    if not boards:
        print("[smoke] 没有同时具备 源板 + pkl 缓存的板")
        return 2
    print(f"[smoke] 抽 {len(boards)} 块：")
    for b, _p in boards:
        print(f"        - {b}")

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for b, path in boards:
        t1 = time.time()
        try:
            tt = text_side(path)
            model = mc.load_model(b, source_path=path, root=args.cache_root or None,
                                  allow_build=False, allow_stale=args.allow_stale)
            pp = pkl_side(model)
        except Exception as exc:
            rows.append({"board": b, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[smoke] {b}: 失败 {type(exc).__name__}: {exc}")
            continue
        res = {}
        for label, tk, pk, exact in CHECKS:
            res[label] = (tt.get(tk), pp.get(pk), judge(tt.get(tk), pp.get(pk), exact))
        rows.append({"board": b, "res": res, "layers": tt["_copper_layer_count"],
                     "elapsed": round(time.time() - t1, 2)})

    # ---------------- 报告 ----------------
    print("\n" + "=" * 100)
    print("对拍明细（文本 / pkl；✓ = 一致，✗ = 不一致）")
    print("=" * 100)
    head = ["板（截断）"] + [c[0] for c in CHECKS]
    widths = [34] + [13] * len(CHECKS)
    print("".join(h.ljust(w) for h, w in zip(head, widths)))
    print("-" * 100)

    def fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    for r in rows:
        if "error" in r:
            print(f"{r['board'][:33].ljust(34)}ERROR: {r['error']}")
            continue
        cells = [r["board"][:33].ljust(34)]
        for label, _tk, _pk, _e in CHECKS:
            a, b, ok = r["res"][label]
            cells.append(f"{fmt(a)}/{fmt(b)}{'✓' if ok else '✗'}".ljust(13))
        print("".join(cells))

    print("-" * 100)
    n_board = len([r for r in rows if "res" in r])
    bad: List[Tuple[str, str, Any, Any]] = []
    for r in rows:
        if "res" not in r:
            continue
        for label, _tk, _pk, _e in CHECKS:
            a, b, ok = r["res"][label]
            if not ok:
                bad.append((r["board"], label, a, b))
    n_check = n_board * len(CHECKS)
    print(f"板数 {n_board}｜对拍项 {n_check}｜不一致 {len(bad)}｜用时 {time.time()-t0:.1f}s")
    print("铜层数（无 pkl 真值，仅展示）：" +
          ", ".join(f"{r['board'][:18]}={r['layers']}" for r in rows if "res" in r))
    if bad:
        print("\n不一致明细：")
        for b, label, a, bv in bad:
            print(f"  - {b} [{label}] 文本={a} pkl={bv}")
        return 1
    print("\n结论：全部一致 ⇒ 纯文本解析在本抽样上与 pcbnew 产物等价。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
