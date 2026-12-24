# -*- coding: utf-8 -*-
"""无 KiCad 环境：用纯文本 `.kicad_pcb` 解析生成 PcbModel cache（供 PcbEnv/伪 DQN 合法 mask 用）。

与 scripts/dump_models.py 的区别：
- 不调用 pcbnew / KiCad；复用 build_x_text.parse_model_text() 的 S-expression 几何解析；
- 生成 data/model_cache_text/{index.json, <board>.pkl}；PcbEnv 通过 --cache-dir 读取即可；
- 当前文本模型不包含 vias / keepouts / board_slots（解析器置空），因此 PcbEnv 合法 mask
  只检查板框 + footprint pad AABB/层/间距；这是“可接受的轻微偏差”版本。

用法（服务器，源板目录 boards_flat 是符号链接到 board_archive）：
  python scripts/dump_models_text.py --src ~/work/pcbdata/boards_flat \
      --out data/model_cache_text --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_x_text as bxt  # noqa: E402
from utils.kicad_utils import model_cache as mc  # noqa: E402


def _worker(args: Tuple[str, str, str]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    board, src_root, out_root = args
    d = os.path.join(src_root, board)
    try:
        p = bxt._pick_pcb_in_dir(d)
        if not p:
            return None, {"board": board, "error": "no .kicad_pcb found"}
        model, _flags = bxt.parse_model_text(p, board)
        header = mc.dump_model(model, p, root=out_root)
        return header, None
    except Exception:
        return None, {"board": board, "error": traceback.format_exc()}


def main() -> int:
    ap = argparse.ArgumentParser(description="纯文本解析 .kicad_pcb → PcbModel cache（无需 KiCad）")
    ap.add_argument("--src", default=os.path.join(os.path.expanduser("~"), "work", "pcbdata", "boards_flat"),
                    help="源板目录（每板一个子目录/符号链接，如 boards_flat/<board>/）")
    ap.add_argument("--out", default=os.path.join("data", "model_cache_text"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--boards", nargs="*", default=None, help="只处理指定板名")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    src = os.path.abspath(os.path.expanduser(args.src))
    out = os.path.abspath(args.out)
    if not os.path.isdir(src):
        print(f"源目录不存在：{src}")
        return 2
    if args.boards:
        boards = [b for b in args.boards if os.path.isdir(os.path.join(src, b))]
        missing = [b for b in args.boards if b not in set(boards)]
        if missing:
            print(f"缺少板目录：{missing[:5]}")
    else:
        boards = []
        for b in sorted(os.listdir(src)):
            if os.path.isdir(os.path.join(src, b)):
                boards.append(b)
    if args.limit:
        boards = boards[:int(args.limit)]
    if not boards:
        print("没有可处理的板")
        return 2
    os.makedirs(out, exist_ok=True)
    print(f"src={src} boards={len(boards)} out={out} workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    headers: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    tasks = [(b, src, out) for b in boards]
    if args.workers <= 1:
        for i, t in enumerate(tasks, 1):
            h, e = _worker(t)
            if h is not None:
                headers.append(h)
            if e is not None:
                errors.append(e)
            if i % 500 == 0:
                print(f"[{i}/{len(tasks)}] ok={len(headers)} err={len(errors)} {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(_worker, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    h, e = fut.result()
                except Exception:
                    h, e = None, {"board": futs[fut], "error": traceback.format_exc()}
                if h is not None:
                    headers.append(h)
                if e is not None:
                    errors.append(e)
                if i % 500 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] ok={len(headers)} err={len(errors)} {time.perf_counter()-t0:.1f}s", flush=True)
    headers.sort(key=lambda h: str(h.get("board", "")))
    idx = mc.write_index(headers, root=out)
    with open(os.path.join(out, "errors.json"), "w", encoding="utf-8") as fh:
        json.dump(errors, fh, ensure_ascii=False, indent=2)
    print(f"done: cached={len(headers)} errors={len(errors)} index={idx} elapsed={time.perf_counter()-t0:.1f}s")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
