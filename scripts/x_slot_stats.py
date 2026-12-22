# -*- coding: utf-8 -*-
"""统计 raw x 的 N/M/K 分布，辅助全量槽位选择。"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _stats(a: List[int]) -> Dict[str, Any]:
    x = np.asarray(a, dtype=np.int64)
    if x.size == 0:
        return {}
    qs = {f"p{int(p*1000)}": float(np.quantile(x, p)) for p in (0.5, 0.9, 0.95, 0.99, 0.999)}
    return {"n": int(x.size), "min": int(x.min()), "max": int(x.max()),
            "mean": float(x.mean()), **{k: float(v) for k, v in qs.items()}}


def _next_pow2(v: int) -> int:
    if v <= 1:
        return 1
    return 1 << (int(v - 1).bit_length())


def _load_meta(path: str) -> List[Dict[str, Any]]:
    if os.path.isdir(path):
        path = os.path.join(path, "index.json")
    if os.path.basename(path) == "index.json":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        rows = d.get("boards", [])
        out = []
        for e in rows:
            m = e.get("meta")
            if not m:
                p = e.get("path") or os.path.join(os.path.dirname(path), "boards", f"{e.get('board')}.npz")
                if os.path.isfile(p):
                    with np.load(p, allow_pickle=False) as z:
                        m = json.loads(str(z["meta"]))
            if m:
                out.append(m)
        return out
    # directory of boards
    out = []
    for fn in sorted(os.listdir(path)):
        if fn.endswith(".npz"):
            with np.load(os.path.join(path, fn), allow_pickle=False) as z:
                out.append(json.loads(str(z["meta"])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="x 目录或 index.json / boards 目录")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    metas = _load_meta(args.src)
    if not metas:
        print("没有读到 meta")
        return 2
    vals = {k: [int(m.get(k, 0)) for m in metas]
            for k in ("n_components", "n_pads", "n_signal_nets")}
    fields = {"N": vals["n_components"], "M": vals["n_pads"], "K": vals["n_signal_nets"]}
    report = {"n_boards": len(metas), "fields": {}}
    for name, a in fields.items():
        s = _stats(a)
        mx = max(int(x) for x in a)
        p999 = int(math.ceil(s.get("p999", mx)))
        report["fields"][name] = {
            **s,
            "max": mx,
            "next_pow2_max": _next_pow2(mx),
            "next_pow2_p999": _next_pow2(max(1, p999)),
        }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
