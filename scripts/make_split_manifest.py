# -*- coding: utf-8 -*-
"""把官方 splits.json 转成下游/VGAE 使用的 train/val/test 板名清单。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List


def board_of_rel(rel: str) -> str:
    p = Path(rel.replace("\\", "/"))
    return p.parent.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=os.path.join("result", "split_85_5_10", "splits.json"))
    ap.add_argument("--out", default=os.path.join("result", "splits_full.json"))
    args = ap.parse_args()
    with open(args.splits, encoding="utf-8") as f:
        d = json.load(f)
    groups: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for e in d["boards"]:
        s = str(e["split"])
        if s == "val":
            g = "val"
        elif s == "test":
            g = "test"
        elif s.startswith("b"):
            g = "train"
        else:
            raise ValueError(f"未知 split: {s}")
        groups[g].append(board_of_rel(e["rel"]))
    for g in groups:
        groups[g] = sorted(set(groups[g]))
    # 板名必须唯一、组间不相交
    seen = set()
    for g, names in groups.items():
        for n in names:
            if n in seen:
                raise ValueError(f"板名重复/跨组: {n}")
            seen.add(n)
    out = {"source": os.path.abspath(args.splits), "groups": groups,
           "counts": {g: len(v) for g, v in groups.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out["counts"], ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
