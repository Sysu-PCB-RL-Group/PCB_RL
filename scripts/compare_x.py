# -*- coding: utf-8 -*-
"""逐字段对拍两份 raw x 目录（例如 KiCad build_x vs build_x_text）。

用法：
    python scripts/compare_x.py --a result/x_b0 --b result/_x_text_b0_all \
        --report result/x_text_vs_kicad_b0.json

统计：
- 结构字段（要求逐元素完全相等）：N/M/K 计数、component_id、node_type_id、node_is_movable、
  component_pad_ptr/ids、pad_com_id/pad_net_id/pad_layer_relation、G_net_ptr/G_component_ids
- 连续字段最大绝对差：board、node_w/h（当前 schema 为 mm；与旧 norm 比较时按 board 归一到归一化值）、node_state、pad_x/y/w/h、net_array
- 板框 bbox 差：区分 KiCad GetBoardPolygonOutlines 跨进程/严格-推断差异导致的 <= stroke/2 偏移
- spatial_fine/spatial_coarse 差异：最大差值与 >1e-4 像素数
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

STRUCT_FIELDS = (
    "node_type_id", "node_is_movable",
    "component_pad_ptr", "component_pad_ids",
    "pad_com_id", "pad_net_id", "pad_layer_relation",
    "G_net_ptr", "G_component_ids",
)
CONT_FIELDS = (
    "board", "node_state",
    "pad_x", "pad_y", "pad_w", "pad_h", "net_array",
)
CONT_REPORT_KEYS = (
    "board", "node_w_norm", "node_h_norm", "node_state",
    "pad_x", "pad_y", "pad_w", "pad_h", "net_array",
)
SPATIAL_FIELDS = ("spatial_fine", "spatial_coarse")


def _component_id(d: Dict[str, Any]) -> np.ndarray:
    if "component_id" in d:
        return np.asarray(d["component_id"])
    n = len(d["node_type_id"])
    return np.arange(n, dtype=np.int32)


def _node_wh_norm(d: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """统一成归一化尺寸：新 schema 用 node_w_mm/board L；旧 schema 直接 node_w_norm。"""
    L = max(float(d["board"][0]), 1e-9)
    H = max(float(d["board"][1]), 1e-9)
    if "node_w_mm" in d:
        return (np.asarray(d["node_w_mm"], dtype=np.float64) / L,
                np.asarray(d["node_h_mm"], dtype=np.float64) / H)
    return (np.asarray(d["node_w_norm"], dtype=np.float64),
            np.asarray(d["node_h_norm"], dtype=np.float64))


def _load(path: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["_meta"] = json.loads(str(d["meta"]))
    return d


def _boards(x_dir: str) -> Dict[str, str]:
    bdir = os.path.join(x_dir, "boards")
    return {f[:-4]: os.path.join(bdir, f)
            for f in sorted(os.listdir(bdir)) if f.endswith(".npz")}


def compare_one(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ma, mb = a["_meta"], b["_meta"]
    out["counts"] = {"a": [ma.get("n_components"), ma.get("n_pads"), ma.get("n_signal_nets")],
                     "b": [mb.get("n_components"), mb.get("n_pads"), mb.get("n_signal_nets")]}
    out["counts_equal"] = out["counts"]["a"] == out["counts"]["b"]
    struct_bad = []
    ca, cb = _component_id(a), _component_id(b)
    if ca.shape != cb.shape:
        struct_bad.append(f"component_id:shape{ca.shape}/{cb.shape}")
    elif not np.array_equal(ca, cb):
        struct_bad.append(f"component_id:diff{int((ca != cb).sum())}/{ca.size}")
    for k in STRUCT_FIELDS:
        if k not in a or k not in b:
            struct_bad.append(f"{k}:missing")
        elif a[k].shape != b[k].shape:
            struct_bad.append(f"{k}:shape{a[k].shape}/{b[k].shape}")
        elif not np.array_equal(a[k], b[k]):
            struct_bad.append(f"{k}:diff{int((a[k] != b[k]).sum())}/{a[k].size}")
    out["struct_bad"] = struct_bad
    out["struct_ok"] = bool(out["counts_equal"] and not struct_bad)

    bb_a = np.asarray(ma.get("board_bbox", []), dtype=np.float64)
    bb_b = np.asarray(mb.get("board_bbox", []), dtype=np.float64)
    out["bbox_diff"] = float(np.abs(bb_a - bb_b).max()) if bb_a.shape == bb_b.shape == (4,) else 999.0
    out["bbox_a"] = bb_a.tolist()
    out["bbox_b"] = bb_b.tolist()

    cont: Dict[str, float] = {}
    for k in CONT_FIELDS:
        if k not in a or k not in b or a[k].shape != b[k].shape:
            cont[k] = 999.0
        elif a[k].size == 0:
            cont[k] = 0.0
        else:
            cont[k] = float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
    wa, ha = _node_wh_norm(a)
    wb, hb = _node_wh_norm(b)
    cont["node_w_norm"] = float(np.abs(wa - wb).max()) if wa.shape == wb.shape and wa.size else (
        0.0 if wa.shape == wb.shape else 999.0)
    cont["node_h_norm"] = float(np.abs(ha - hb).max()) if ha.shape == hb.shape and ha.size else (
        0.0 if ha.shape == hb.shape else 999.0)
    out["cont"] = {k: cont[k] for k in CONT_REPORT_KEYS}
    out["cont_max"] = max(out["cont"].values()) if out["cont"] else 0.0

    sp = {}
    for k in SPATIAL_FIELDS:
        if k not in a or k not in b or a[k].shape != b[k].shape:
            sp[k] = {"max": 999.0, "n_pix_gt_1e-4": 10**9}
        else:
            d = np.abs(a[k].astype(np.float32) - b[k].astype(np.float32))
            sp[k] = {"max": float(d.max()), "n_pix_gt_1e-4": int((d > 1e-4).sum())}
    out["spatial"] = sp
    out["meta_density_diff"] = abs(float(ma.get("density_max", 0)) - float(mb.get("density_max", 0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="逐字段对拍两份 raw x")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--tol-cont-exact", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ba, bb = _boards(args.a), _boards(args.b)
    common = sorted(set(ba) & set(bb))
    if args.limit:
        common = common[:args.limit]
    if not common:
        print("没有共同板")
        return 2

    rows: Dict[str, Any] = {}
    struct_bad_boards = []
    bbox_exact_boards = []      # bbox diff <= 1e-4
    bbox_diff_boards = []
    tiny_board_diff = []        # bbox diff in (1e-4, 0.01]
    pixel_boards = []
    exact_cont_bad = []
    max_cont_exact = {k: 0.0 for k in CONT_REPORT_KEYS}
    max_bbox_diff = 0.0
    for i, board in enumerate(common, 1):
        ra = compare_one(_load(ba[board]), _load(bb[board]))
        rows[board] = ra
        if not ra["struct_ok"]:
            struct_bad_boards.append((board, ra["struct_bad"]))
        if ra["bbox_diff"] <= 1e-4:
            bbox_exact_boards.append(board)
            for k, v in ra["cont"].items():
                max_cont_exact[k] = max(max_cont_exact[k], v)
            if ra["cont_max"] > args.tol_cont_exact:
                exact_cont_bad.append((board, {k: round(v, 6) for k, v in ra["cont"].items()
                                               if v > args.tol_cont_exact}))
        else:
            bbox_diff_boards.append((board, round(ra["bbox_diff"], 6), ra["cont_max"]))
            if ra["bbox_diff"] <= 0.01:
                tiny_board_diff.append((board, round(ra["bbox_diff"], 6), ra["cont_max"]))
            max_bbox_diff = max(max_bbox_diff, ra["bbox_diff"])
        sp = ra["spatial"]
        npix = max(sp[k]["n_pix_gt_1e-4"] for k in SPATIAL_FIELDS)
        if npix > 0:
            pixel_boards.append((board, npix, round(ra["bbox_diff"], 4),
                                 round(max(sp[k]["max"] for k in SPATIAL_FIELDS), 4)))
        if i % 500 == 0:
            print(f"  checked {i}/{len(common)}", flush=True)

    summary = {
        "a": os.path.abspath(args.a), "b": os.path.abspath(args.b),
        "n_a": len(ba), "n_b": len(bb), "n_common": len(common),
        "missing_in_a": len(set(bb) - set(ba)), "missing_in_b": len(set(ba) - set(bb)),
        "struct_bad_boards": len(struct_bad_boards),
        "struct_bad_examples": struct_bad_boards[:20],
        "bbox_exact_boards(<=1e-4)": len(bbox_exact_boards),
        "bbox_diff_boards(>1e-4)": len(bbox_diff_boards),
        "bbox_diff_distribution": {
            "exact<=1e-4": len(bbox_exact_boards),
            "tiny(1e-4,0.01]": len(tiny_board_diff),
            ">0.01": len(bbox_diff_boards) - len(tiny_board_diff),
            "max_abs": round(max_bbox_diff, 6),
        },
        "bbox_diff_examples": sorted(bbox_diff_boards, key=lambda t: -t[1])[:20],
        "bbox_tiny_examples": tiny_board_diff[:10],
        "exact_bbox_cont_max": {k: round(v, 8) for k, v in max_cont_exact.items()},
        "exact_bbox_cont_bad": len(exact_cont_bad),
        "exact_bbox_cont_bad_examples": exact_cont_bad[:20],
        "spatial_pixel_diff_boards": len(pixel_boards),
        "spatial_pixel_diff_examples": sorted(pixel_boards, key=lambda t: -t[1])[:20],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "boards": rows}, fh, ensure_ascii=False, indent=2)
        print("wrote", args.report)
    ok = (summary["struct_bad_boards"] == 0 and summary["exact_bbox_cont_bad"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
