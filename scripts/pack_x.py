# -*- coding: utf-8 -*-
"""把变长原始 x 包装成固定槽 + mask（不修改原始 x）。

用法：
    python scripts/pack_x.py --src result/x_b0 --out result/x_b0_packed --workers 8
    python scripts/pack_x.py --src result/x_b0 --out result/x_b0_packed --check

固定槽默认：
    N_slots=512, M_slots=2304, K_slots=320
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK_VERSION = 2
DEFAULT_N = 512
DEFAULT_M = 2304
DEFAULT_K = 320


def pack_one(src: str, dst: str, *, n_slots: int, m_slots: int, k_slots: int) -> Dict[str, Any]:
    with np.load(src, allow_pickle=False) as z:
        files = set(z.files)
        need = {"node_type_id", "node_is_movable",
                "node_state", "pad_com_id", "pad_net_id", "pad_x", "pad_y",
                "pad_w", "pad_h", "pad_layer_relation", "net_array",
                "G_net_ptr", "G_component_ids", "spatial_fine", "spatial_coarse",
                "board", "meta", "component_pad_ptr", "component_pad_ids"}
        missing = sorted(need - files)
        if missing:
            raise ValueError(f"{os.path.basename(src)}: 缺字段 {missing}")
        has_new = {"component_id", "node_w_mm", "node_h_mm"} <= files
        has_old = {"node_w_norm", "node_h_norm"} <= files
        if not (has_new or has_old):
            raise ValueError(f"{os.path.basename(src)}: 缺 node 尺寸字段（需 node_w_mm/h_mm 或旧 node_w_norm/h_norm）")

        N = int(len(z["node_type_id"]))
        M = int(len(z["pad_com_id"]))
        K = int(max(0, len(z["G_net_ptr"]) - 1))
        Lb, Hb = float(z["board"][0]), float(z["board"][1])
        if has_new:
            comp_id = np.asarray(z["component_id"], dtype=np.int32)[:N]
            node_w_mm_in = np.asarray(z["node_w_mm"], dtype=np.float32)[:N]
            node_h_mm_in = np.asarray(z["node_h_mm"], dtype=np.float32)[:N]
            node_w_norm_in = node_w_mm_in / max(Lb, 1e-9)
            node_h_norm_in = node_h_mm_in / max(Hb, 1e-9)
        else:
            comp_id = np.arange(N, dtype=np.int32)
            node_w_norm_in = np.asarray(z["node_w_norm"], dtype=np.float32)[:N]
            node_h_norm_in = np.asarray(z["node_h_norm"], dtype=np.float32)[:N]
            node_w_mm_in = node_w_norm_in * Lb
            node_h_mm_in = node_h_norm_in * Hb

        if N > n_slots or M > m_slots or K > k_slots:
            raise ValueError(f"{os.path.basename(src)}: 超出槽位 N={N}/{n_slots} M={M}/{m_slots} K={K}/{k_slots}")

        node_mask = np.zeros((n_slots,), dtype=np.bool_)
        node_mask[:N] = True
        pad_mask = np.zeros((m_slots,), dtype=np.bool_)
        pad_mask[:M] = True
        net_mask = np.zeros((k_slots,), dtype=np.bool_)
        net_mask[:K] = True

        comp_ids_slot = np.full((n_slots,), -1, dtype=np.int32)
        comp_ids_slot[:N] = comp_id
        node_type = np.full((n_slots,), -1, dtype=np.int16)
        node_type[:N] = z["node_type_id"]
        node_w_mm = np.zeros((n_slots,), dtype=np.float32)
        node_w_mm[:N] = node_w_mm_in
        node_h_mm = np.zeros((n_slots,), dtype=np.float32)
        node_h_mm[:N] = node_h_mm_in
        # 兼容旧 packed 消费者（VGAE/旧脚本）：board 归一化后的毫米尺寸
        node_w = np.zeros((n_slots,), dtype=np.float32)
        node_w[:N] = node_w_norm_in
        node_h = np.zeros((n_slots,), dtype=np.float32)
        node_h[:N] = node_h_norm_in
        node_movable = np.zeros((n_slots,), dtype=np.bool_)
        node_movable[:N] = z["node_is_movable"]
        node_state = np.zeros((n_slots, 9), dtype=np.float32)
        node_state[:N] = z["node_state"]

        pad_com = np.full((m_slots,), -1, dtype=np.int32)
        pad_com[:M] = z["pad_com_id"]
        pad_net = np.full((m_slots,), -1, dtype=np.int32)
        pad_net[:M] = z["pad_net_id"]
        pad_x = np.zeros((m_slots,), dtype=np.float32)
        pad_y = np.zeros((m_slots,), dtype=np.float32)
        pad_w = np.zeros((m_slots,), dtype=np.float32)
        pad_h = np.zeros((m_slots,), dtype=np.float32)
        pad_lr = np.zeros((m_slots,), dtype=np.int8)
        pad_x[:M] = z["pad_x"]
        pad_y[:M] = z["pad_y"]
        pad_w[:M] = z["pad_w"]
        pad_h[:M] = z["pad_h"]
        pad_lr[:M] = z["pad_layer_relation"]

        net_arr = np.zeros((k_slots, 3), dtype=np.float32)
        net_arr[:K] = z["net_array"]

        # component -> pad 索引：保留原始指针；padding 节点指向 M。
        comp_ptr = np.full((n_slots + 1,), M, dtype=np.int32)
        orig_ptr = z["component_pad_ptr"]
        comp_ptr[:min(len(orig_ptr), n_slots + 1)] = orig_ptr[:min(len(orig_ptr), n_slots + 1)]
        comp_ids = np.full((m_slots,), -1, dtype=np.int32)
        orig_ids = z["component_pad_ids"]
        comp_ids[:len(orig_ids)] = orig_ids

        # 稠密 G：net -> component 关联，padding 行列保持 0。
        G = np.zeros((n_slots, k_slots), dtype=np.bool_)
        g_ptr = z["G_net_ptr"]
        g_comp = z["G_component_ids"]
        for k in range(K):
            lo, hi = int(g_ptr[k]), int(g_ptr[k + 1])
            ids = g_comp[lo:hi]
            if len(ids):
                G[ids, k] = True

        arrays = {
            "component_id": comp_ids_slot,
            "node_type_id": node_type,
            "node_w_mm": node_w_mm,
            "node_h_mm": node_h_mm,
            "node_w_norm": node_w,      # 兼容旧 packed 读者（派生自 mm/board）
            "node_h_norm": node_h,
            "node_is_movable": node_movable,
            "node_state": node_state,
            "node_mask": node_mask,
            "component_pad_ptr": comp_ptr,
            "component_pad_ids": comp_ids,
            "pad_com_id": pad_com,
            "pad_net_id": pad_net,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "pad_w": pad_w,
            "pad_h": pad_h,
            "pad_layer_relation": pad_lr,
            "pad_mask": pad_mask,
            "net_array": net_arr,
            "net_mask": net_mask,
            "G": G,
            "spatial_fine": z["spatial_fine"],
            "spatial_coarse": z["spatial_coarse"],
            "board": z["board"],
            "meta": z["meta"],
        }

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, **arrays)
    return {
        "board": str(json.loads(str(arrays["meta"]))["board"]),
        "path": dst,
        "bytes": os.path.getsize(dst),
        "N": N, "M": M, "K": K,
        "n_slots": n_slots, "m_slots": m_slots, "k_slots": k_slots,
    }


def check_one(path: str, *, n_slots: int, m_slots: int, k_slots: int) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        need = {"node_type_id", "node_is_movable",
                "node_state", "node_mask", "component_pad_ptr", "component_pad_ids",
                "pad_com_id", "pad_net_id", "pad_x", "pad_y", "pad_w", "pad_h",
                "pad_layer_relation", "pad_mask", "net_array", "net_mask", "G",
                "spatial_fine", "spatial_coarse", "board", "meta"}
        missing = sorted(need - files)
        if missing:
            raise ValueError(f"缺字段 {missing}")
        has_new = {"component_id", "node_w_mm", "node_h_mm"} <= files
        has_old = {"node_w_norm", "node_h_norm"} <= files
        if not (has_new or has_old):
            raise ValueError("缺 node 尺寸字段（需 node_w_mm/h_mm 或 node_w_norm/h_norm）")
        N = int(z["node_mask"].sum())
        M = int(z["pad_mask"].sum())
        K = int(z["net_mask"].sum())
        checks = {
            "node_type_id": (n_slots,),
            "node_is_movable": (n_slots,),
            "node_state": (n_slots, 9),
            "node_mask": (n_slots,),
            "component_pad_ptr": (n_slots + 1,),
            "component_pad_ids": (m_slots,),
            "pad_com_id": (m_slots,),
            "pad_net_id": (m_slots,),
            "pad_x": (m_slots,), "pad_y": (m_slots,),
            "pad_w": (m_slots,), "pad_h": (m_slots,),
            "pad_layer_relation": (m_slots,),
            "pad_mask": (m_slots,),
            "net_array": (k_slots, 3),
            "net_mask": (k_slots,),
            "G": (n_slots, k_slots),
            "spatial_fine": (3, 200, 200),
            "spatial_coarse": (1, 20, 20),
            "board": (2,),
        }
        if has_new:
            checks.update({"component_id": (n_slots,), "node_w_mm": (n_slots,),
                           "node_h_mm": (n_slots,)})
        if has_old:
            checks.update({"node_w_norm": (n_slots,), "node_h_norm": (n_slots,)})
        for k, shape in checks.items():
            if z[k].shape != shape:
                raise ValueError(f"{k} 形状 {z[k].shape} ≠ {shape}")
        if has_new:
            if not np.array_equal(z["component_id"][:N], np.arange(N, dtype=z["component_id"].dtype)):
                raise ValueError("packed component_id 前 N 位必须为 0..N-1")
            if not (z["component_id"][N:] == -1).all():
                raise ValueError("packed component_id 无效槽位应为 -1")
        if has_new and has_old:
            Lb, Hb = float(z["board"][0]), float(z["board"][1])
            if not np.allclose(z["node_w_mm"][:N] / max(Lb, 1e-9), z["node_w_norm"][:N], atol=1e-5):
                raise ValueError("node_w_mm / L 与 node_w_norm 不一致")
            if not np.allclose(z["node_h_mm"][:N] / max(Hb, 1e-9), z["node_h_norm"][:N], atol=1e-5):
                raise ValueError("node_h_mm / H 与 node_h_norm 不一致")
        for k in ("node_state", "spatial_fine", "spatial_coarse"):
            if not np.isfinite(z[k]).all():
                raise ValueError(f"{k} 含 NaN/Inf")
        if N > n_slots or M > m_slots or K > k_slots:
            raise ValueError("mask 计数越界")
    return {"N": N, "M": M, "K": K, "bytes": os.path.getsize(path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="原始 x 目录（含 boards/）")
    ap.add_argument("--out", default=os.path.join("result", "x_b0_packed"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-slots", type=int, default=DEFAULT_N)
    ap.add_argument("--m-slots", type=int, default=DEFAULT_M)
    ap.add_argument("--k-slots", type=int, default=DEFAULT_K)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    src = os.path.abspath(os.path.join(args.src, "boards"))
    out = os.path.abspath(args.out)
    if not os.path.isdir(src):
        print(f"源 boards 目录不存在：{src}")
        return 2
    os.makedirs(os.path.join(out, "boards"), exist_ok=True)

    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".npz"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print("没有 npz")
        return 2

    if args.check:
        chk_dir = os.path.join(out, "boards")
        if not os.path.isdir(chk_dir):
            print(f"没有打包结果可检查：{chk_dir}")
            return 2
        chk_files = sorted(os.path.join(chk_dir, f) for f in os.listdir(chk_dir) if f.endswith(".npz"))
        if args.limit:
            chk_files = chk_files[:args.limit]
        bad = 0
        for i, p in enumerate(chk_files, 1):
            try:
                r = check_one(p, n_slots=args.n_slots, m_slots=args.m_slots, k_slots=args.k_slots)
                print(f"OK  {os.path.basename(p):50s} N={r['N']:3d} M={r['M']:4d} K={r['K']:3d} {r['bytes']/1024:.1f} KiB")
            except Exception as e:
                bad += 1
                print(f"BAD {os.path.basename(p)}: {e}")
        print(f"\n检查 {len(chk_files)}，失败 {bad}")
        return 1 if bad else 0

    print(f"源 {src}｜输出 {out}｜文件 {len(files)}｜workers {args.workers}｜槽位 N={args.n_slots} M={args.m_slots} K={args.k_slots}")
    errors_path = os.path.join(out, "errors.jsonl")
    entries: list = []
    t0 = time.perf_counter()

    def task(p: str):
        b = os.path.basename(p)
        dst = os.path.join(out, "boards", b)
        if os.path.isfile(dst) and not args.overwrite:
            return {"board": b[:-4], "skipped": True, "path": dst, "bytes": os.path.getsize(dst)}
        return pack_one(p, dst, n_slots=args.n_slots, m_slots=args.m_slots, k_slots=args.k_slots)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(task, p): p for p in files}
        for i, fut in enumerate(as_completed(futs), 1):
            p = futs[fut]
            try:
                r = fut.result()
                entries.append(r)
                print(f"[{i}/{len(files)}] {os.path.basename(p)[:50]:50s} {'skip' if r.get('skipped') else 'ok'}")
            except Exception:
                err = {"board": os.path.basename(p)[:-4], "error": traceback.format_exc()}
                with open(errors_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(err, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(files)}] {os.path.basename(p)}: ERROR")

    entries = sorted(entries, key=lambda r: r["board"])
    index = {
        "pack_version": PACK_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "src": os.path.abspath(args.src),
        "out": out,
        "slots": {"N": args.n_slots, "M": args.m_slots, "K": args.k_slots},
        "n_boards": len(entries),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "boards": entries,
    }
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"\n完成 {len(entries)}，耗时 {index['elapsed_s']}s；索引 {os.path.join(out, 'index.json')}")
    return 0 if len(entries) == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
