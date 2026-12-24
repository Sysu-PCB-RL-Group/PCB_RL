# -*- coding: utf-8 -*-
"""把 KiCad 板子转换成输入 x（离线、纯 NumPy 输出）。

用法（Windows 本地 KiCad / Linux 系统或用户态 KiCad）：
    Windows: $env:KICAD_PATH="E:\\Kicad"; python scripts/build_x.py --src ... --out ...
    Linux:   export KICAD_PATH=$HOME/kicad_portable   # 或系统 Python 直接 import pcbnew
             python3 scripts/build_x.py --src ... --out ...
    python scripts/build_x.py --src E:/PCB_AI/b0_fixed --out result/x_b0 --workers 8
    python scripts/build_x.py --src E:/PCB_AI/b0_fixed --boards <板名> --out result/x_b0_smoke
    python scripts/build_x.py --src E:/PCB_AI/b0_fixed --out result/x_b0_smoke --limit 3

产物：
    <out>/boards/<board>.npz
    <out>/index.json
    <out>/errors.jsonl

设计口径见 docs/输入x设计.md（schema v2）：
- component_id（本地稠密 0..N-1，显式存储）/ node_type_id（int 类别）
  / node_w_mm / node_h_mm（封装 bbox 物理 mm，不除板 L/H）/ node_state
- pad_*：bbox 表（局部 mm + pad_com_id / pad_net_id）
- net_array：n_placed_pads + placed_bbox_w/h
- spatial_fine：3×200×200
- spatial_coarse：1×20×20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

# 本地 Windows 默认 KiCad 路径；Linux/服务器由环境变量或系统 pcbnew 决定。
if os.name == "nt":
    os.environ.setdefault("KICAD_PATH", r"E:\Kicad")

from utils.kicad_utils import model_cache as mc  # noqa: E402
from utils.kicad_utils import pcb_model as pm  # noqa: E402

SCHEMA_VERSION = 2
GRID = 200
COARSE = 20
SIGMA_CELLS = 2.0

# 固定类型词表：不同板必须共用同一套 id，不能按板各自编号。
TYPE_TOKENS = (
    "R", "C", "L", "U", "IC", "Q", "D", "CR", "ZD", "VR", "RV",
    "J", "JP", "P", "CON", "CN", "SW", "K", "FB", "F", "BT", "B",
    "Y", "X", "RN", "LED", "DS", "T", "M", "S", "Z", "G", "MK",
    "LS", "BUZ", "SP", "FS", "RX", "TX", "O", "A", "W", "E",
)
TYPE_ID = {t: i for i, t in enumerate(TYPE_TOKENS)}
TYPE_MECH = len(TYPE_TOKENS)
TYPE_OTHER = TYPE_MECH + 1
TYPE_NAMES = list(TYPE_TOKENS) + ["MECH", "OTHER"]

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_MECH_HINTS = ("MECH", "MOUNT", "HOLE", "FIDUCIAL")


def _is_fixed_fp(fp) -> bool:
    """固定件判定（与旧 kicad_utils 口径一致）：locked / 机械关键词 / 无 net。"""
    fpid = str(fp.GetFPID().GetLibItemName()).upper()
    if bool(fp.IsLocked()) or any(k in fpid for k in _MECH_HINTS):
        return True
    return not any(pad.GetNetname() for pad in fp.Pads())


def _prefix(ref: str) -> str:
    m = _REF_PREFIX_RE.match((ref or "").strip())
    return m.group(1).upper() if m else ""


def _type_id(fp) -> int:
    fpid = (fp.fpid or "").upper()
    if any(k in fpid for k in _MECH_HINTS):
        return TYPE_MECH
    return TYPE_ID.get(_prefix(fp.ref), TYPE_OTHER)


def _layer_relation(pad, comp_layer: int) -> int:
    """0=同元件层，1=反层，2=贯穿/未知。"""
    layers = set(int(x) for x in pad.layers)
    if len(layers) >= 2:
        return 2
    if not layers:
        return 2
    only = next(iter(layers))
    return 0 if only == int(comp_layer) else 1


def _clip(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


def _rasterize_boxes(boxes: Sequence[Tuple[float, float, float, float]],
                     board: Tuple[float, float, float, float],
                     grid: int = GRID) -> np.ndarray:
    """把板坐标 AABB 栅格化成 0/1 图。"""
    x0, y0, x1, y1 = board
    W = H = int(grid)
    out = np.zeros((H, W), dtype=np.float32)
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    for bx0, by0, bx1, by1 in boxes:
        gx0 = _clip(int(math.floor((bx0 - x0) / lw * W)), 0, W - 1)
        gx1 = _clip(int(math.ceil((bx1 - x0) / lw * W)), 0, W)
        gy0 = _clip(int(math.floor((by0 - y0) / lh * H)), 0, H - 1)
        gy1 = _clip(int(math.ceil((by1 - y0) / lh * H)), 0, H)
        if gx1 > gx0 and gy1 > gy0:
            out[gy0:gy1, gx0:gx1] = 1.0
    return out


def _rasterize_bbox_count(boxes: Sequence[Tuple[float, float, float, float]],
                          board: Tuple[float, float, float, float],
                          grid: int = GRID) -> np.ndarray:
    x0, y0, x1, y1 = board
    W = H = int(grid)
    out = np.zeros((H, W), dtype=np.float32)
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    for bx0, by0, bx1, by1 in boxes:
        gx0 = _clip(int(math.floor((bx0 - x0) / lw * W)), 0, W - 1)
        gx1 = _clip(int(math.ceil((bx1 - x0) / lw * W)), 0, W)
        gy0 = _clip(int(math.floor((by0 - y0) / lh * H)), 0, H - 1)
        gy1 = _clip(int(math.ceil((by1 - y0) / lh * H)), 0, H)
        if gx1 > gx0 and gy1 > gy0:
            out[gy0:gy1, gx0:gx1] += 1.0
    return out


def _gaussian_centers(centers: Sequence[Tuple[float, float]],
                      board: Tuple[float, float, float, float],
                      grid: int = GRID, sigma: float = SIGMA_CELLS) -> np.ndarray:
    """在 net 中心加二维高斯核，返回归一化前的求和图。"""
    x0, y0, x1, y1 = board
    W = H = int(grid)
    out = np.zeros((H, W), dtype=np.float32)
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    r = max(1, int(math.ceil(3.0 * float(sigma))))
    inv = 1.0 / (2.0 * float(sigma) ** 2)
    for cx, cy in centers:
        u = (cx - x0) / lw * (W - 1)
        v = (cy - y0) / lh * (H - 1)
        iu, iv = int(round(u)), int(round(v))
        for dy in range(-r, r + 1):
            yy = iv + dy
            if yy < 0 or yy >= H:
                continue
            for dx in range(-r, r + 1):
                xx = iu + dx
                if xx < 0 or xx >= W:
                    continue
                out[yy, xx] += math.exp(-((xx - u) ** 2 + (yy - v) ** 2) * inv)
    return out


def _pad_bbox_union(fp) -> Tuple[float, float, float, float]:
    if not fp.pads:
        return (0.0, 0.0, 0.0, 0.0)
    x0 = min(float(p.local_aabb[0]) for p in fp.pads)
    y0 = min(float(p.local_aabb[1]) for p in fp.pads)
    x1 = max(float(p.local_aabb[2]) for p in fp.pads)
    y1 = max(float(p.local_aabb[3]) for p in fp.pads)
    return (x0, y0, x1, y1)


def _is_fixed_model(fp) -> bool:
    fpid = (fp.fpid or "").upper()
    if any(k in fpid for k in _MECH_HINTS):
        return True
    return not any(pad.net_id for pad in fp.pads)


def build_x(model, source: str, board: str, *,
            density_max: Optional[float] = None,
            fixed_flags: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    """PcbModel → x 数组 + meta。"""
    if model.board_outline is None:
        raise ValueError("board_outline 缺失")
    x0, y0, x1, y1 = (float(v) for v in model.board_outline.bbox)
    L, H = x1 - x0, y1 - y0
    if L <= 0 or H <= 0:
        raise ValueError(f"板框 bbox 非法：{model.board_outline.bbox}")
    board_bbox = (x0, y0, x1, y1)

    items = sorted(enumerate(model.footprints), key=lambda t: (t[1].ref, t[0]))
    fps = [fp for _, fp in items]
    orig_ids = [i for i, _ in items]
    N = len(fps)

    if fixed_flags is not None:
        if len(fixed_flags) != N:
            raise ValueError(f"fixed_flags 长度 {len(fixed_flags)} ≠ N {N}")
        fixed_sorted = [bool(fixed_flags[i]) for i in orig_ids]
    else:
        fixed_sorted = [_is_fixed_model(fp) for fp in fps]
    node_is_movable = np.asarray([not x for x in fixed_sorted], dtype=np.bool_)

    # 用 pad 对象身份映射元件：b0 里存在重复 ref，用 ref 建键会丢件。
    pad_to_comp: Dict[int, int] = {}
    for i, fp in enumerate(fps):
        for pad in fp.pads:
            pad_to_comp[id(pad)] = i

    # ---- node_attr / node_state ----
    component_id = np.arange(N, dtype=np.int32)     # 显式本地 component id（当前=行号）
    node_type = np.zeros((N,), dtype=np.int16)
    node_w_mm = np.zeros((N,), dtype=np.float32)    # 固有几何：封装 bbox 宽 mm（θ=0）
    node_h_mm = np.zeros((N,), dtype=np.float32)    # 固有几何：封装 bbox 高 mm（θ=0）
    node_state = np.zeros((N, 9), dtype=np.float32)

    for i, fp in enumerate(fps):
        node_type[i] = _type_id(fp)
        bx0, by0, bx1, by1 = _pad_bbox_union(fp)
        node_w_mm[i] = max(0.0, bx1 - bx0)
        node_h_mm[i] = max(0.0, by1 - by0)

        node_state[i, 0] = 1.0  # 专家最终板：全部已布局
        node_state[i, 1] = (float(fp.anchor[0]) - x0) / L
        node_state[i, 2] = (float(fp.anchor[1]) - y0) / H
        rot = int(fp.rotation_index) % 4
        layer = int(fp.layer) % 2
        node_state[i, 3 + rot] = 1.0
        node_state[i, 7 + layer] = 1.0

    # ---- pad 表 ----
    pad_rows: List[Tuple[int, int, float, float, float, float, int]] = []
    comp_pad_ids: List[List[int]] = [[] for _ in range(N)]
    pad_global_aabbs: List[Tuple[float, float, float, float]] = []
    pad_centers: List[Tuple[float, float]] = []
    pad_net_names: List[Optional[str]] = []

    for i, fp in enumerate(fps):
        for pad in sorted(fp.pads, key=lambda p: (str(p.number), float(p.rel_offset[0]), float(p.rel_offset[1]))):
            la = pad.local_aabb
            px = (float(la[0]) + float(la[2])) / 2.0
            py = (float(la[1]) + float(la[3])) / 2.0
            pw = max(0.0, float(la[2]) - float(la[0]))
            ph = max(0.0, float(la[3]) - float(la[1]))
            pid = len(pad_rows)
            comp_pad_ids[i].append(pid)
            pad_rows.append((i, -1, px, py, pw, ph, _layer_relation(pad, fp.layer)))
            pad_global_aabbs.append(tuple(float(v) for v in pad.aabb))
            pad_centers.append((float(pad.center[0]), float(pad.center[1])))
            pad_net_names.append(pad.net_id)

    M = len(pad_rows)

    # ---- 信号 net：过滤电源/GND 与单元件 net ----
    signal_nets: Dict[str, Any] = {}
    for name, net in model.nets.items():
        if net.is_power:
            continue
        comps = sorted({pad_to_comp[id(p)] for p in net.pads if id(p) in pad_to_comp})
        if len(comps) < 2:
            continue
        signal_nets[name] = (net, comps)

    net_names = sorted(signal_nets.keys())
    net_id = {name: i for i, name in enumerate(net_names)}
    K = len(net_names)

    # pad.net_id：只指向进入 G 的信号 net；其他为 -1
    for pid, name in enumerate(pad_net_names):
        if name in net_id:
            row = list(pad_rows[pid])
            row[1] = net_id[name]
            pad_rows[pid] = tuple(row)

    # ---- G CSR ----
    g_ptr = np.zeros((K + 1,), dtype=np.int32)
    g_comp: List[int] = []
    for k, name in enumerate(net_names):
        comps = signal_nets[name][1]
        g_comp.extend(int(c) for c in comps)
        g_ptr[k + 1] = len(g_comp)
    g_comp_arr = np.asarray(g_comp, dtype=np.int32)

    # ---- net_array：全部专家件已放，n_placed = 总 pad ----
    net_arr = np.zeros((K, 3), dtype=np.float32)
    coverage_boxes: List[Tuple[float, float, float, float]] = []
    center_list: List[Tuple[float, float]] = []
    for k, name in enumerate(net_names):
        pads = signal_nets[name][0].pads
        pts = [(float(p.center[0]), float(p.center[1])) for p in pads]
        n = len(pts)
        net_arr[k, 0] = float(n)
        if n >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            net_arr[k, 1] = (max(xs) - min(xs)) / L
            net_arr[k, 2] = (max(ys) - min(ys)) / H
            coverage_boxes.append((min(xs), min(ys), max(xs), max(ys)))
        if n >= 1:
            center_list.append((sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n))

    # ---- spatial_fine ----
    occupied = _rasterize_boxes(pad_global_aabbs, board_bbox, GRID)
    coverage = _rasterize_bbox_count(coverage_boxes, board_bbox, GRID)
    if K > 0:
        coverage = coverage / float(K)
    center_sum = _gaussian_centers(center_list, board_bbox, GRID, SIGMA_CELLS)
    if K > 0:
        center_sum = center_sum / float(K)
    spatial_fine = np.stack([occupied, np.clip(coverage, 0.0, 1.0),
                             np.clip(center_sum, 0.0, 1.0)], axis=0).astype(np.float16)

    # ---- spatial_coarse：已布局元件锚点 20×20 计数 ----
    coarse = np.zeros((COARSE, COARSE), dtype=np.float32)
    for fp in fps:
        a = _clip(int(math.floor((float(fp.anchor[0]) - x0) / L * COARSE)), 0, COARSE - 1)
        b = _clip(int(math.floor((float(fp.anchor[1]) - y0) / H * COARSE)), 0, COARSE - 1)
        coarse[b, a] += 1.0
    dmax = float(density_max) if density_max and density_max > 0 else float(max(1.0, coarse.max()))
    spatial_coarse = (np.log1p(coarse) / math.log1p(dmax)).astype(np.float16)[None, :, :]

    # ---- pad 分组指针 ----
    comp_ptr = np.zeros((N + 1,), dtype=np.int32)
    flat_pad_ids: List[int] = []
    for i, ids in enumerate(comp_pad_ids):
        flat_pad_ids.extend(ids)
        comp_ptr[i + 1] = len(flat_pad_ids)
    comp_pad_ids_arr = np.asarray(flat_pad_ids, dtype=np.int32)

    pad_com = np.asarray([r[0] for r in pad_rows], dtype=np.int32)
    pad_net = np.asarray([r[1] for r in pad_rows], dtype=np.int32)
    pad_x = np.asarray([r[2] for r in pad_rows], dtype=np.float32)
    pad_y = np.asarray([r[3] for r in pad_rows], dtype=np.float32)
    pad_w = np.asarray([r[4] for r in pad_rows], dtype=np.float32)
    pad_h = np.asarray([r[5] for r in pad_rows], dtype=np.float32)
    pad_lr = np.asarray([r[6] for r in pad_rows], dtype=np.int8)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "board": board,
        "source": os.path.abspath(source),
        "n_components": int(N),
        "n_movable": int(node_is_movable.sum()),
        "n_fixed": int((~node_is_movable).sum()),
        "n_pads": int(M),
        "n_signal_nets": int(K),
        "n_zero_pad_footprints": int(len(model.zero_pad_footprints)),
        "grid": int(GRID),
        "coarse": int(COARSE),
        "sigma_cells": float(SIGMA_CELLS),
        "density_norm": "fixed" if (density_max and density_max > 0) else "per_board_max",
        "density_max": float(dmax),
        "board_bbox": [x0, y0, x1, y1],
        "type_names": TYPE_NAMES,
    }

    return {
        "board": np.asarray([L, H], dtype=np.float32),
        "component_id": component_id,
        "node_type_id": node_type,
        "node_w_mm": node_w_mm,
        "node_h_mm": node_h_mm,
        "node_is_movable": node_is_movable,
        "node_state": node_state,
        "component_pad_ptr": comp_ptr,
        "component_pad_ids": comp_pad_ids_arr,
        "pad_com_id": pad_com,
        "pad_net_id": pad_net,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "pad_w": pad_w,
        "pad_h": pad_h,
        "pad_layer_relation": pad_lr,
        "net_array": net_arr,
        "G_net_ptr": g_ptr,
        "G_component_ids": g_comp_arr,
        "spatial_fine": spatial_fine,
        "spatial_coarse": spatial_coarse,
        "meta": np.asarray(json.dumps(meta, ensure_ascii=False)),
    }


def _source_of_board(board: str, src: str) -> Optional[str]:
    return mc.source_of(board, src)


def _boards_of(src: str) -> List[str]:
    return sorted(
        d for d in os.listdir(src)
        if os.path.isdir(os.path.join(src, d)) and mc.source_of(d, src)
    )


def _one(src: str, board: str, out: str, overwrite: bool, density_max: Optional[float],
         cache_dir: Optional[str] = None) -> Dict[str, Any]:
    src_path = _source_of_board(board, src)
    if not src_path:
        raise FileNotFoundError(f"找不到板 {board} 的 .kicad_pcb")
    dst = os.path.join(out, "boards", f"{board}.npz")
    if os.path.isfile(dst) and not overwrite:
        if cache_dir:
            pkl = os.path.join(os.path.abspath(cache_dir), f"{board}.pkl")
            if not os.path.isfile(pkl):
                # 续跑补缓存：npz 已存在但 pkl 缺失时仍读一次板生成缓存
                raw_board = pm.pcbnew.LoadBoard(src_path)
                model = pm.build_model(raw_board, src_path, validate=False)
                mc.dump_model(model, src_path, root=cache_dir)
        return {"board": board, "ok": True, "skipped": True, "path": dst, "cache": bool(cache_dir)}

    t0 = time.perf_counter()
    # validate=False：允许重复 ref 的板；元件映射改用 pad 对象身份，不靠 ref。
    raw_board = pm.pcbnew.LoadBoard(src_path)
    model = pm.build_model(raw_board, src_path, validate=False)
    if cache_dir:
        # 供下游 DQN env（PcbEnv / plan_order）离线读取；不写 index.json，env 直接按 <board>.pkl 取。
        os.makedirs(os.path.abspath(cache_dir), exist_ok=True)
        mc.dump_model(model, src_path, root=cache_dir)
    # 与 builder 一样：只取有 pad 的 footprint；model.footprints 保持同一顺序。
    fixed_flags = [_is_fixed_fp(fp) for fp in raw_board.GetFootprints() if list(fp.Pads())]
    arrays = build_x(model, src_path, board, density_max=density_max,
                     fixed_flags=fixed_flags)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, **arrays)
    dt = time.perf_counter() - t0
    return {
        "board": board,
        "ok": True,
        "skipped": False,
        "path": dst,
        "seconds": round(dt, 3),
        "bytes": os.path.getsize(dst),
        "cache": bool(cache_dir),
        "meta": json.loads(str(arrays["meta"])),
    }


def _validate_npz(path: str) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    required = {
        "board", "component_id", "node_type_id", "node_w_mm", "node_h_mm",
        "node_is_movable", "node_state",
        "component_pad_ptr", "component_pad_ids", "pad_com_id", "pad_net_id",
        "pad_x", "pad_y", "pad_w", "pad_h", "pad_layer_relation",
        "net_array", "G_net_ptr", "G_component_ids", "spatial_fine",
        "spatial_coarse", "meta",
    }
    missing = sorted(required - set(z.files))
    if missing:
        raise ValueError(f"缺字段：{missing}")
    N = len(z["node_type_id"])
    M = len(z["pad_com_id"])
    K = max(0, len(z["G_net_ptr"]) - 1)
    if z["component_id"].shape != (N,) or not np.array_equal(
            z["component_id"], np.arange(N, dtype=z["component_id"].dtype)):
        raise ValueError("component_id 必须是 0..N-1 的显式本地稠密 id")
    for key in ("node_w_mm", "node_h_mm"):
        if z[key].shape != (N,):
            raise ValueError(f"{key} 形状错误：{z[key].shape}")
        if not np.isfinite(z[key]).all() or float(z[key].min(initial=0.0)) < 0:
            raise ValueError(f"{key} 含 NaN/负值")
    if z["node_state"].shape != (N, 9):
        raise ValueError(f"node_state 形状错误：{z['node_state'].shape}")
    if z["node_is_movable"].shape != (N,):
        raise ValueError(f"node_is_movable 形状错误：{z['node_is_movable'].shape}")
    if z["net_array"].shape != (K, 3):
        raise ValueError(f"net_array 形状错误：{z['net_array'].shape}")
    if z["spatial_fine"].shape != (3, GRID, GRID):
        raise ValueError(f"spatial_fine 形状错误：{z['spatial_fine'].shape}")
    if z["spatial_coarse"].shape != (1, COARSE, COARSE):
        raise ValueError(f"spatial_coarse 形状错误：{z['spatial_coarse'].shape}")
    if N and (z["pad_com_id"].max() >= N or z["pad_com_id"].min() < 0):
        raise ValueError("pad_com_id 越界")
    if M and z["pad_net_id"].max() >= K:
        raise ValueError("pad_net_id 越界")
    for key in ("spatial_fine", "spatial_coarse"):
        a = z[key]
        if not np.isfinite(a).all():
            raise ValueError(f"{key} 含 NaN/Inf")
    meta = json.loads(str(z["meta"]))
    return {"board": meta.get("board", ""), "N": N, "M": M, "K": K, "bytes": os.path.getsize(path)}


def _write_errors(path: str, err: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(err, ensure_ascii=False) + "\n")


def _status(r: Dict[str, Any]) -> str:
    if r.get("skipped"):
        return "skip"
    s = r.get("seconds")
    return f"{s}s" if s is not None else "ok"


def _entry_of(path: str, board: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    return {
        "board": board,
        "ok": True,
        "skipped": False,
        "path": path,
        "bytes": os.path.getsize(path),
        "meta": meta,
    }


def _run_child(src: str, board: str, out: str, overwrite: bool,
               density_max: Optional[float], timeout: float = 60.0,
               cache_dir: Optional[str] = None) -> Dict[str, Any]:
    """用独立子进程跑一块板；KiCad 断言崩溃只影响这一块。"""
    dst = os.path.join(out, "boards", f"{board}.npz")
    need_cache = bool(cache_dir) and not os.path.isfile(
        os.path.join(os.path.abspath(cache_dir), f"{board}.pkl"))
    if os.path.isfile(dst) and not overwrite and not need_cache:
        return {"board": board, "ok": True, "skipped": True, "path": dst}

    cmd = [sys.executable, os.path.abspath(__file__), "--one", board,
           "--src", src, "--out", out]
    if overwrite:
        cmd.append("--overwrite")
    if density_max is not None:
        cmd.extend(["--density-max", str(density_max)])
    if cache_dir:
        cmd.extend(["--cache-dir", cache_dir])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           env=os.environ.copy(), timeout=float(timeout))
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"子进程超时 {timeout:.0f}s（KiCad 可能触发断言/弹窗卡住）\n"
            f"STDOUT tail: {(e.stdout or '')[-2000:]}\n"
            f"STDERR tail: {(e.stderr or '')[-4000:]}"
        )
    if r.returncode != 0:
        raise RuntimeError(
            f"子进程失败 rc={r.returncode}\n"
            f"STDOUT tail:\n{r.stdout[-2000:]}\n"
            f"STDERR tail:\n{r.stderr[-4000:]}"
        )
    return _entry_of(dst, board)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=False, default=None, help="板根目录（每个子目录一块板）")
    ap.add_argument("--out", default=os.path.join("result", "x_b0"))
    ap.add_argument("--boards", nargs="*", default=None, help="只处理这些板")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--density-max", type=float, default=None)
    ap.add_argument("--cache-dir", default=None,
                    help="可选：同时写 PcbModel 缓存 <cache-dir>/<board>.pkl（供下游 env/DQN 用）")
    ap.add_argument("--preflight", action="store_true",
                    help="只打印 KiCad/Python 诊断（无需 --src）")
    ap.add_argument("--timeout", type=float, default=60.0, help="单板子进程超时秒数")
    ap.add_argument("--check", action="store_true", help="只校验已有 npz")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.preflight:
        print(json.dumps({
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "kicad_available": bool(getattr(pm, "KICAD_AVAILABLE", False)),
            "kicad_version": getattr(pm, "KICAD_VERSION", ""),
            "kicad_path_env": os.environ.get("KICAD_PATH"),
            "pcb_model_import_error": None,
            "has_pcbnew_attr": bool(getattr(pm, "pcbnew", None) is not None),
        }, ensure_ascii=False))
        return 0 if getattr(pm, "KICAD_AVAILABLE", False) else 2

    if not args.src:
        print("缺少 --src（或使用 --preflight 只做诊断）")
        return 2
    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    if not os.path.isdir(src):
        print(f"源目录不存在：{src}")
        return 2

    if not getattr(pm, "KICAD_AVAILABLE", False) and not args.check:
        print(f"KiCad 不可用（KICAD_PATH={os.environ.get('KICAD_PATH')!r}，"
              f"python={sys.version.split()[0]}）")
        return 2
    if getattr(pm, "KICAD_AVAILABLE", False):
        print(f"KiCad 可用：version={getattr(pm, 'KICAD_VERSION', '')!r} "
              f"KICAD_PATH={os.environ.get('KICAD_PATH')!r}")

    os.makedirs(os.path.join(out, "boards"), exist_ok=True)

    if args.one:
        r = _one(src, args.one, out, args.overwrite, args.density_max,
                 cache_dir=args.cache_dir)
        print(json.dumps(r, ensure_ascii=False))
        return 0

    if args.check:
        files = sorted(os.path.join(out, "boards", f) for f in os.listdir(os.path.join(out, "boards")) if f.endswith(".npz"))
        if args.limit:
            files = files[:args.limit]
        if not files:
            print("没有 npz 可检查")
            return 2
        bad = 0
        for p in files:
            try:
                r = _validate_npz(p)
                print(f"OK  {os.path.basename(p):50s} N={r['N']:3d} M={r['M']:4d} K={r['K']:3d} {r['bytes']/1024:.1f} KiB")
            except Exception as e:
                bad += 1
                print(f"BAD {os.path.basename(p)}: {e}")
        print(f"\n检查 {len(files)} 个，失败 {bad}")
        return 1 if bad else 0

    boards = args.boards if args.boards else _boards_of(src)
    if args.limit:
        boards = boards[:args.limit]
    if not boards:
        print(f"{src} 下没有可处理的板")
        return 2

    print(f"源 {src}｜输出 {out}｜板数 {len(boards)}｜workers {args.workers}")
    errors_path = os.path.join(out, "errors.jsonl")
    entries: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    def submit_all(pool):
        futs = {pool.submit(_run_child, src, b, out, args.overwrite,
                            args.density_max, args.timeout,
                            args.cache_dir): b
                for b in boards}
        for i, fut in enumerate(as_completed(futs), 1):
            board = futs[fut]
            try:
                r = fut.result()
                entries.append(r)
                print(f"[{i}/{len(boards)}] {board[:56]:56s} "
                      f"{_status(r)}")
            except Exception:
                err = {"board": board, "error": traceback.format_exc()}
                _write_errors(errors_path, err)
                print(f"[{i}/{len(boards)}] {board}: ERROR")

    if args.workers <= 1:
        for i, board in enumerate(boards, 1):
            try:
                r = _run_child(src, board, out, args.overwrite,
                               args.density_max, args.timeout, args.cache_dir)
                entries.append(r)
                print(f"[{i}/{len(boards)}] {board[:56]:56s} "
                      f"{_status(r)}")
            except Exception:
                err = {"board": board, "error": traceback.format_exc()}
                _write_errors(errors_path, err)
                print(f"[{i}/{len(boards)}] {board}: ERROR")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            submit_all(pool)

    entries = sorted(entries, key=lambda r: r["board"])
    index = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "src": src,
        "out": out,
        "grid": GRID,
        "coarse": COARSE,
        "sigma_cells": SIGMA_CELLS,
        "type_names": TYPE_NAMES,
        "n_boards": len(entries),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "boards": entries,
    }
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"\n完成 {len(entries)} 块，耗时 {index['elapsed_s']}s；索引 {os.path.join(out, 'index.json')}")
    return 0 if len(entries) == len(boards) else 1


if __name__ == "__main__":
    raise SystemExit(main())
