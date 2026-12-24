# -*- coding: utf-8 -*-
"""下游二分类：判断当前状态 x 是否 **expert-consistent**（所有已放置元件位姿 == 专家最终位姿）。

标签（按 state 定义，不按轨迹来源）：
    y = 1  当且仅当每个 is_placed=1 的元件 (x, y, rot) 都等于专家最终布局；
    y = 0  否则；
    k = 0 空板（n_placed=0）排除，不参与训练/评测。

样本（正负**同进度 + 同放置集合 S** 配对，避免进度/元件组成 shortcut）：
    - 正样本：当前进度 m/N，取**与负样本相同的轨迹顺序前缀**前 m 个元件 S = comp_step[:m]，
      全部放在专家最终位姿（不再随机挖掉/随机保留子集；轨迹顺序可以是 DQN 推理顺序
      或 random fallback 顺序）；
    - 负样本：**DQN/负轨迹推理前缀**的前 m 个放置步（同一 S，位姿=对应步轨迹位姿）；
      同一对正负样本进度、放置元件集合完全一致，只有位姿不同；
    - 轨迹动作数组 `dqn_actions.npz` 是按**放置步顺序**存储的（`comp[t]` 是第 t 步
      放置的节点索引），不是按节点索引存储；消费端必须通过 `comp` 对齐。
    - 采样模式（`--sampling`）：
        * `matched_progress`（默认）：正负同 S = 负轨迹前缀 m 步；正=专家位姿，负=负轨迹位姿；
        * `paired_prefix`（旧）：等价同 S 前缀（兼容保留）；
        * `random_subset`（旧对照）：正负同 S = 确定性随机 m 元子集（随机保留 m 个，配对同 S）；
    - 若某负前缀偶然与专家全一致（expert-consistent），该 m 被排除/重采并记入证据，
      保证同一 x 不会同时带 y=0 与 y=1。

数据：
    - 训练每 board 每 epoch 1 正 + 1 负（m 每 epoch 随机，正负同 m）；
    - val/test 先构造**固定 manifest**（每 board 4 正 + 4 负），保存后重复使用；
    - 训练时按 (board, m, y) 动态重建 node_state / net_array / spatial / 特征，不落盘全状态。

G 分支（`--graph-branch`）：
    none / vaeg（冻结 VGAE 组件嵌入）/ moco（冻结 MoCo q_encoder 组件嵌入）/ pca（G 的 SVD 截断）。

产物（`--out runs/<exp_id>/`）见 README.md / config.json。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TYPE_N = 45
GRID = 200
COARSE = 20
SIGMA = 2.0
GAUSS_R = 6
EXPERT_TOL = 1e-6
PROGRESS_BINS = 10


# ===================== 通用小工具 =====================


def _seed_of(*parts: Any) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def roc_auc_ap(y: np.ndarray, s: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan"), float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    auc = (ranks[y.astype(bool)].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    idx = np.argsort(-s, kind="mergesort")
    yy = y[idx]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    ap = float((prec * yy).sum() / max(npos, 1))
    return float(auc), ap


def _img_bounds(lo: np.ndarray, hi: np.ndarray, origin: float, span: float,
                grid: int = GRID) -> Tuple[np.ndarray, np.ndarray]:
    a = np.clip(np.floor((lo - origin) / span * grid).astype(np.int64), 0, grid - 1)
    b = np.clip(np.ceil((hi - origin) / span * grid).astype(np.int64), 0, grid)
    return a, b


def _raster_boxes(bx0: np.ndarray, by0: np.ndarray, bx1: np.ndarray, by1: np.ndarray,
                  bbox: Tuple[float, float, float, float], grid: int = GRID) -> np.ndarray:
    """0/1 占位图（与 build_x._rasterize_boxes 同口径）。"""
    x0, y0, x1, y1 = bbox
    W = H = grid
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    gx0, gx1 = _img_bounds(bx0, bx1, x0, lw, W)
    gy0, gy1 = _img_bounds(by0, by1, y0, lh, H)
    keep = (gx1 > gx0) & (gy1 > gy0)
    diff = np.zeros((H + 1, W + 1), dtype=np.float32)
    if keep.any():
        a, b, c, d = gx0[keep], gx1[keep], gy0[keep], gy1[keep]
        np.add.at(diff, (c, a), 1.0)
        np.add.at(diff, (d, a), -1.0)
        np.add.at(diff, (c, b), -1.0)
        np.add.at(diff, (d, b), 1.0)
    cnt = np.cumsum(np.cumsum(diff, axis=0), axis=1)[:H, :W]
    return (cnt > 0).astype(np.float32)


def _raster_boxes_count(bx0: np.ndarray, by0: np.ndarray, bx1: np.ndarray, by1: np.ndarray,
                        bbox: Tuple[float, float, float, float], grid: int = GRID) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    W = H = grid
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    gx0, gx1 = _img_bounds(bx0, bx1, x0, lw, W)
    gy0, gy1 = _img_bounds(by0, by1, y0, lh, H)
    keep = (gx1 > gx0) & (gy1 > gy0)
    diff = np.zeros((H + 1, W + 1), dtype=np.float32)
    if keep.any():
        a, b, c, d = gx0[keep], gx1[keep], gy0[keep], gy1[keep]
        np.add.at(diff, (c, a), 1.0)
        np.add.at(diff, (d, a), -1.0)
        np.add.at(diff, (c, b), -1.0)
        np.add.at(diff, (d, b), 1.0)
    return np.cumsum(np.cumsum(diff, axis=0), axis=1)[:H, :W]


def _gauss_fast(cx: np.ndarray, cy: np.ndarray, bbox: Tuple[float, float, float, float],
                grid: int = GRID, sigma: float = SIGMA) -> np.ndarray:
    """与 build_x._gaussian_centers 同口径的向量化实现。"""
    if len(cx) == 0:
        return np.zeros((grid, grid), dtype=np.float32)
    x0, y0, x1, y1 = bbox
    W = H = grid
    lw, lh = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    u = (np.asarray(cx, dtype=np.float64) - x0) / lw * (W - 1)
    v = (np.asarray(cy, dtype=np.float64) - y0) / lh * (H - 1)
    iu = np.rint(u).astype(np.int64)
    iv = np.rint(v).astype(np.int64)
    fu = (iu - u).astype(np.float32)
    fv = (iv - v).astype(np.float32)
    r = GAUSS_R
    inv = 1.0 / (2.0 * float(sigma) ** 2)
    off = np.arange(-r, r + 1)
    yy = iv[:, None, None] + off[None, :, None]
    xx = iu[:, None, None] + off[None, None, :]
    dyf = off[None, :, None].astype(np.float32) + fv[:, None, None]
    dxf = off[None, None, :].astype(np.float32) + fu[:, None, None]
    my = (yy >= 0) & (yy < H)
    mx = (xx >= 0) & (xx < W)
    mask = my & mx
    w = np.exp(-(dxf * dxf + dyf * dyf) * inv).astype(np.float32)
    idx = yy * W + xx
    out = np.bincount(idx[mask], weights=w[mask], minlength=H * W).astype(np.float32)
    return out.reshape(H, W)


# ===================== 单板静态数据 =====================


class BoardData:
    """raw x → 静态数组（不读 spatial 原始大图；状态矩阵由位姿重算）。"""

    def __init__(self, path: str, name: str):
        self.path = path
        self.name = name
        with np.load(path, allow_pickle=False) as z:
            r = {k: z[k] for k in z.files if k not in ("spatial_fine", "spatial_coarse")}
        self.meta = json.loads(str(r["meta"]))
        self.bbox = tuple(float(v) for v in self.meta["board_bbox"])
        self.x0, self.y0, self.x1, self.y1 = self.bbox
        self.L, self.H = float(r["board"][0]), float(r["board"][1])
        self.N = int(len(r["node_type_id"]))
        self.M = int(len(r["pad_com_id"]))
        self.K = int(max(0, len(r["G_net_ptr"]) - 1))
        self.density_max = float(self.meta.get("density_max", 1.0))
        if self.density_max < 1.0:
            self.density_max = 1.0
        self.node_type = np.asarray(r["node_type_id"], dtype=np.int64)
        # schema v2：显式 component_id（本地稠密 0..N-1）+ node_w_mm/node_h_mm（固有 mm）
        # 旧数据回退：隐式行号 + node_w_norm/node_h_norm；下游归一化尺寸统一用 node_w/node_h
        if "component_id" in r:
            cid = np.asarray(r["component_id"], dtype=np.int64)
            if cid.shape != (self.N,) or not np.array_equal(cid, np.arange(self.N, dtype=np.int64)):
                raise ValueError(f"{name}: component_id 必须是 0..{self.N - 1} 的显式本地稠密 id")
            self.component_id = cid
        else:
            self.component_id = np.arange(self.N, dtype=np.int64)
        if "node_w_mm" in r and "node_h_mm" in r:
            self.node_w_mm = np.asarray(r["node_w_mm"], dtype=np.float32)
            self.node_h_mm = np.asarray(r["node_h_mm"], dtype=np.float32)
            self.node_w = (self.node_w_mm / max(self.L, 1e-9)).astype(np.float32)
            self.node_h = (self.node_h_mm / max(self.H, 1e-9)).astype(np.float32)
        else:
            self.node_w = np.asarray(r["node_w_norm"], dtype=np.float32)
            self.node_h = np.asarray(r["node_h_norm"], dtype=np.float32)
            self.node_w_mm = (self.node_w * self.L).astype(np.float32)
            self.node_h_mm = (self.node_h * self.H).astype(np.float32)
        self.node_movable = np.asarray(r["node_is_movable"], dtype=np.bool_)
        self.expert_ns = np.asarray(r["node_state"], dtype=np.float32)
        self.expert_xy = self.expert_ns[:, 1:3].astype(np.float64)
        self.expert_rot = np.argmax(self.expert_ns[:, 3:7], axis=1).astype(np.int64)
        self.node_layer = np.argmax(self.expert_ns[:, 7:9], axis=1).astype(np.int64)
        self.comp_ptr = np.asarray(r["component_pad_ptr"], dtype=np.int64)
        self.pad_com = np.asarray(r["pad_com_id"], dtype=np.int64)
        self.pad_net = np.asarray(r["pad_net_id"], dtype=np.int64)
        self.pad_x = np.asarray(r["pad_x"], dtype=np.float64)
        self.pad_y = np.asarray(r["pad_y"], dtype=np.float64)
        self.pad_w = np.asarray(r["pad_w"], dtype=np.float64)
        self.pad_h = np.asarray(r["pad_h"], dtype=np.float64)
        self.pad_lr = np.asarray(r["pad_layer_relation"], dtype=np.int64)
        self.comp_ids = np.asarray(r["component_pad_ids"], dtype=np.int64)
        self.board_raw = np.asarray([self.L, self.H], dtype=np.float32)
        self.expert_net = np.asarray(r["net_array"], dtype=np.float32)
        # G 稠密
        g_ptr = np.asarray(r["G_net_ptr"], dtype=np.int64)
        g_comp = np.asarray(r["G_component_ids"], dtype=np.int64)
        G = np.zeros((self.N, self.K), dtype=np.bool_)
        if self.K > 0 and len(g_comp):
            cols = np.repeat(np.arange(self.K, dtype=np.int64), np.diff(g_ptr))
            G[g_comp, cols] = True
        self.G = G
        # 静态特征
        oh = np.zeros((self.N, TYPE_N), dtype=np.float32)
        if self.N:
            oh[np.arange(self.N), np.clip(self.node_type, 0, TYPE_N - 1)] = 1.0
        self.node_static48 = np.concatenate([
            oh, self.node_w[:, None], self.node_h[:, None],
            self.node_movable.astype(np.float32)[:, None]], axis=1).astype(np.float32)
        self.net_total = np.bincount(self.pad_net[self.pad_net >= 0], minlength=self.K).astype(np.float32) \
            if self.K else np.zeros((0,), dtype=np.float32)
        self.net_deg = self.G.sum(axis=0).astype(np.float32)
        # 静态 net 特征只用图/pad 统计（net_total, net_deg）；不再用 expert_net 专家 bbox 防止泄漏
        if self.K:
            ez = np.stack([
                np.log1p(self.net_total), np.log1p(self.net_deg),
                np.zeros((self.K,), dtype=np.float32)], axis=1).astype(np.float32)
            self.net_static4 = np.stack([
                np.log1p(self.net_total), np.log1p(self.net_deg),
                np.zeros((self.K,), dtype=np.float32),
                np.zeros((self.K,), dtype=np.float32)], axis=1).astype(np.float32)
        else:
            ez = np.zeros((0, 3), dtype=np.float32)
            self.net_static4 = np.zeros((0, 4), dtype=np.float32)
        self.net_static3 = ez
        # 新标准 field/G encoder 用：纯静态图统计（不再含 expert_net 专家 bbox，防泄漏）
        self.net_static2 = (np.stack([
            np.log1p(self.net_total), np.log1p(self.net_deg)], axis=1).astype(np.float32)
            if self.K else np.zeros((0, 2), dtype=np.float32))
        lr_oh = np.zeros((self.M, 3), dtype=np.float32)
        if self.M:
            lr_oh[np.arange(self.M), np.clip(self.pad_lr, 0, 2)] = 1.0
        self.pad_static7 = np.concatenate([
            (self.pad_x / max(self.L, 1e-9))[:, None].astype(np.float32),
            (self.pad_y / max(self.H, 1e-9))[:, None].astype(np.float32),
            (self.pad_w / max(self.L, 1e-9))[:, None].astype(np.float32),
            (self.pad_h / max(self.H, 1e-9))[:, None].astype(np.float32),
            lr_oh], axis=1).astype(np.float32)
        self.board_feat = np.asarray([
            self.L / 100.0, self.H / 100.0,
            math.log1p(max(self.L, 0.0)), math.log1p(max(self.H, 0.0))], dtype=np.float32)
        self.g_dim = 0
        self._graph_cache: Dict[str, np.ndarray] = {}


# ===================== 无状态的 worker 全局 =====================

_WS: Optional["WorkerState"] = None
_WS_KEY: Any = None


class WorkerState:
    """每个 DataLoader worker（或主进程）持有一份；缓存轨迹表、图模型与当前板。"""

    def __init__(self, cfg: Dict[str, Any], load_traj: bool = True):
        self.cfg = cfg
        self.x_dir = cfg["x_dir"]
        self.traj_dir = cfg["traj_dir"]
        self.branch = cfg["graph_branch"]
        self.g_dim = int(cfg["graph_dim"])
        self.backbone = cfg.get("backbone", "multi")
        self.g_encoder = cfg.get("g_encoder", "baseline")
        self.ambiguous_skipped = 0
        # 轨迹（离线训练需要；仅做特征构造的动态负样本生成器可 load_traj=False）
        if load_traj:
            with open(os.path.join(self.traj_dir, "index.json"), encoding="utf-8") as fh:
                idx = json.load(fh)
            self.board_meta = {m["board"]: m for m in idx["boards"]}
            with np.load(os.path.join(self.traj_dir, "expert_orders.npz"), allow_pickle=False) as z:
                self.e_ptr = z["ptr"].astype(np.int64)
                self.e_comp = z["comp"].astype(np.int64)
            with np.load(os.path.join(self.traj_dir, "dqn_actions.npz"), allow_pickle=False) as z:
                self.a_ptr = z["ptr"].astype(np.int64)
                self.a_x = z["x"].astype(np.float32)
                self.a_y = z["y"].astype(np.float32)
                self.a_rot = z["rot"].astype(np.int64)
                # 每步动作数组按放置步顺序存储；comp[t] 是第 t 步放置的节点索引
                self.a_comp = z["comp"].astype(np.int64) if "comp" in z.files else None
            self.pos_of = {b: i for i, b in enumerate(idx["board_order"])}
        else:
            self.board_meta = {}
            self.e_ptr = np.zeros((0,), dtype=np.int64)
            self.e_comp = np.zeros((0,), dtype=np.int64)
            self.a_ptr = np.zeros((0,), dtype=np.int64)
            self.a_x = np.zeros((0,), dtype=np.float32)
            self.a_y = np.zeros((0,), dtype=np.float32)
            self.a_rot = np.zeros((0,), dtype=np.int64)
            self.a_comp = None
            self.pos_of = {}
        self._neg_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._boards: "OrderedDict[str, BoardData]" = OrderedDict()
        self._g_model = None
        self._field_g_model = None
        self._load_graph_model()
        if self.backbone == "field" and self.g_encoder == "vgae":
            self._load_field_g_model()

    # ---- 轨迹读取 ----
    def order(self, board: str) -> np.ndarray:
        i = self.pos_of[board]
        return self.e_comp[self.e_ptr[i]:self.e_ptr[i + 1]]

    def valid_steps(self, board: str) -> int:
        """该板负轨迹可采样的有效步数上限（1..valid_steps）；pseudo_dqn 的 pad 尾步不计入。"""
        m = self.board_meta.get(board, {})
        n = int(m.get("n", 0))
        if n <= 0:
            i = self.pos_of[board]
            n = int(self.e_ptr[i + 1] - self.e_ptr[i])
        vs = m.get("valid_steps", n)
        try:
            vs = int(vs)
        except (TypeError, ValueError):
            vs = n
        return max(0, min(n, vs))

    def neg_step_poses(self, board: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """负轨迹按**放置步顺序**返回 `(comp_step, x_step, y_step, rot_step)`。

        约定（与 `build_downstream_trajectories.py` 写盘一致）：
        第 t 步放置节点 `comp_step[t]`，其位姿是 `(x_step[t], y_step[t], rot_step[t])`。
        负样本前缀 = `comp_step[:m]` + 对应 `[:m]` 位姿。
        仅前 `valid_steps(board)` 步有效（pseudo_dqn 的 tail 为 pad）。
        """
        got = self._neg_cache.get(board)
        if got is not None:
            return got
        i = self.pos_of[board]
        lo, hi = self.a_ptr[i], self.a_ptr[i + 1]
        n = int(hi - lo)
        comp = self.a_comp[lo:hi] if self.a_comp is not None else self.order(board)
        comp = np.asarray(comp, dtype=np.int64)
        if len(comp) != n or len(np.unique(comp)) != n or \
                (n and (comp.min() != 0 or comp.max() != n - 1)):
            raise ValueError(f"{board}: dqn_actions.comp 不是 0..{n - 1} 的排列")
        got = (comp, self.a_x[lo:hi].astype(np.float32),
               self.a_y[lo:hi].astype(np.float32), self.a_rot[lo:hi].astype(np.int64))
        self._neg_cache[board] = got
        return got

    def neg_poses(self, board: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """负轨迹位姿按**节点索引**返回（兼容旧 sampling 模式）。

        ⚠️ 不能直接用 `a_x[lo:hi][placed_idx]`：动作数组是按放置步顺序存的，
        不是按节点索引存的。
        """
        comp_step, xs, ys, rs = self.neg_step_poses(board)
        n = len(comp_step)
        xb = np.zeros((n,), dtype=np.float32)
        yb = np.zeros((n,), dtype=np.float32)
        rb = np.zeros((n,), dtype=np.int64)
        xb[comp_step] = xs
        yb[comp_step] = ys
        rb[comp_step] = rs
        return xb, yb, rb

    # ---- 板数据 ----
    def load_board(self, board: str) -> BoardData:
        bd = self._boards.get(board)
        if bd is None:
            bd = BoardData(os.path.join(self.x_dir, "boards", f"{board}.npz"), board)
            bd.g_dim = self.g_dim
            self._boards[board] = bd
            if len(self._boards) > 3:
                self._boards.popitem(last=False)
        else:
            self._boards.move_to_end(board)
        return bd

    # ---- G 分支模型 ----
    def _load_graph_model(self) -> None:
        branch = self.branch
        if branch == "none":
            return
        if branch == "pca":
            return
        ckpt = self.cfg.get("graph_ckpt")
        if not ckpt or not os.path.isfile(ckpt):
            raise FileNotFoundError(f"graph_branch={branch} 需要 --graph-ckpt，但文件不存在：{ckpt}")
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        if branch == "vaeg":
            from vgae_g import BipartiteVGAE
            if not isinstance(sd, dict) or "mu_c.weight" not in sd:
                raise ValueError(f"VGAE checkpoint 格式不符：{ckpt}")
            d = int(sd["mu_c.weight"].shape[0])
            m = BipartiteVGAE(48, 3, d)
            m.load_state_dict(sd)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._g_model = m
            self._g_dim_actual = d
        elif branch == "moco":
            from ae_moco_g import BipartiteEncoder
            if not isinstance(sd, dict) or "q_encoder" not in sd:
                raise ValueError(f"MoCo checkpoint 需要 'q_encoder' 键：{ckpt}")
            enc = BipartiteEncoder(d=32)
            enc.load_state_dict(sd["q_encoder"])
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
            self._g_model = enc
            self._g_dim_actual = 32
        else:
            raise ValueError(f"未知 graph_branch={branch}")
        if self._g_dim_actual != self.g_dim:
            raise ValueError(f"graph_dim 配置 {self.g_dim} ≠ checkpoint 实际 {self._g_dim_actual}")

    def _load_field_g_model(self) -> None:
        """field backbone + g_encoder=vgae：加载固定 128 维图级瓶颈 VGAE。"""
        from utils.vgae_global_model import GlobalBipartiteVGAE
        ckpt = self.cfg.get("graph_ckpt")
        if not ckpt or not os.path.isfile(ckpt):
            raise FileNotFoundError(f"g_encoder=vgae 需要有效的 --graph-ckpt：{ckpt}")
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or "state_dict" not in blob or "config" not in blob:
            raise ValueError(f"VGAE global checkpoint 格式不符（需 state_dict+config）：{ckpt}")
        m = GlobalBipartiteVGAE.from_config(blob["config"])
        m.load_state_dict(blob["state_dict"])
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self._field_g_model = m
        z_dim = int(blob["config"].get("z_dim", 128))
        if z_dim != self.g_dim:
            raise ValueError(f"graph_dim={self.g_dim} 与 VGAE z_dim={z_dim} 不一致")

    def _field_vgae_z(self, bd: BoardData) -> np.ndarray:
        """静态 G 字段的 VGAE 固定 z_g（按板缓存；K=0 返回零向量）。"""
        got = bd._graph_cache.get("field_vgae_z")
        if got is not None:
            return got
        dim = max(int(self.g_dim), 1)
        if bd.K == 0 or bd.N == 0:
            z = np.zeros((dim,), dtype=np.float32)
        else:
            nt = torch.from_numpy(bd.node_type.astype(np.int64))[None]
            attr = np.stack([
                bd.node_w.astype(np.float32),
                bd.node_h.astype(np.float32),
                bd.node_movable.astype(np.float32)], axis=1).astype(np.float32)
            attr_t = torch.from_numpy(attr)[None]
            xnet = torch.from_numpy(bd.net_static2.astype(np.float32))[None]
            adj = torch.from_numpy(bd.G.astype(np.float32))[None]
            nm = torch.ones((1, bd.N), dtype=torch.bool)
            km = torch.ones((1, bd.K), dtype=torch.bool)
            with torch.no_grad():
                z = self._field_g_model.encode_z(nt, attr_t, xnet, adj, nm, km)[0].cpu().numpy().astype(np.float32)
        bd._graph_cache["field_vgae_z"] = z
        return z

    def _graph_embed(self, bd: BoardData, node_state: np.ndarray, net_array: np.ndarray,
                     net_log1p_wh: np.ndarray) -> Optional[np.ndarray]:
        branch = self.branch
        if branch == "none":
            return None
        if bd.N == 0 or self.g_dim == 0:
            return np.zeros((bd.N, self.g_dim), dtype=np.float32)
        if branch in ("vaeg", "pca"):
            got = bd._graph_cache.get(branch)
            if got is not None:
                return got
            if bd.K == 0:
                emb = np.zeros((bd.N, self.g_dim), dtype=np.float32)
            elif branch == "vaeg":
                xc = torch.from_numpy(bd.node_static48)[None]
                xn = torch.from_numpy(bd.net_static3)[None]
                a = torch.from_numpy(bd.G.astype(np.float32))[None]
                mc = torch.ones((1, bd.N), dtype=torch.bool)
                mn = torch.ones((1, bd.K), dtype=torch.bool)
                with torch.no_grad():
                    _logits, _c, _n, zc, _zn = self._g_model(xc, xn, a, mc, mn)
                emb = zc[0].cpu().numpy().astype(np.float32)
            else:
                u, s, _vt = np.linalg.svd(bd.G.astype(np.float32), full_matrices=False)
                r = min(self.g_dim, u.shape[1])
                emb = np.zeros((bd.N, self.g_dim), dtype=np.float32)
                emb[:, :r] = (u[:, :r] * s[:r][None, :]).astype(np.float32)
            bd._graph_cache[branch] = emb
            return emb
        if branch == "moco":
            if bd.K == 0:
                return np.zeros((bd.N, self.g_dim), dtype=np.float32)
            xc_np = np.concatenate(
                [bd.node_static48, node_state[:, 1:3].astype(np.float32)], axis=1)
            net3 = np.stack([
                np.log1p(net_array[:, 0].astype(np.float32)),
                net_array[:, 1].astype(np.float32),
                net_array[:, 2].astype(np.float32)], axis=1)
            xc = torch.from_numpy(xc_np)[None]
            xn = torch.from_numpy(net3)[None]
            a = torch.from_numpy(bd.G.astype(np.float32))[None]
            mc = torch.ones((1, bd.N), dtype=torch.bool)
            mn = torch.ones((1, bd.K), dtype=torch.bool)
            with torch.no_grad():
                zc, _zn = self._g_model(xc, xn, a, mc, mn)
            return zc[0].cpu().numpy().astype(np.float32)
        raise ValueError(f"未知 graph_branch={branch}")

    # ---- 状态重建 + 特征 ----
    def rebuild(self, bd: BoardData, placed_idx: np.ndarray,
                pose_x: np.ndarray, pose_y: np.ndarray, pose_rot: np.ndarray) -> Dict[str, np.ndarray]:
        """由 (placed_idx, 位姿) 重算 node_state / net_array / spatial_fine / spatial_coarse。"""
        N, M, K = bd.N, bd.M, bd.K
        placed = np.zeros((N,), dtype=np.bool_)
        placed[placed_idx] = True
        px = np.zeros((N,), dtype=np.float64)
        py = np.zeros((N,), dtype=np.float64)
        rot = np.zeros((N,), dtype=np.int64)
        px[placed_idx] = pose_x
        py[placed_idx] = pose_y
        rot[placed_idx] = pose_rot
        # node_state
        ns = np.zeros((N, 9), dtype=np.float32)
        ns[placed, 0] = 1.0
        ns[placed, 1] = px[placed].astype(np.float32)
        ns[placed, 2] = py[placed].astype(np.float32)
        if placed.any():
            ns[placed, 3 + rot[placed]] = 1.0
            ns[placed, 7 + bd.node_layer[placed]] = 1.0
        # pads
        pc = bd.pad_com
        pp = placed[pc]
        ax = bd.x0 + px * bd.L
        ay = bd.y0 + py * bd.H
        prot = rot[pc]
        th = prot.astype(np.float64) * (math.pi / 2.0)
        co = np.cos(th)
        si = np.sin(th)
        gcx = ax[pc] + bd.pad_x * co + bd.pad_y * si
        gcy = ay[pc] - bd.pad_x * si + bd.pad_y * co
        hw = (np.abs(co) * bd.pad_w + np.abs(si) * bd.pad_h) / 2.0
        hh = (np.abs(si) * bd.pad_w + np.abs(co) * bd.pad_h) / 2.0
        bx0, bx1 = gcx - hw, gcx + hw
        by0, by1 = gcy - hh, gcy + hh
        gxn = ((gcx - bd.x0) / max(bd.L, 1e-9)).astype(np.float32)
        gyn = ((gcy - bd.y0) / max(bd.H, 1e-9)).astype(np.float32)
        # occupied
        if pp.any():
            occ = _raster_boxes(bx0[pp], by0[pp], bx1[pp], by1[pp], bd.bbox)
        else:
            occ = np.zeros((GRID, GRID), dtype=np.float32)
        # net stats
        net_arr = np.zeros((K, 3), dtype=np.float32)
        if K:
            valid = pp & (bd.pad_net >= 0)
            netid = bd.pad_net[valid]
            vx = gcx[valid]
            vy = gcy[valid]
            cnt = np.bincount(netid, minlength=K).astype(np.float32)
            net_arr[:, 0] = cnt
            if len(netid):
                xmin = np.full((K,), np.inf)
                xmax = np.full((K,), -np.inf)
                ymin = np.full((K,), np.inf)
                ymax = np.full((K,), -np.inf)
                np.minimum.at(xmin, netid, vx)
                np.maximum.at(xmax, netid, vx)
                np.minimum.at(ymin, netid, vy)
                np.maximum.at(ymax, netid, vy)
                ge2 = cnt >= 2
                net_arr[ge2, 1] = ((xmax[ge2] - xmin[ge2]) / max(bd.L, 1e-9)).astype(np.float32)
                net_arr[ge2, 2] = ((ymax[ge2] - ymin[ge2]) / max(bd.H, 1e-9)).astype(np.float32)
                if ge2.any():
                    cov = _raster_boxes_count(xmin[ge2], ymin[ge2], xmax[ge2], ymax[ge2],
                                              bd.bbox) / float(K)
                    cov = np.clip(cov, 0.0, 1.0).astype(np.float32)
                else:
                    cov = np.zeros((GRID, GRID), dtype=np.float32)
                sums_x = np.bincount(netid, weights=vx, minlength=K)
                sums_y = np.bincount(netid, weights=vy, minlength=K)
                ge1 = cnt >= 1
                ncx = sums_x[ge1] / cnt[ge1]
                ncy = sums_y[ge1] / cnt[ge1]
                cen = np.clip(_gauss_fast(ncx, ncy, bd.bbox) / float(K), 0.0, 1.0).astype(np.float32)
            else:
                cov = np.zeros((GRID, GRID), dtype=np.float32)
                cen = np.zeros((GRID, GRID), dtype=np.float32)
        else:
            cov = np.zeros((GRID, GRID), dtype=np.float32)
            cen = np.zeros((GRID, GRID), dtype=np.float32)
        spatial_fine = np.stack([occ, cov, cen], axis=0).astype(np.float32)
        # coarse
        coarse = np.zeros((COARSE, COARSE), dtype=np.float32)
        if placed.any():
            ca = np.clip(np.floor(px[placed] * COARSE).astype(np.int64), 0, COARSE - 1)
            cb = np.clip(np.floor(py[placed] * COARSE).astype(np.int64), 0, COARSE - 1)
            np.add.at(coarse, (cb, ca), 1.0)
        dmax = max(1.0, bd.density_max)
        s_coarse = (np.log1p(coarse) / math.log1p(dmax)).astype(np.float32)[None, :, :]
        return {"node_state": ns, "net_array": net_arr,
                "spatial_fine": spatial_fine, "spatial_coarse": s_coarse,
                "pp": pp, "gxn": gxn, "gyn": gyn}

    def _build_field_sample(self, bd: BoardData, st: Dict[str, Any],
                            meta: Dict[str, Any], state_hash: int, y: int) -> Dict[str, Any]:
        """新标准 field backbone：返回按字段分组的标准化原始特征（预处理在数据侧完成）。

        - 不读取 expert_net（防专家布局泄漏）；
        - 被剔除/未放置元件的 pad 通过 pad_mask=pp 屏蔽（其 pad 不参与 pad 字段编码）；
        - net 只保留动态 net_array + 静态 net_total/net_deg；
        - G 字段：baseline 给原始二值 G；vgae 给固定 128 维 z_g（替换 G 字段 encoder 输出）。
        """
        ns = st["node_state"]
        L = max(float(bd.L), 1e-9)
        H = max(float(bd.H), 1e-9)
        pp = st["pp"].astype(np.bool_)
        M = bd.M
        lr_oh = np.zeros((M, 3), dtype=np.float32)
        if M:
            lr_oh[np.arange(M), np.clip(bd.pad_lr, 0, 2)] = 1.0
        pad_feat = np.concatenate([
            (bd.pad_x / L)[:, None].astype(np.float32),
            (bd.pad_y / H)[:, None].astype(np.float32),
            (bd.pad_w / L)[:, None].astype(np.float32),
            (bd.pad_h / H)[:, None].astype(np.float32),
            lr_oh,
            pp.astype(np.float32)[:, None],
            (st["gxn"] * pp)[:, None].astype(np.float32),
            (st["gyn"] * pp)[:, None].astype(np.float32),
        ], axis=1).astype(np.float32) if M else np.zeros((0, 10), dtype=np.float32)
        K = bd.K
        if K:
            net_arr = st["net_array"]
            npl = net_arr[:, 0]
            active = (npl > 0).astype(np.float32)
            frac = npl / np.maximum(bd.net_total, 1.0)
            net_feat = np.stack([
                np.log1p(npl), frac, net_arr[:, 1], net_arr[:, 2], active,
                np.log1p(bd.net_total), np.log1p(bd.net_deg)], axis=1).astype(np.float32)
            net_mask = np.ones((K,), dtype=np.bool_)
        else:
            net_feat = np.zeros((0, 7), dtype=np.float32)
            net_mask = np.zeros((0,), dtype=np.bool_)
        out: Dict[str, Any] = {
            "node_type_id": bd.node_type.astype(np.int64),
            "node_w": bd.node_w.astype(np.float32),
            "node_h": bd.node_h.astype(np.float32),
            "node_movable": bd.node_movable.astype(np.float32),
            "node_state": ns.astype(np.float32),
            "node_mask": np.ones((bd.N,), dtype=np.bool_),
            "pad_feat": pad_feat,
            "pad_mask": pp.copy(),                    # 未放置元件的 pad 不参与字段编码
            "net_feat": net_feat,
            "net_mask": net_mask,
            "spatial_fine": st["spatial_fine"],
            "spatial_coarse": st["spatial_coarse"],
            "board": np.asarray([L / 100.0, H / 100.0], dtype=np.float32),
            "y": int(y), "state_hash": int(state_hash), "meta": meta,
        }
        if self.g_encoder == "vgae":
            out["g_vgae"] = self._field_vgae_z(bd)
        else:
            out["g"] = bd.G.astype(np.bool_)
        return out

    def build_features(self, bd: BoardData, placed_idx: np.ndarray,
                       pose_x: np.ndarray, pose_y: np.ndarray, pose_rot: np.ndarray,
                       y: int, source: str, idx: int = -1) -> Dict[str, Any]:
        st = self.rebuild(bd, placed_idx, pose_x, pose_y, pose_rot)
        ns = st["node_state"]
        net_arr = st["net_array"]
        k = int(len(placed_idx))
        progress_val = k / max(bd.N, 1)
        h = hashlib.blake2b(digest_size=8)
        h.update(bd.name.encode("utf-8"))
        h.update(ns.tobytes())
        h.update(net_arr.tobytes())
        state_hash = int.from_bytes(h.digest(), "little")
        meta = {"board": bd.name, "k": k, "y": int(y), "progress": float(progress_val),
                "source": source, "hash": int(state_hash), "idx": int(idx)}
        if self.backbone == "field":
            return self._build_field_sample(bd, st, meta, state_hash, y)
        if self.backbone == "raw_x":
            # 直接使用原始 x 字段（槽位形式），不做人工 pooling/CNN/图编码
            if bd.N > int(self.cfg["raw_n_slots"]) or bd.M > int(self.cfg["raw_m_slots"]) \
                    or bd.K > int(self.cfg["raw_k_slots"]):
                raise ValueError(
                    f"{bd.name}: raw slots 不足 N={bd.N}/{self.cfg['raw_n_slots']} "
                    f"M={bd.M}/{self.cfg['raw_m_slots']} K={bd.K}/{self.cfg['raw_k_slots']}")
            return {
                "raw_board": bd.board_raw,
                "raw_node_type": bd.node_type.astype(np.float32),
                "raw_node_w": bd.node_w.astype(np.float32),
                "raw_node_h": bd.node_h.astype(np.float32),
                "raw_node_movable": bd.node_movable.astype(np.float32),
                "raw_node_state": ns,
                "raw_comp_ptr": bd.comp_ptr.astype(np.float32),
                "raw_comp_ids": bd.comp_ids.astype(np.float32),
                "raw_pad_com": bd.pad_com.astype(np.float32),
                "raw_pad_net": bd.pad_net.astype(np.float32),
                "raw_pad_x": bd.pad_x.astype(np.float32),
                "raw_pad_y": bd.pad_y.astype(np.float32),
                "raw_pad_w": bd.pad_w.astype(np.float32),
                "raw_pad_h": bd.pad_h.astype(np.float32),
                "raw_pad_lr": bd.pad_lr.astype(np.float32),
                "raw_net_array": net_arr,
                "raw_G": bd.G.astype(np.float32),
                "raw_spatial_fine": st["spatial_fine"],
                "raw_spatial_coarse": st["spatial_coarse"],
                "y": int(y), "state_hash": int(state_hash), "meta": meta,
            }
        gemb = self._graph_embed(bd, ns, net_arr, None)
        if gemb is not None:
            node_in = np.concatenate([bd.node_static48, ns, gemb], axis=1).astype(np.float32)
        else:
            node_in = np.concatenate([bd.node_static48, ns], axis=1).astype(np.float32)
        pp = st["pp"]
        pad_in = np.concatenate([
            bd.pad_static7,
            pp.astype(np.float32)[:, None],
            (st["gxn"] * pp).astype(np.float32)[:, None],
            (st["gyn"] * pp).astype(np.float32)[:, None]], axis=1).astype(np.float32)
        K = bd.K
        if K:
            npl = net_arr[:, 0]
            active = (npl > 0).astype(np.float32)
            frac = npl / np.maximum(bd.net_total, 1.0)
            net_dyn = np.stack([np.log1p(npl), frac, net_arr[:, 1], net_arr[:, 2], active], axis=1)
            net_in = np.concatenate([net_dyn, bd.net_static4], axis=1).astype(np.float32)
        else:
            net_in = np.zeros((0, 9), dtype=np.float32)
        progress = np.asarray([progress_val], dtype=np.float32)
        return {
            "node_in": node_in,
            "node_mask": np.ones((bd.N,), dtype=np.bool_),
            "node_placed": (ns[:, 0] > 0.5),
            "pad_in": pad_in,
            "pad_mask": np.ones((bd.M,), dtype=np.bool_),
            "pad_placed": pp,
            "net_in": net_in,
            "net_mask": np.ones((K,), dtype=np.bool_),
            "net_active": (net_arr[:, 0] > 0) if K else np.zeros((0,), dtype=np.bool_),
            "spatial_fine": st["spatial_fine"],
            "spatial_coarse": st["spatial_coarse"],
            "board": bd.board_feat,
            "progress": progress,
            "y": int(y),
            "state_hash": int(state_hash),
            "meta": meta,
        }


def _ensure_worker(cfg: Dict[str, Any]) -> WorkerState:
    global _WS, _WS_KEY
    key = (cfg["x_dir"], cfg["traj_dir"], cfg["graph_branch"], cfg.get("graph_ckpt"),
           cfg["graph_dim"], cfg.get("backbone", "multi"), cfg.get("g_encoder", "baseline"),
           cfg.get("raw_n_slots"), cfg.get("raw_m_slots"), cfg.get("raw_k_slots"))
    if _WS is None or _WS_KEY != key:
        _WS = WorkerState(cfg)
        _WS_KEY = key
    return _WS


def _worker_init_fn(worker_id: int) -> None:
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


# ===================== 采样 / 批构造 =====================


def _neg_consistent(bd: BoardData, placed_idx: np.ndarray,
                    nx: np.ndarray, ny: np.ndarray, nrot: np.ndarray) -> bool:
    ex = bd.expert_xy[placed_idx]
    er = bd.expert_rot[placed_idx]
    ok = ((np.abs(nx - ex[:, 0]) <= EXPERT_TOL)
          & (np.abs(ny - ex[:, 1]) <= EXPERT_TOL)
          & (nrot == er))
    return bool(ok.all())


def _padded_stack(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(samples)
    Nmax = max(s["node_in"].shape[0] for s in samples)
    Mmax = max(s["pad_in"].shape[0] for s in samples)
    Kmax = max(s["net_in"].shape[0] for s in samples)
    dnode = samples[0]["node_in"].shape[1]
    npad = samples[0]["pad_in"].shape[1]
    nnet = 9
    node_in = np.zeros((B, Nmax, dnode), dtype=np.float32)
    node_mask = np.zeros((B, Nmax), dtype=np.bool_)
    node_placed = np.zeros((B, Nmax), dtype=np.bool_)
    pad_in = np.zeros((B, Mmax, npad), dtype=np.float32)
    pad_mask = np.zeros((B, Mmax), dtype=np.bool_)
    pad_placed = np.zeros((B, Mmax), dtype=np.bool_)
    net_in = np.zeros((B, Kmax, nnet), dtype=np.float32)
    net_mask = np.zeros((B, Kmax), dtype=np.bool_)
    net_active = np.zeros((B, Kmax), dtype=np.bool_)
    fine = np.zeros((B, 3, GRID, GRID), dtype=np.float32)
    coarse = np.zeros((B, 1, COARSE, COARSE), dtype=np.float32)
    board = np.zeros((B, 4), dtype=np.float32)
    progress = np.zeros((B, 1), dtype=np.float32)
    y = np.zeros((B,), dtype=np.float32)
    meta = []
    for i, s in enumerate(samples):
        n, m, k = s["node_in"].shape[0], s["pad_in"].shape[0], s["net_in"].shape[0]
        node_in[i, :n] = s["node_in"]
        node_mask[i, :n] = s["node_mask"]
        node_placed[i, :n] = s["node_placed"]
        pad_in[i, :m] = s["pad_in"]
        pad_mask[i, :m] = s["pad_mask"]
        pad_placed[i, :m] = s["pad_placed"]
        if k:
            net_in[i, :k] = s["net_in"]
            net_mask[i, :k] = s["net_mask"]
            net_active[i, :k] = s["net_active"]
        fine[i] = s["spatial_fine"]
        coarse[i] = s["spatial_coarse"]
        board[i] = s["board"]
        progress[i] = s["progress"]
        y[i] = s["y"]
        meta.append(s["meta"])
    return {
        "node_in": torch.from_numpy(node_in),
        "node_mask": torch.from_numpy(node_mask),
        "node_placed": torch.from_numpy(node_placed),
        "pad_in": torch.from_numpy(pad_in),
        "pad_mask": torch.from_numpy(pad_mask),
        "pad_placed": torch.from_numpy(pad_placed),
        "net_in": torch.from_numpy(net_in),
        "net_mask": torch.from_numpy(net_mask),
        "net_active": torch.from_numpy(net_active),
        "spatial_fine": torch.from_numpy(fine),
        "spatial_coarse": torch.from_numpy(coarse),
        "board": torch.from_numpy(board),
        "progress": torch.from_numpy(progress),
        "y": torch.from_numpy(y),
        "_meta": meta,
    }


def _padded_stack_raw(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """raw_x 基线：原始 x 字段按 batch 内最大 N/M/K pad（槽位索引与全局权重对齐）。"""
    B = len(samples)
    Nmax = max(s["raw_node_type"].shape[0] for s in samples)
    Mmax = max(s["raw_pad_com"].shape[0] for s in samples)
    Kmax = max(s["raw_net_array"].shape[0] for s in samples)
    Pmax = Nmax + 1
    raw_node_type = np.zeros((B, Nmax), dtype=np.float32)
    raw_node_w = np.zeros((B, Nmax), dtype=np.float32)
    raw_node_h = np.zeros((B, Nmax), dtype=np.float32)
    raw_node_movable = np.zeros((B, Nmax), dtype=np.float32)
    raw_node_state = np.zeros((B, Nmax, 9), dtype=np.float32)
    raw_node_mask = np.zeros((B, Nmax), dtype=np.bool_)
    raw_comp_ptr = np.zeros((B, Pmax), dtype=np.float32)
    raw_comp_ptr_mask = np.zeros((B, Pmax), dtype=np.bool_)
    raw_comp_ids = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_com = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_net = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_x = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_y = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_w = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_h = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_lr = np.zeros((B, Mmax), dtype=np.float32)
    raw_pad_mask = np.zeros((B, Mmax), dtype=np.bool_)
    raw_net_array = np.zeros((B, Kmax, 3), dtype=np.float32)
    raw_net_mask = np.zeros((B, Kmax), dtype=np.bool_)
    raw_G = np.zeros((B, Nmax, Kmax), dtype=np.float32)
    raw_spatial_fine = np.zeros((B, 3, GRID, GRID), dtype=np.float32)
    raw_spatial_coarse = np.zeros((B, 1, COARSE, COARSE), dtype=np.float32)
    raw_board = np.zeros((B, 2), dtype=np.float32)
    y = np.zeros((B,), dtype=np.float32)
    meta = []
    for i, s in enumerate(samples):
        n = s["raw_node_type"].shape[0]
        m = s["raw_pad_com"].shape[0]
        k = s["raw_net_array"].shape[0]
        raw_node_type[i, :n] = s["raw_node_type"]
        raw_node_w[i, :n] = s["raw_node_w"]
        raw_node_h[i, :n] = s["raw_node_h"]
        raw_node_movable[i, :n] = s["raw_node_movable"]
        raw_node_state[i, :n] = s["raw_node_state"]
        raw_node_mask[i, :n] = True
        raw_comp_ptr[i, :n + 1] = s["raw_comp_ptr"]
        raw_comp_ptr_mask[i, :n + 1] = True
        raw_comp_ids[i, :m] = s["raw_comp_ids"]
        raw_pad_com[i, :m] = s["raw_pad_com"]
        raw_pad_net[i, :m] = s["raw_pad_net"]
        raw_pad_x[i, :m] = s["raw_pad_x"]
        raw_pad_y[i, :m] = s["raw_pad_y"]
        raw_pad_w[i, :m] = s["raw_pad_w"]
        raw_pad_h[i, :m] = s["raw_pad_h"]
        raw_pad_lr[i, :m] = s["raw_pad_lr"]
        raw_pad_mask[i, :m] = True
        if k:
            raw_net_array[i, :k] = s["raw_net_array"]
            raw_net_mask[i, :k] = True
            raw_G[i, :n, :k] = s["raw_G"]
        raw_spatial_fine[i] = s["raw_spatial_fine"]
        raw_spatial_coarse[i] = s["raw_spatial_coarse"]
        raw_board[i] = s["raw_board"]
        y[i] = s["y"]
        meta.append(s["meta"])
    return {
        "raw_node_type": torch.from_numpy(raw_node_type),
        "raw_node_w": torch.from_numpy(raw_node_w),
        "raw_node_h": torch.from_numpy(raw_node_h),
        "raw_node_movable": torch.from_numpy(raw_node_movable),
        "raw_node_state": torch.from_numpy(raw_node_state),
        "raw_node_mask": torch.from_numpy(raw_node_mask),
        "raw_comp_ptr": torch.from_numpy(raw_comp_ptr),
        "raw_comp_ptr_mask": torch.from_numpy(raw_comp_ptr_mask),
        "raw_comp_ids": torch.from_numpy(raw_comp_ids),
        "raw_pad_com": torch.from_numpy(raw_pad_com),
        "raw_pad_net": torch.from_numpy(raw_pad_net),
        "raw_pad_x": torch.from_numpy(raw_pad_x),
        "raw_pad_y": torch.from_numpy(raw_pad_y),
        "raw_pad_w": torch.from_numpy(raw_pad_w),
        "raw_pad_h": torch.from_numpy(raw_pad_h),
        "raw_pad_lr": torch.from_numpy(raw_pad_lr),
        "raw_pad_mask": torch.from_numpy(raw_pad_mask),
        "raw_net_array": torch.from_numpy(raw_net_array),
        "raw_net_mask": torch.from_numpy(raw_net_mask),
        "raw_G": torch.from_numpy(raw_G),
        "raw_spatial_fine": torch.from_numpy(raw_spatial_fine),
        "raw_spatial_coarse": torch.from_numpy(raw_spatial_coarse),
        "raw_board": torch.from_numpy(raw_board),
        "y": torch.from_numpy(y),
        "_meta": meta,
    }


def _padded_stack_field(samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    B = len(samples)
    Nmax = max(s["node_type_id"].shape[0] for s in samples)
    Mmax = max(s["pad_feat"].shape[0] for s in samples)
    Kmax = max(s["net_feat"].shape[0] for s in samples)
    node_type_id = np.zeros((B, Nmax), dtype=np.int64)
    node_w = np.zeros((B, Nmax), dtype=np.float32)
    node_h = np.zeros((B, Nmax), dtype=np.float32)
    node_movable = np.zeros((B, Nmax), dtype=np.float32)
    node_state = np.zeros((B, Nmax, 9), dtype=np.float32)
    node_mask = np.zeros((B, Nmax), dtype=np.bool_)
    pad_feat = np.zeros((B, Mmax, 10), dtype=np.float32)
    pad_mask = np.zeros((B, Mmax), dtype=np.bool_)
    net_feat = np.zeros((B, Kmax, 7), dtype=np.float32)
    net_mask = np.zeros((B, Kmax), dtype=np.bool_)
    fine = np.zeros((B, 3, GRID, GRID), dtype=np.float32)
    coarse = np.zeros((B, 1, COARSE, COARSE), dtype=np.float32)
    board = np.zeros((B, 2), dtype=np.float32)
    y = np.zeros((B,), dtype=np.float32)
    meta = []
    has_g = "g" in samples[0]
    g = np.zeros((B, Nmax, Kmax), dtype=np.bool_) if has_g else None
    g_vgae = np.zeros((B, 128), dtype=np.float32) if not has_g else None
    for i, s in enumerate(samples):
        n = s["node_type_id"].shape[0]
        m = s["pad_feat"].shape[0]
        k = s["net_feat"].shape[0]
        node_type_id[i, :n] = s["node_type_id"]
        node_w[i, :n] = s["node_w"]
        node_h[i, :n] = s["node_h"]
        node_movable[i, :n] = s["node_movable"]
        node_state[i, :n] = s["node_state"]
        node_mask[i, :n] = s["node_mask"]
        if m:
            pad_feat[i, :m] = s["pad_feat"]
            pad_mask[i, :m] = s["pad_mask"]
        if k:
            net_feat[i, :k] = s["net_feat"]
            net_mask[i, :k] = s["net_mask"]
        fine[i] = s["spatial_fine"]
        coarse[i] = s["spatial_coarse"]
        board[i] = s["board"]
        y[i] = s["y"]
        meta.append(s["meta"])
        if has_g:
            if n and k:
                g[i, :n, :k] = s["g"]
        else:
            g_vgae[i] = s["g_vgae"]
    out = {
        "node_type_id": torch.from_numpy(node_type_id),
        "node_w": torch.from_numpy(node_w),
        "node_h": torch.from_numpy(node_h),
        "node_movable": torch.from_numpy(node_movable),
        "node_state": torch.from_numpy(node_state),
        "node_mask": torch.from_numpy(node_mask),
        "pad_feat": torch.from_numpy(pad_feat),
        "pad_mask": torch.from_numpy(pad_mask),
        "net_feat": torch.from_numpy(net_feat),
        "net_mask": torch.from_numpy(net_mask),
        "spatial_fine": torch.from_numpy(fine),
        "spatial_coarse": torch.from_numpy(coarse),
        "board": torch.from_numpy(board),
        "y": torch.from_numpy(y),
        "_meta": meta,
    }
    if has_g:
        out["g"] = torch.from_numpy(g)
    else:
        out["g_vgae"] = torch.from_numpy(g_vgae)
    return out


def _stack_samples(samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    backbone = cfg.get("backbone", "multi")
    if backbone == "field":
        return _padded_stack_field(samples, cfg)
    return _padded_stack_raw(samples) if backbone == "raw_x" else _padded_stack(samples)


class TrainBatches(IterableDataset):
    """每 board 每 epoch 1 正 + 1 负，k 随机（正负同 k、同 S）；batch = 32 board × 2 = 64 状态。"""

    def __init__(self, boards: List[str], cfg: Dict[str, Any], epoch: int,
                 boards_per_batch: int = 32):
        self.boards = boards
        self.cfg = cfg
        self.epoch = int(epoch)
        self.bpb = int(boards_per_batch)

    def __iter__(self):
        ws = _ensure_worker(self.cfg)
        wi = get_worker_info()
        wid, nworkers = (wi.id, wi.num_workers) if wi else (0, 1)
        perm = np.random.default_rng(_seed_of(self.cfg["seed"], "perm", self.epoch)).permutation(len(self.boards))
        my_boards = [self.boards[i] for i in perm[wid::nworkers]]
        rng = np.random.default_rng(_seed_of(self.cfg["seed"], "sample", self.epoch, wid))
        sampling = self.cfg["sampling"]
        buf: List[Dict[str, Any]] = []
        for board in my_boards:
            bd = ws.load_board(board)
            n = bd.N
            if n < 1:
                continue
            order = ws.order(board)
            if len(order) != n:
                raise ValueError(f"{board}: order 长度 {len(order)} ≠ N {n}")
            vmax = ws.valid_steps(board)
            if vmax < 1:
                continue
            ok = False
            k = 0
            placed_pos = None
            placed_neg = None
            nx_pos = ny_pos = nr_pos = None
            nx_neg = ny_neg = nr_neg = None
            if sampling == "matched_progress":
                # 负样本：DQN/伪DQN 轨迹前缀（前 k 步，同进度 k/N；k 仅在 1..valid_steps 内采）
                # 正样本：与负样本**同一个轨迹前缀 S**（同元件集合），仅位姿换成专家位姿
                # （不再随机抽子集，避免“已放置元件大小/类型分布不同”的 shortcut）
                comp_step, xs, ys, rs = ws.neg_step_poses(board)
                for _attempt in range(8):
                    k = int(rng.integers(1, vmax + 1))
                    placed_neg = comp_step[:k]
                    nx_neg, ny_neg, nr_neg = xs[:k], ys[:k], rs[:k]
                    if not _neg_consistent(bd, placed_neg, nx_neg, ny_neg, nr_neg):
                        ok = True
                        break
                if not ok:
                    ws.ambiguous_skipped += 1
                    continue
                placed_pos = placed_neg.astype(np.int64)
                nx_pos = bd.expert_xy[placed_pos, 0]
                ny_pos = bd.expert_xy[placed_pos, 1]
                nr_pos = bd.expert_rot[placed_pos]
            else:
                nx, ny, nrot = ws.neg_poses(board)
                if len(nx) != n:
                    raise ValueError(f"{board}: dqn_actions 长度 {len(nx)} ≠ N {n}")
                for _attempt in range(8):
                    k = int(rng.integers(1, vmax + 1))
                    if sampling == "random_subset":
                        sub_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
                        pool = order[:vmax] if vmax < n else np.arange(n)
                        placed = sub_rng.choice(pool, size=k, replace=False).astype(np.int64)
                    else:
                        placed = order[:k]
                    if not _neg_consistent(bd, placed, nx[placed], ny[placed], nrot[placed]):
                        placed_pos = placed
                        placed_neg = placed
                        nx_pos, ny_pos, nr_pos = (bd.expert_xy[placed, 0],
                                                  bd.expert_xy[placed, 1],
                                                  bd.expert_rot[placed])
                        nx_neg, ny_neg, nr_neg = nx[placed], ny[placed], nrot[placed]
                        ok = True
                        break
                if not ok:
                    ws.ambiguous_skipped += 1
                    continue
            # 正样本（与负样本同 S / 同进度，专家位姿）
            pos = ws.build_features(bd, placed_pos, nx_pos, ny_pos, nr_pos, 1, "expert")
            # 负样本（同 S 的负轨迹位姿）
            neg = ws.build_features(bd, placed_neg, nx_neg, ny_neg, nr_neg, 0, "negative")
            buf.extend([pos, neg])
            if len(buf) >= 2 * self.bpb:
                yield _stack_samples(buf, self.cfg)
                buf = []
        if buf:
            yield _stack_samples(buf, self.cfg)


def _eval_placed(bd: BoardData, order: np.ndarray, entry: Dict[str, Any],
                 cfg: Dict[str, Any]) -> np.ndarray:
    """正样本/旧模式的 placed 子集。

    - matched_progress / paired_prefix：轨迹顺序前 k 个（与负轨迹前缀同 S，无 composition shortcut）；
    - random_subset：确定性随机 k 元子集（正负同 S，作为随机保留对照）。
    """
    k = int(entry["k"])
    n = int(bd.N)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    sampling = cfg["sampling"]
    if sampling == "random_subset":
        rng = np.random.default_rng(_seed_of(cfg["eval_seed"], "subset", entry["board"], k))
        return rng.choice(n, size=k, replace=False).astype(np.int64)
    return order[:k]


class EvalBatches(IterableDataset):
    """按固定 manifest 重建状态（不重随机）。"""

    def __init__(self, manifest: List[Dict[str, Any]], cfg: Dict[str, Any], batch_size: int = 128):
        self.manifest = manifest
        self.cfg = cfg
        self.batch_size = int(batch_size)

    def __iter__(self):
        ws = _ensure_worker(self.cfg)
        wi = get_worker_info()
        wid, nworkers = (wi.id, wi.num_workers) if wi else (0, 1)
        entries = self.manifest[wid::nworkers]
        sampling = self.cfg["sampling"]
        buf: List[Dict[str, Any]] = []
        for e in entries:
            bd = ws.load_board(e["board"])
            order = ws.order(e["board"])
            if len(order) != bd.N:
                raise ValueError(f"{e['board']}: order 长度不符")
            k = int(e["k"])
            vmax = ws.valid_steps(e["board"])
            if k < 1 or k > vmax:
                raise ValueError(f"{e['board']}: eval k={k} 超出 valid_steps={vmax}")
            if sampling == "matched_progress":
                comp_step, xs, ys, rs = ws.neg_step_poses(e["board"])
                placed = comp_step[:k]
                if int(e["y"]) == 1:
                    s = ws.build_features(bd, placed, bd.expert_xy[placed, 0],
                                          bd.expert_xy[placed, 1], bd.expert_rot[placed],
                                          1, e.get("source", "expert"), int(e["idx"]))
                else:
                    s = ws.build_features(bd, placed, xs[:k], ys[:k], rs[:k],
                                          0, e.get("source", "negative"), int(e["idx"]))
            elif int(e["y"]) == 1:
                placed = _eval_placed(bd, order, e, self.cfg)
                s = ws.build_features(bd, placed, bd.expert_xy[placed, 0],
                                      bd.expert_xy[placed, 1], bd.expert_rot[placed],
                                      1, e.get("source", "expert"), int(e["idx"]))
            else:
                nx, ny, nrot = ws.neg_poses(e["board"])
                placed = _eval_placed(bd, order, e, self.cfg)
                s = ws.build_features(bd, placed, nx[placed], ny[placed], nrot[placed],
                                      0, e.get("source", "negative"), int(e["idx"]))
            buf.append(s)
            if len(buf) >= self.batch_size:
                yield _stack_samples(buf, self.cfg)
                buf = []
        if buf:
            yield _stack_samples(buf, self.cfg)


# ===================== 模型 =====================


class SpatialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 9, 96), nn.ReLU())
        self.fc_coarse = nn.Sequential(nn.Linear(COARSE * COARSE, 64), nn.ReLU())

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        hf = self.fc(self.conv(fine).flatten(1))
        hc = self.fc_coarse(coarse.flatten(1))
        return torch.cat([hf, hc], dim=-1)


class RawXLinear(nn.Module):
    """原始 x 线性基线：所有 raw x 数值字段逐元素加权求和（槽位索引共享权重），无手工特征/图编码。"""

    def __init__(self, n_slots: int, m_slots: int, k_slots: int):
        super().__init__()
        self.n_slots = int(n_slots)
        self.m_slots = int(m_slots)
        self.k_slots = int(k_slots)

        def _p(*shape: int) -> nn.Parameter:
            t = torch.zeros(shape)
            nn.init.normal_(t, std=1e-3)
            return nn.Parameter(t)

        self.w_board = _p(2)
        self.w_node_type = _p(n_slots)
        self.w_node_w = _p(n_slots)
        self.w_node_h = _p(n_slots)
        self.w_node_movable = _p(n_slots)
        self.w_node_state = _p(n_slots, 9)
        self.w_comp_ptr = _p(n_slots + 1)
        self.w_comp_ids = _p(m_slots)
        self.w_pad_com = _p(m_slots)
        self.w_pad_net = _p(m_slots)
        self.w_pad_x = _p(m_slots)
        self.w_pad_y = _p(m_slots)
        self.w_pad_w = _p(m_slots)
        self.w_pad_h = _p(m_slots)
        self.w_pad_lr = _p(m_slots)
        self.w_net = _p(k_slots, 3)
        self.w_G = _p(n_slots, k_slots)
        self.w_fine = _p(3, GRID, GRID)
        self.w_coarse = _p(1, COARSE, COARSE)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        N = b["raw_node_type"].shape[1]
        M = b["raw_pad_com"].shape[1]
        K = b["raw_net_array"].shape[1]
        if N > self.n_slots or M > self.m_slots or K > self.k_slots:
            raise ValueError(f"raw_x batch 尺寸超槽位 N={N}/{self.n_slots} M={M}/{self.m_slots} K={K}/{self.k_slots}")
        nm = b["raw_node_mask"].float()
        pm = b["raw_pad_mask"].float()
        km = b["raw_net_mask"].float()
        s = (b["raw_board"] * self.w_board).sum(dim=1)
        s = s + (b["raw_node_type"] * self.w_node_type[:N] * nm).sum(dim=1)
        s = s + (b["raw_node_w"] * self.w_node_w[:N] * nm).sum(dim=1)
        s = s + (b["raw_node_h"] * self.w_node_h[:N] * nm).sum(dim=1)
        s = s + (b["raw_node_movable"] * self.w_node_movable[:N] * nm).sum(dim=1)
        s = s + (b["raw_node_state"] * self.w_node_state[:N].unsqueeze(0)
                 * nm.unsqueeze(-1)).sum(dim=(1, 2))
        s = s + (b["raw_comp_ptr"] * self.w_comp_ptr[:N + 1]
                 * b["raw_comp_ptr_mask"].float()).sum(dim=1)
        s = s + (b["raw_comp_ids"] * self.w_comp_ids[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_com"] * self.w_pad_com[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_net"] * self.w_pad_net[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_x"] * self.w_pad_x[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_y"] * self.w_pad_y[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_w"] * self.w_pad_w[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_h"] * self.w_pad_h[:M] * pm).sum(dim=1)
        s = s + (b["raw_pad_lr"] * self.w_pad_lr[:M] * pm).sum(dim=1)
        s = s + (b["raw_net_array"] * self.w_net[:K].unsqueeze(0)
                 * km.unsqueeze(-1)).sum(dim=(1, 2))
        s = s + (b["raw_G"] * self.w_G[:N, :K].unsqueeze(0)).sum(dim=(1, 2))
        s = s + (b["raw_spatial_fine"] * self.w_fine).sum(dim=(1, 2, 3))
        s = s + (b["raw_spatial_coarse"] * self.w_coarse).sum(dim=(1, 2, 3))
        return s + self.bias


class DownstreamModel(nn.Module):
    def __init__(self, node_dim: int):
        super().__init__()
        self.node_mlp = nn.Sequential(nn.Linear(node_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        self.pad_mlp = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 16))
        self.net_mlp = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 16))
        self.spatial = SpatialEncoder()
        self.board_mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
        in_dim = 64 + 32 + 32 + (96 + 64) + 16 + 1
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()[..., None]
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        hn = self.node_mlp(b["node_in"])
        node_pool = torch.cat([self._masked_mean(hn, b["node_mask"]),
                               self._masked_mean(hn, b["node_placed"])], dim=-1)
        hp = self.pad_mlp(b["pad_in"])
        pad_pool = torch.cat([self._masked_mean(hp, b["pad_mask"]),
                              self._masked_mean(hp, b["pad_placed"])], dim=-1)
        hnet = self.net_mlp(b["net_in"])
        net_pool = torch.cat([self._masked_mean(hnet, b["net_mask"]),
                              self._masked_mean(hnet, b["net_active"])], dim=-1)
        sp = self.spatial(b["spatial_fine"], b["spatial_coarse"])
        bd = self.board_mlp(b["board"])
        x = torch.cat([node_pool, pad_pool, net_pool, sp, bd, b["progress"]], dim=-1)
        return self.head(x).squeeze(-1)


# ===================== 图分支维度 / 配置 =====================


def _graph_dim_of(branch: str, ckpt: Optional[str]) -> int:
    if branch == "none":
        return 0
    if branch == "pca":
        return 8
    if branch in ("vaeg", "moco"):
        if not ckpt or not os.path.isfile(ckpt):
            raise FileNotFoundError(f"graph_branch={branch} 需要有效的 --graph-ckpt：{ckpt}")
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        if branch == "vaeg":
            return int(sd["mu_c.weight"].shape[0])
        return 32
    raise ValueError(f"未知 graph_branch={branch}")


# ===================== manifest 构造 =====================


def _candidate_ks(limit: int, count: int) -> List[int]:
    """在 1..limit（= min(N, valid_steps)）内均匀挑 count 个进度点，并附加从大到小的候选。"""
    cand: List[int] = []
    lim = int(max(0, limit))
    if lim < 1:
        return cand
    for j in range(max(count, 1)):
        k = int(round((j + 0.5) / max(count, 1) * lim))
        k = max(1, min(lim, k))
        if k not in cand:
            cand.append(k)
    if len(cand) < count:
        for k in range(1, lim + 1):
            if k not in cand:
                cand.append(k)
            if len(cand) >= count + 8:
                break
    for k in range(lim, 0, -1):
        if k not in cand:
            cand.append(k)
    return cand


def _load_expert_ns(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["node_state"], dtype=np.float32)


def build_eval_manifest(boards: Sequence[str], config: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """固定 val/test manifest：每 board 4 正 + 4 负（k 固定；负若偶然一致则排除该 k 并换 k）。"""
    traj_dir = config["traj_dir"]
    x_dir = config["x_dir"]
    with open(os.path.join(traj_dir, "index.json"), encoding="utf-8") as fh:
        tidx = json.load(fh)
    tmeta = {m["board"]: m for m in tidx["boards"]}
    with np.load(os.path.join(traj_dir, "expert_orders.npz"), allow_pickle=False) as z:
        e_ptr, e_comp = z["ptr"].astype(np.int64), z["comp"].astype(np.int64)
    with np.load(os.path.join(traj_dir, "dqn_actions.npz"), allow_pickle=False) as z:
        a_ptr = z["ptr"].astype(np.int64)
        a_x, a_y, a_rot = z["x"].astype(np.float32), z["y"].astype(np.float32), z["rot"].astype(np.int64)
        a_comp = z["comp"].astype(np.int64) if "comp" in z.files else None
    pos_of = {b: i for i, b in enumerate(tidx["board_order"])}
    sampling = config["sampling"]
    split_seed = int(config["eval_seed"])
    n_each = int(config["eval_per_side"])
    entries: List[Dict[str, Any]] = []
    ambiguous: List[Dict[str, Any]] = []
    idx = 0
    for board in sorted(boards):
        if board not in pos_of:
            raise KeyError(f"轨迹索引缺少板：{board}")
        bm = tmeta[board]
        n = int(bm["n"])
        vmax = int(bm.get("valid_steps", n))
        vmax = max(0, min(n, vmax))
        if n < 1 or vmax < 1:
            continue
        pi = pos_of[board]
        order = e_comp[e_ptr[pi]:e_ptr[pi + 1]]
        lo, hi = a_ptr[pi], a_ptr[pi + 1]
        nx_step, ny_step, nrot_step = a_x[lo:hi], a_y[lo:hi], a_rot[lo:hi]
        comp_step = None
        if sampling == "matched_progress":
            comp_step = a_comp[lo:hi] if a_comp is not None else order
            if len(comp_step) != n or len(np.unique(comp_step)) != n or \
                    (n and (comp_step.min() != 0 or comp_step.max() != n - 1)):
                raise ValueError(f"{board}: dqn_actions.comp 不是 0..{n - 1} 的排列")
        ns = _load_expert_ns(os.path.join(x_dir, "boards", f"{board}.npz"))
        ex_xy = ns[:, 1:3].astype(np.float64)
        ex_rot = np.argmax(ns[:, 3:7], axis=1).astype(np.int64)

        def placed_for(k: int) -> np.ndarray:
            if sampling == "random_subset":
                rng = np.random.default_rng(_seed_of(split_seed, "subset", board, k))
                pool = order[:vmax] if vmax < n else np.arange(n)
                return rng.choice(pool, size=k, replace=False)
            return order[:k]

        def neg_expert_consistent(k: int) -> bool:
            if sampling == "matched_progress":
                placed = comp_step[:k]
                xk, yk, rk = nx_step[:k], ny_step[:k], nrot_step[:k]
            else:
                placed = placed_for(k)
                xb = np.zeros((n,), np.float32)
                yb = np.zeros((n,), np.float32)
                rb = np.zeros((n,), np.int64)
                use_comp = a_comp[lo:hi] if a_comp is not None else order
                xb[use_comp] = nx_step
                yb[use_comp] = ny_step
                rb[use_comp] = nrot_step
                xk, yk, rk = xb[placed], yb[placed], rb[placed]
            return bool(((np.abs(xk - ex_xy[placed, 0]) <= EXPERT_TOL)
                         & (np.abs(yk - ex_xy[placed, 1]) <= EXPERT_TOL)
                         & (rk == ex_rot[placed])).all())

        accepted: List[int] = []
        for k in _candidate_ks(vmax, n_each):
            if len(accepted) >= n_each:
                break
            if neg_expert_consistent(k):
                ambiguous.append({"board": board, "k": int(k),
                                  "reason": "negative_expert_consistent"})
                continue
            accepted.append(int(k))
        for k in accepted:
            entries.append({"idx": idx, "board": board, "k": int(k), "y": 1,
                            "source": "expert", "progress": k / n})
            idx += 1
            entries.append({"idx": idx, "board": board, "k": int(k), "y": 0,
                            "source": "negative", "progress": k / n})
            idx += 1
    return entries, ambiguous


# ===================== 评测 / 指标 =====================


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


@torch.no_grad()
def predict(model: nn.Module, manifest: List[Dict[str, Any]], cfg: Dict[str, Any],
            device: torch.device, batch_size: int = 128) -> Dict[str, Any]:
    model.eval()
    ds = EvalBatches(manifest, cfg, batch_size=batch_size)
    loader = DataLoader(ds, batch_size=None, num_workers=int(cfg["workers"]),
                        persistent_workers=False, worker_init_fn=_worker_init_fn)
    logits = np.full((len(manifest),), np.nan, dtype=np.float64)
    metas: List[Optional[Dict[str, Any]]] = [None] * len(manifest)
    total_bce = 0.0
    n_seen = 0
    for batch in loader:
        meta = batch["_meta"]
        idx = np.asarray([m["idx"] for m in meta], dtype=np.int64)
        b = _to_device(batch, device)
        out = model(b).detach().cpu().numpy().astype(np.float64)
        loss = F.binary_cross_entropy_with_logits(
            torch.from_numpy(out.astype(np.float32)),
            torch.from_numpy(b["y"].detach().cpu().numpy().astype(np.float32)),
            reduction="sum").item()
        logits[idx] = out
        for m in meta:
            metas[int(m["idx"])] = m
        total_bce += float(loss)
        n_seen += len(idx)
    if not np.isfinite(logits).all() or any(m is None for m in metas):
        raise RuntimeError(f"预测缺失 {int(np.isnan(logits).sum())} / {len(manifest)}")
    return {"logits": logits, "bce": total_bce / max(n_seen, 1),
            "n": len(manifest), "meta": metas}


def _per_progress_rows(meta: List[Dict[str, Any]], logits: np.ndarray) -> List[Dict[str, Any]]:
    y = np.asarray([m["y"] for m in meta], dtype=np.int64)
    pr = np.asarray([m["progress"] for m in meta], dtype=np.float64)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    bins = np.clip((pr * PROGRESS_BINS).astype(np.int64), 0, PROGRESS_BINS - 1)
    rows = []
    for b in range(PROGRESS_BINS):
        sel = bins == b
        n = int(sel.sum())
        np_ = int(y[sel].sum()) if n else 0
        nn = n - np_
        auc = ap = float("nan")
        if np_ > 0 and nn > 0:
            auc, ap = roc_auc_ap(y[sel], prob[sel])
        rows.append({
            "bin": b, "lo": b / PROGRESS_BINS, "hi": (b + 1) / PROGRESS_BINS,
            "n": n, "n_pos": np_, "n_neg": nn,
            "auc": auc, "ap": ap,
            "mean_prob_pos": float(prob[sel & (y == 1)].mean()) if np_ else float("nan"),
            "mean_prob_neg": float(prob[sel & (y == 0)].mean()) if nn else float("nan"),
        })
    return rows


def metrics_of(meta: List[Dict[str, Any]], logits: np.ndarray, bce: float) -> Dict[str, Any]:
    y = np.asarray([m["y"] for m in meta], dtype=np.int64)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    pr = np.asarray([m["progress"] for m in meta], dtype=np.float64)
    auc, ap = roc_auc_ap(y, prob)
    p_auc, p_ap = roc_auc_ap(y, pr)
    rows = _per_progress_rows(meta, logits)
    valid = [r["auc"] for r in rows if np.isfinite(r["auc"])]
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
        "auc": auc, "ap": ap,
        "acc@0.5": float(((prob >= 0.5).astype(np.int64) == y).mean()),
        "bce": float(bce),
        "progress_only_auc": p_auc, "progress_only_ap": p_ap,
        "per_progress_macro_auc": float(np.mean(valid)) if valid else float("nan"),
        "per_progress_bins_with_both": int(len(valid)),
    }


# ===================== 证据写盘 =====================


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _write_csv(path: str, rows: List[Dict[str, Any]], fields: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(fields))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})


def _code_version() -> Dict[str, Any]:
    out = {"script_sha256": _sha256(os.path.abspath(__file__)),
           "python": sys.version.split()[0], "torch": torch.__version__,
           "numpy": np.__version__}
    try:
        out["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        out["git_status_porcelain"] = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()[:2000]
    except Exception as e:
        out["git_error"] = str(e)
    return out


def _load_split_groups(path: str) -> Dict[str, List[str]]:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    groups = d.get("groups", d)
    return {g: sorted(str(b) for b in groups.get(g, [])) for g in ("train", "val", "test")}


def _leakage_check(groups: Dict[str, List[str]], traj_boards: set, x_boards: set,
                   cfg: Dict[str, Any], strict_missing: bool = False) -> Dict[str, Any]:
    sets = {g: set(v) for g, v in groups.items()}
    inter = {"train&val": sorted(sets["train"] & sets["val"])[:10],
             "train&test": sorted(sets["train"] & sets["test"])[:10],
             "val&test": sorted(sets["val"] & sets["test"])[:10]}
    dup = {g: len(v) - len(set(v)) for g, v in groups.items()}
    missing_traj = {g: len(sets[g] - traj_boards) for g in sets}
    missing_x = {g: len(sets[g] - x_boards) for g in sets}
    usable = {g: sorted(sets[g] & traj_boards & x_boards) for g in sets}
    no_leak = (not any(inter.values())) and all(v == 0 for v in dup.values())
    missing_ok = (not strict_missing) or (all(v == 0 for v in missing_traj.values())
                                          and all(v == 0 for v in missing_x.values()))
    return {
        "pass": bool(no_leak and missing_ok), "base_pass": bool(no_leak),
        "strict_missing": bool(strict_missing),
        "counts": {g: len(v) for g, v in groups.items()},
        "usable_counts": {g: len(v) for g, v in usable.items()},
        "pairwise_intersections": inter, "duplicates_within_group": dup,
        "missing_in_trajectories": missing_traj, "missing_in_x_dir": missing_x,
        "note": "板级隔离：train/val/test 两两不相交、组内不重复；缺 x/轨迹的板被排除并记录（非静默）",
    }


def _copy_trajectories(traj_dir: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    src_abs = os.path.abspath(traj_dir)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return
    for f in ("expert_orders.npz", "dqn_actions.npz", "dqn_fingerprint.json", "index.json"):
        s = os.path.join(src_abs, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst_abs, f))


def _save_sample_states(val_manifest: List[Dict[str, Any]], cfg: Dict[str, Any], out_path: str,
                        max_states: int = 8) -> Dict[str, Any]:
    ws = _ensure_worker(cfg)
    by_board: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
    for e in val_manifest:
        by_board.setdefault(e["board"], []).append(e)
        if len(by_board) >= 4:
            break
    picked: List[Dict[str, Any]] = []
    for b, entries in by_board.items():
        pos = [e for e in entries if e["y"] == 1]
        neg = [e for e in entries if e["y"] == 0]
        if pos:
            picked.append(pos[0])
        if neg:
            picked.append(neg[0])
        if len(picked) >= max_states:
            break
    picked = picked[:max_states]
    arrays: Dict[str, np.ndarray] = {}
    names, ks, ys, progs = [], [], [], []
    for i, e in enumerate(picked):
        bd = ws.load_board(e["board"])
        order = ws.order(e["board"])
        k = int(e["k"])
        if cfg["sampling"] == "matched_progress":
            comp_step, xs, ys_, rs = ws.neg_step_poses(e["board"])
            placed = comp_step[:k]
            if int(e["y"]) == 1:
                sx = bd.expert_xy[placed, 0]
                sy = bd.expert_xy[placed, 1]
                sr = bd.expert_rot[placed]
            else:
                sx, sy, sr = xs[:k], ys_[:k], rs[:k]
        else:
            nx, ny, nrot = ws.neg_poses(e["board"])
            placed = _eval_placed(bd, order, e, cfg)
            sx = bd.expert_xy[placed, 0] if e["y"] == 1 else nx[placed]
            sy = bd.expert_xy[placed, 1] if e["y"] == 1 else ny[placed]
            sr = bd.expert_rot[placed] if e["y"] == 1 else nrot[placed]
        st = ws.rebuild(bd, placed, sx, sy, sr)
        arrays[f"node_state_{i}"] = st["node_state"]
        arrays[f"net_array_{i}"] = st["net_array"]
        arrays[f"spatial_fine_{i}"] = st["spatial_fine"].astype(np.float16)
        arrays[f"spatial_coarse_{i}"] = st["spatial_coarse"].astype(np.float16)
        arrays[f"board_{i}"] = np.asarray([bd.L, bd.H], dtype=np.float32)
        names.append(e["board"])
        ks.append(int(e["k"]))
        ys.append(int(e["y"]))
        progs.append(float(e["progress"]))
    arrays["board_names"] = np.asarray(names)
    arrays["ks"] = np.asarray(ks, dtype=np.int32)
    arrays["ys"] = np.asarray(ys, dtype=np.int8)
    arrays["progress"] = np.asarray(progs, dtype=np.float32)
    np.savez_compressed(out_path, **arrays)
    return {"n_states": len(picked), "board_names": names, "ks": ks, "ys": ys}


def _write_readme(out: str, cfg: Dict[str, Any], results: Dict[str, Any]) -> None:
    lines = [
        "# 下游二分类 run",
        "",
        "任务：给定当前状态 x，判断是否 **expert-consistent**（所有 is_placed=1 元件位姿 == 专家最终位姿）；k=0 排除。",
        "",
        "## 配置摘要",
        "",
        f"- backbone: `{cfg.get('backbone', 'multi')}`；g_encoder={cfg.get('g_encoder')}；"
        f"cov_encoder={cfg.get('cov_encoder')} (ckpt={cfg.get('cov_ckpt')})；"
        f"field_mode={cfg.get('field_mode')}；zero_fields={cfg.get('zero_fields')}；"
        f"graph_branch: `{cfg['graph_branch']}` (graph_dim={cfg['graph_dim']}, ckpt={cfg.get('graph_ckpt')})",
        f"- sampling: `{cfg['sampling']}`（matched_progress：正负同进度+同轨迹前缀 S，正=专家位姿，负=负轨迹位姿）",
        f"- train boards: {results['n_train_boards']}；val: {results['n_val_boards']}；test: {results['n_test_boards']}",
        f"- per board per epoch: 1 正 + 1 负；batch={cfg['batch_size']}；epochs={cfg['epochs']}；patience={cfg['patience']}",
        f"- device: `{cfg['device']}`；seed={cfg['seed']}；eval_seed={cfg['eval_seed']}",
        "",
        "## 目录",
        "",
        "- `config.json` / `code_version.json` / `data_manifest.json`",
        "- `splits/{train,val,test}_boards.json`：官方 split 板清单",
        "- `trajectories/`：expert_orders / dqn_actions / dqn_fingerprint / index",
        "- `train/{history.csv,best.pt,stdout.log}`",
        "- `eval/{val_manifest.json,test_manifest.json,val_predictions.csv,test_predictions.csv,metrics.json,per_progress.csv}`",
        "- `audit/{progress_balance.csv,board_leakage_check.json,label_conflicts.json,sample_states.npz}`",
        "",
        "## 关键指标",
        "",
        f"- best epoch: {results['best_epoch']} (val_auc={results['best_val_auc']:.4f}, val_ap={results['best_val_ap']:.4f})",
        f"- test: auc={results['test_metrics']['auc']:.4f}, ap={results['test_metrics']['ap']:.4f}, "
        f"progress_only_auc={results['test_metrics']['progress_only_auc']:.4f}, "
        f"per_progress_macro_auc={results['test_metrics']['per_progress_macro_auc']:.4f}",
        "",
        "注意：正负样本同进度 m/N 且同放置集合 S（matched_progress：正=前缀 S 的专家位姿，负=同 S 的负轨迹位姿）；"
        "progress 本身不携带标签信息；per-progress 指标用于检查模型不是靠进度走捷径。",
        "",
    ]
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# ===================== main =====================


def _q_model_cfg(args, cov_ckpt: Optional[str]) -> Dict[str, Any]:
    return {
        "g_encoder": str(args.g_encoder),
        "cov_encoder": str(args.cov_encoder),
        "cov_ckpt": cov_ckpt,
        "field_mode": str(args.field_mode),
        "zero_fields": sorted(set(args.zero_fields or [])),
        "raw_n_slots": int(args.raw_n_slots),
        "raw_m_slots": int(args.raw_m_slots),
        "raw_k_slots": int(args.raw_k_slots),
    }


def _make_q_gen_spec(args, x_dir: str, split_file: str, cov_ckpt: Optional[str],
                     graph_ckpt: Optional[str], graph_dim: int) -> Dict[str, Any]:
    mcfg = _q_model_cfg(args, cov_ckpt)
    g_enc = mcfg["g_encoder"]
    ws_cfg = {
        "x_dir": os.path.abspath(x_dir),
        "traj_dir": "",
        "split_file": os.path.abspath(split_file),
        "backbone": "field",
        "g_encoder": g_enc,
        "cov_encoder": mcfg["cov_encoder"],
        "cov_ckpt": cov_ckpt,
        "field_mode": mcfg["field_mode"],
        "zero_fields": mcfg["zero_fields"],
        "graph_branch": "none",
        "graph_ckpt": os.path.abspath(graph_ckpt) if graph_ckpt else None,
        "graph_dim": int(graph_dim),
        "raw_n_slots": int(args.raw_n_slots),
        "raw_m_slots": int(args.raw_m_slots),
        "raw_k_slots": int(args.raw_k_slots),
        "sampling": "matched_progress",
        "seed": int(args.seed),
        "eval_seed": int(args.eval_seed),
        "workers": 0,
    }
    return {
        "x_dir": os.path.abspath(x_dir),
        "cache_dir": os.path.abspath(args.q_cache_dir),
        "dqn_ckpt": os.path.abspath(args.q_dqn_ckpt),
        "model_cfg": mcfg,
        "ws_cfg": ws_cfg,
        "graph_ckpt": os.path.abspath(graph_ckpt) if graph_ckpt else None,
        "lam": float(args.q_lambda),
        "topk": int(args.q_topk),
        "seed": int(args.seed),
        "device": str(args.q_device),
    }


def _prepare_fixed_eval_traj(model, args, groups: Dict[str, List[str]], x_boards: set,
                             out: str, cov_ckpt: Optional[str], graph_ckpt: Optional[str],
                             graph_dim: int, split_file: str) -> str:
    """q_dynamic：用初始冻结模型为 val/test 生成一次固定 Q-guided 轨迹并复用。"""
    import build_downstream_trajectories_q as qgen
    eval_traj_dir = os.path.abspath(args.eval_traj_dir or os.path.join(out, "eval_trajectories_q"))
    eval_boards = sorted((set(groups["val"]) | set(groups["test"])) & x_boards)
    if not eval_boards:
        raise RuntimeError("q_dynamic 固定 eval 轨迹没有可用 val/test 板（检查 split/x）")
    model_cfg = _q_model_cfg(args, cov_ckpt)
    sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model_tag = qgen.state_dict_fingerprint(sd_cpu)
    dqn_abs = os.path.abspath(args.q_dqn_ckpt)
    boards_hash = hashlib.sha256("|".join(eval_boards).encode("utf-8")).hexdigest()
    expected = {
        "policy": "q_model", "lam": float(args.q_lambda), "topk": int(args.q_topk),
        "seed": int(args.seed), "dqn_ckpt": dqn_abs,
        "dqn_ckpt_sha256": _sha256(dqn_abs), "model_tag": model_tag,
        "model_cfg": model_cfg, "boards_hash": boards_hash,
    }
    idx_path = os.path.join(eval_traj_dir, "index.json")
    fp_path = os.path.join(eval_traj_dir, "dqn_fingerprint.json")
    if os.path.isfile(idx_path) and os.path.isfile(fp_path):
        got = json.load(open(fp_path, encoding="utf-8"))
        mism = [k for k in expected if got.get(k) != expected[k]]
        if mism:
            raise RuntimeError(f"固定 eval 轨迹 fingerprint 不匹配（{mism}）：{eval_traj_dir}；"
                               f"请换 --eval-traj-dir 或删除旧目录后重生成")
        print(f"[q_dynamic] 复用固定 eval 轨迹：{eval_traj_dir}（boards={len(eval_boards)}）", flush=True)
        return eval_traj_dir
    if os.path.isdir(eval_traj_dir) and os.listdir(eval_traj_dir):
        raise RuntimeError(f"固定 eval 轨迹目录不完整或缺少 fingerprint：{eval_traj_dir}")
    os.makedirs(os.path.join(out, "generated_traj"), exist_ok=True)
    snap_path = os.path.join(out, "generated_traj", "_init_snapshot.pt")
    torch.save({"state_dict": sd_cpu, "config": model_cfg}, snap_path)
    spec = _make_q_gen_spec(args, os.path.abspath(args.x_dir), split_file,
                            cov_ckpt, graph_ckpt, graph_dim)
    t0 = time.perf_counter()
    print(f"[q_dynamic] 生成固定 eval 轨迹：boards={len(eval_boards)} "
          f"workers={args.q_workers} dir={eval_traj_dir}", flush=True)
    results, errors = qgen.generate_trajectories_for_boards(
        eval_boards, spec, model_ckpt=snap_path, model_tag=model_tag,
        workers=int(args.q_workers))
    fp = dict(expected)
    fp.update({
        "dqn_ckpt_sha256": _sha256(dqn_abs), "cache_dir": os.path.abspath(args.q_cache_dir),
        "x_dir": os.path.abspath(args.x_dir), "boards_hash": boards_hash,
        "eval_boards": len(eval_boards), "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    qgen.write_trajectory_dir(eval_traj_dir, results, errors, fp)
    print(f"[q_dynamic] 固定 eval 轨迹生成完成：ok={len(results)} errors={len(errors)} "
          f"elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return eval_traj_dir


def _train_q_dynamic_epoch(model, opt, opt_dev, train_boards: List[str], cfg: Dict[str, Any],
                           ep: int, args, out: str,
                           train_bins_pos: np.ndarray, train_bins_neg: np.ndarray,
                           train_board_hashes: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """q_dynamic 单个 epoch：按块冻结快照 -> 生成该块负轨迹 -> 训练该块。"""
    import build_downstream_trajectories_q as qgen
    model_cfg = {
        "g_encoder": cfg["g_encoder"], "cov_encoder": cfg["cov_encoder"],
        "cov_ckpt": cfg.get("cov_ckpt"), "field_mode": cfg["field_mode"],
        "zero_fields": cfg.get("zero_fields", []),
        "raw_n_slots": int(cfg["raw_n_slots"]), "raw_m_slots": int(cfg["raw_m_slots"]),
        "raw_k_slots": int(cfg["raw_k_slots"]),
    }
    spec = _make_q_gen_spec(args, cfg["x_dir"], cfg["split_file"], cfg.get("cov_ckpt"),
                            cfg.get("graph_ckpt"), int(cfg.get("graph_dim", 0)))
    gen_root = os.path.join(out, "generated_traj")
    os.makedirs(gen_root, exist_ok=True)
    snap_path = os.path.join(gen_root, ".snapshot_current.pt")
    dqn_abs = os.path.abspath(args.q_dqn_ckpt)
    dqn_sha = _sha256(dqn_abs)
    block_size = max(1, int(args.q_block_boards))
    perm = np.random.default_rng(_seed_of(cfg["seed"], "perm", ep)).permutation(len(train_boards))
    order = [train_boards[i] for i in perm]
    blocks = [order[i:i + block_size] for i in range(0, len(order), block_size)]

    losses: List[float] = []
    n_states = 0
    correct = 0
    n_errors = 0
    n_traj = 0
    for bi, block_boards in enumerate(blocks):
        # 块边界冻结当前模型参数（下一块训练完后再刷新）
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        tag = qgen.state_dict_fingerprint(sd_cpu)
        torch.save({"state_dict": sd_cpu, "config": model_cfg}, snap_path)
        tgen = time.perf_counter()
        results, errors = qgen.generate_trajectories_for_boards(
            block_boards, spec, model_ckpt=snap_path, model_tag=tag,
            workers=int(args.q_workers))
        t_gen = time.perf_counter() - tgen
        block_dir = os.path.join(gen_root, f"epoch_{ep:02d}", f"block_{bi:04d}")
        fp = {
            "policy": "q_model", "lam": float(args.q_lambda), "topk": int(args.q_topk),
            "seed": int(args.seed), "epoch": int(ep), "block": int(bi),
            "model_tag": tag, "dqn_ckpt": dqn_abs, "dqn_ckpt_sha256": dqn_sha,
            "x_dir": cfg["x_dir"], "cache_dir": os.path.abspath(args.q_cache_dir),
        }
        qgen.write_trajectory_dir(block_dir, results, errors, fp)
        n_errors += len(errors)
        trained = sorted(r["board"] for r in results)
        n_traj += len(trained)
        ttr = time.perf_counter()
        if trained:
            block_cfg = dict(cfg)
            block_cfg["traj_dir"] = block_dir
            block_cfg["workers"] = 0
            ds = TrainBatches(trained, block_cfg, ep,
                              boards_per_batch=max(1, args.batch_size // 2))
            loader = DataLoader(ds, batch_size=None, num_workers=0, persistent_workers=False,
                                worker_init_fn=_worker_init_fn)
            model.train()
            for batch in loader:
                meta = batch["_meta"]
                b = _to_device(batch, opt_dev)
                logits = model(b)
                y = b["y"]
                loss = F.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
                with torch.no_grad():
                    pred = (torch.sigmoid(logits) >= 0.5).float()
                    correct += int((pred == y).sum().item())
                n_states += len(meta)
                for m in meta:
                    pb = min(PROGRESS_BINS - 1, int(m["progress"] * PROGRESS_BINS))
                    if m["y"] == 1:
                        train_bins_pos[pb] += 1
                    else:
                        train_bins_neg[pb] += 1
                    if ep == 1:
                        h = int(m["hash"])
                        got = train_board_hashes.get(h)
                        if got is None:
                            train_board_hashes[h] = {"y": int(m["y"]), "meta": m,
                                                     "conflict": False, "other": None}
                        elif got["y"] != int(m["y"]) and not got["conflict"]:
                            got["conflict"] = True
                            got["other"] = m
        print(f"[q_dynamic ep {ep:02d} block {bi + 1}/{len(blocks)}] "
              f"boards={len(trained)}/{len(block_boards)} errors={len(errors)} "
              f"gen={t_gen:.1f}s train={time.perf_counter() - ttr:.1f}s tag={tag[:8]}", flush=True)
    return {"losses": losses, "n_states": n_states, "correct": correct,
            "n_errors": n_errors, "n_traj": n_traj, "n_blocks": len(blocks)}


def main() -> int:
    ap = argparse.ArgumentParser(description="下游 expert-consistent 二分类（动态样本）")
    ap.add_argument("--x-dir", default=os.path.join("result", "x_all"))
    ap.add_argument("--traj-dir", default=os.path.join("result", "trajectories_full"))
    ap.add_argument("--split-file", default=os.path.join("result", "splits_full.json"))
    ap.add_argument("--out", default=os.path.join("runs", "downstream_v1"))
    ap.add_argument("--backbone", choices=["field", "multi", "raw_x"], default="field",
                    help="field=标准预处理+字段encoder(128)+统一MLP头（新标准）；multi/raw_x 为旧版兼容")
    ap.add_argument("--g-encoder", choices=["baseline", "vgae"], default="baseline",
                    help="field backbone 的 G 字段 encoder：baseline=行/列MLP；vgae=固定128维VGAE z_g")
    ap.add_argument("--cov-encoder", choices=["baseline", "pca"], default="baseline",
                    help="sp_cov (net_coverage) 字段 encoder：baseline=CNN；pca=全局 SVD/PCA(128)")
    ap.add_argument("--cov-ckpt", default=None,
                    help="cov_encoder=pca 的 checkpoint（默认 result/coverage_pca/model.pt）")
    ap.add_argument("--field-mode", choices=["all", "g_only"], default="all",
                    help="all=全部字段（G+剩余x）；g_only=仅 G 字段输出，其余字段占位置零")
    ap.add_argument("--zero-fields", nargs="*", default=None,
                    choices=["node", "pad", "net", "g", "sp_occ", "sp_cov", "sp_center", "sp_coarse", "board"],
                    help="额外整段置零消融的字段（保持分类器输入维度不变）")
    ap.add_argument("--raw-n-slots", type=int, default=1024)
    ap.add_argument("--raw-m-slots", type=int, default=4096)
    ap.add_argument("--raw-k-slots", type=int, default=512)
    ap.add_argument("--graph-branch", choices=["none", "vaeg", "moco", "pca"], default="vaeg")
    ap.add_argument("--graph-ckpt", default=None,
                    help="field+g_encoder=vgae 默认 result/vgae_g_global/model.pt；multi 旧版沿用 result/vgae_g/model.pt")
    ap.add_argument("--sampling", choices=["matched_progress", "paired_prefix", "random_subset"],
                    default="matched_progress")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--eval-seed", type=int, default=20261213)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eval-per-side", type=int, default=4)
    ap.add_argument("--train-limit-boards", type=int, default=0, help="smoke 用；0=全部")
    ap.add_argument("--eval-limit-boards", type=int, default=0, help="smoke 用；0=全部")
    ap.add_argument("--strict-missing", action="store_true",
                    help="split 中任何板缺 x 或轨迹就报错退出（默认：排除并记录到 board_leakage_check.json）")
    ap.add_argument("--neg-source", choices=["traj", "q_dynamic"], default="traj",
                    help="traj=旧固定轨迹；q_dynamic=按 128 板/块用冻结下游快照 Q=dqn+λ·prob 动态生成负轨迹")
    ap.add_argument("--q-dqn-ckpt", default=os.path.join("output", "best.pt"),
                    help="q_dynamic 使用的旧 DQN checkpoint")
    ap.add_argument("--q-lambda", type=float, default=1e6,
                    help="q_dynamic 的 λ（Q + λ*sigmoid(logit)）")
    ap.add_argument("--q-topk", type=int, default=20,
                    help="q_dynamic 仅对 DQN top-k 合法动作计算下游模型")
    ap.add_argument("--q-block-boards", type=int, default=128,
                    help="q_dynamic 每个冻结模型快照生成的板数")
    ap.add_argument("--q-cache-dir", default=os.path.join("data", "model_cache_text"),
                    help="q_dynamic 的 PcbModel 缓存目录")
    ap.add_argument("--q-workers", type=int, default=1,
                    help="q_dynamic 生成阶段的进程并行数")
    ap.add_argument("--q-device", default="cpu",
                    help="q_dynamic 生成评分设备（默认 cpu，避免与训练 GPU 冲突）")
    ap.add_argument("--init-ckpt", default=None,
                    help="q_dynamic 暖启动下游 best.pt（同时作为固定 val/test 初始快照）")
    ap.add_argument("--eval-traj-dir", default=None,
                    help="q_dynamic 固定 val/test 负轨迹目录（默认 <out>/eval_trajectories_q）")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("CUDA 不可用，拒绝 --device cuda")
            return 2
        idx = torch.device(args.device).index or 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        free_gb = free_b / (1024 ** 3)
        print(f"device={args.device} {torch.cuda.get_device_name(idx)} "
              f"free={free_gb:.2f}GiB total={total_b / (1024 ** 3):.2f}GiB "
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
        if free_gb < float(args.min_free_gb):
            print(f"空闲显存 {free_gb:.2f}GiB < --min-free-gb {args.min_free_gb} ⇒ 拒绝启动")
            return 2
    device = torch.device(args.device)
    x_dir = os.path.abspath(args.x_dir)
    legacy_traj_dir = os.path.abspath(args.traj_dir)
    traj_dir = legacy_traj_dir
    split_file = os.path.abspath(args.split_file)
    out = os.path.abspath(args.out)
    if out == os.path.abspath(ROOT):
        print("拒绝 --out 指向仓库根")
        return 2
    os.makedirs(out, exist_ok=True)

    backbone = args.backbone
    cov_ckpt = None
    if backbone == "field":
        graph_branch = "none"
        graph_dim = 0
        graph_ckpt = None
        if args.g_encoder == "vgae":
            graph_ckpt = args.graph_ckpt or os.path.join("result", "vgae_g_global", "model.pt")
            graph_ckpt = os.path.abspath(graph_ckpt)
            if not os.path.isfile(graph_ckpt):
                print(f"g_encoder=vgae 需要 VGAE checkpoint：{graph_ckpt}")
                return 2
            graph_dim = 128
        if args.cov_encoder == "pca":
            cov_ckpt = args.cov_ckpt or os.path.join("result", "coverage_pca", "model.pt")
            cov_ckpt = os.path.abspath(cov_ckpt)
            if not os.path.isfile(cov_ckpt):
                print(f"cov_encoder=pca 需要 coverage PCA checkpoint：{cov_ckpt}")
                return 2
    elif backbone == "raw_x":
        graph_branch = "none"
        graph_ckpt = None
        graph_dim = 0
    else:
        graph_branch = args.graph_branch
        graph_ckpt = args.graph_ckpt
        if graph_branch == "vaeg" and not graph_ckpt:
            graph_ckpt = os.path.join("result", "vgae_g", "model.pt")
        if graph_branch == "moco" and not graph_ckpt:
            graph_ckpt = os.path.join("result", "moco_g_enhanced", "model.pt")
        graph_ckpt = os.path.abspath(graph_ckpt) if graph_ckpt else None
        graph_dim = _graph_dim_of(graph_branch, graph_ckpt)
    # ---- 基础板表 ----
    x_boards = {f[:-4] for f in os.listdir(os.path.join(x_dir, "boards")) if f.endswith(".npz")}
    groups = _load_split_groups(split_file)
    if args.train_limit_boards:
        groups["train"] = groups["train"][:args.train_limit_boards]
    if args.eval_limit_boards:
        groups["val"] = groups["val"][:args.eval_limit_boards]
        groups["test"] = groups["test"][:args.eval_limit_boards]

    model_early = None
    if args.neg_source == "q_dynamic":
        if backbone != "field":
            print("--neg-source q_dynamic 仅支持 --backbone field")
            return 2
        if args.sampling != "matched_progress":
            print("--neg-source q_dynamic 仅支持 --sampling matched_progress")
            return 2
        q_dqn_path = os.path.abspath(args.q_dqn_ckpt)
        q_cache = os.path.abspath(args.q_cache_dir)
        if not os.path.isfile(q_dqn_path):
            print(f"q_dynamic 需要 DQN checkpoint：{q_dqn_path}")
            return 2
        if not os.path.isdir(q_cache):
            print(f"q_dynamic 需要 PcbModel 缓存目录：{q_cache}")
            return 2
        from utils.field_downstream_model import FieldBaselineModel
        model_early = FieldBaselineModel(
            g_encoder=args.g_encoder, cov_encoder=args.cov_encoder, cov_ckpt=cov_ckpt,
            field_mode=args.field_mode, zero_fields=args.zero_fields or [],
            n_slots=int(args.raw_n_slots), m_slots=int(args.raw_m_slots),
            k_slots=int(args.raw_k_slots), field_dim=128).to(device)
        if args.init_ckpt:
            init_path = os.path.abspath(args.init_ckpt)
            if not os.path.isfile(init_path):
                print(f"--init-ckpt 不存在：{init_path}")
                return 2
            init_blob = torch.load(init_path, map_location="cpu", weights_only=False)
            init_sd = init_blob["state_dict"] if isinstance(init_blob, dict) and "state_dict" in init_blob else init_blob
            model_early.load_state_dict(init_sd)
            print(f"[q_dynamic] 暖启动加载：{init_path}", flush=True)
        traj_dir = _prepare_fixed_eval_traj(
            model_early, args, groups, x_boards, out, cov_ckpt, graph_ckpt, graph_dim, split_file)
    # 读轨迹 index 获取板数（动态模式读固定 eval 轨迹目录）
    with open(os.path.join(traj_dir, "index.json"), encoding="utf-8") as fh:
        traj_index = json.load(fh)
    traj_boards = set(traj_index["board_order"])
    if args.neg_source == "q_dynamic":
        leak_traj = set(traj_boards) | (set(groups["train"]) & x_boards)
        leak = _leakage_check(groups, leak_traj, x_boards, {}, strict_missing=args.strict_missing)
        _write_json(os.path.join(out, "audit", "board_leakage_check.json"), leak)
        if not leak["pass"]:
            print("board_leakage_check 未通过：", json.dumps(leak, ensure_ascii=False)[:800])
            return 2
        groups["train"] = sorted(set(groups["train"]) & x_boards)
        groups["val"] = sorted(set(groups["val"]) & traj_boards & x_boards)
        groups["test"] = sorted(set(groups["test"]) & traj_boards & x_boards)
        leak["used_counts"] = {g: len(v) for g, v in groups.items()}
        leak["train_traj_note"] = "q_dynamic: train 负轨迹按块动态生成，不预先固化到 eval 轨迹目录"
        _write_json(os.path.join(out, "audit", "board_leakage_check.json"), leak)
    else:
        leak = _leakage_check(groups, traj_boards, x_boards, {}, strict_missing=args.strict_missing)
        _write_json(os.path.join(out, "audit", "board_leakage_check.json"), leak)
        if not leak["pass"]:
            print("board_leakage_check 未通过：", json.dumps(leak, ensure_ascii=False)[:800])
            return 2
        # 排除缺 x / 缺轨迹的板（在 board_leakage_check.json 中如实记录）
        for g in ("train", "val", "test"):
            groups[g] = sorted(set(groups[g]) & traj_boards & x_boards)
        leak["used_counts"] = {g: len(v) for g, v in groups.items()}
        _write_json(os.path.join(out, "audit", "board_leakage_check.json"), leak)

    cfg: Dict[str, Any] = {
        "x_dir": x_dir, "traj_dir": traj_dir, "split_file": split_file,
        "backbone": backbone,
        "g_encoder": args.g_encoder, "cov_encoder": args.cov_encoder,
        "cov_ckpt": cov_ckpt, "field_mode": args.field_mode,
        "zero_fields": sorted(set(args.zero_fields or [])),
        "raw_n_slots": int(args.raw_n_slots), "raw_m_slots": int(args.raw_m_slots),
        "raw_k_slots": int(args.raw_k_slots),
        "graph_branch": graph_branch, "graph_ckpt": graph_ckpt, "graph_dim": graph_dim,
        "sampling": args.sampling, "seed": args.seed, "eval_seed": args.eval_seed,
        "workers": args.workers, "eval_per_side": args.eval_per_side,
    }
    # 固定 manifest
    val_manifest, val_amb = build_eval_manifest(groups["val"], cfg)
    test_manifest, test_amb = build_eval_manifest(groups["test"], cfg)
    _write_json(os.path.join(out, "eval", "val_manifest.json"),
                {"entries": val_manifest, "ambiguous_excluded": val_amb})
    _write_json(os.path.join(out, "eval", "test_manifest.json"),
                {"entries": test_manifest, "ambiguous_excluded": test_amb})
    print(f"manifest: val={len(val_manifest)} (ambiguous {len(val_amb)}) "
          f"test={len(test_manifest)} (ambiguous {len(test_amb)})")

    # 证据：splits / manifest / config
    for g in ("train", "val", "test"):
        _write_json(os.path.join(out, "splits", f"{g}_boards.json"), groups[g])
    _copy_trajectories(traj_dir, os.path.join(out, "trajectories"))

    node_dim = 48 + 9 + graph_dim
    if backbone == "raw_x":
        model_cfg = {"backbone": "raw_x",
                     "raw_slots": {"N": int(args.raw_n_slots), "M": int(args.raw_m_slots),
                                   "K": int(args.raw_k_slots)},
                     "description": "flatten raw x fields -> logistic linear classifier (no pooling/CNN/G encoder)"}
    elif backbone == "field":
        model_cfg = {
            "backbone": "field", "g_encoder": args.g_encoder,
            "cov_encoder": args.cov_encoder, "cov_ckpt": cov_ckpt,
            "field_mode": args.field_mode,
            "zero_fields": sorted(set(args.zero_fields or [])),
            "field_dim": 128,
            "field_encoders": ["node", "pad", "net", "g", "sp_occ", "sp_cov", "sp_center", "sp_coarse"],
            "node_input": "type_emb8 + slot_emb8(独立实例身份) + w/h/movable + node_state9 = 28/node",
            "spatial_fields": {
                "sp_occ": "fine[0] CNN(1→16→32→64, pool2x2)→Linear256→128",
                "sp_cov": ("baseline CNN on fine[1]" if args.cov_encoder == "baseline"
                           else "global SVD/PCA net_coverage scores 128 (frozen basis)"),
                "sp_center": "fine[2] CNN(1→16→32→64, pool2x2)→Linear256→128",
                "sp_coarse": "coarse 20×20 flatten 400 → MLP(128→128)→128",
            },
            "direct_fields": {"board": 2},
            "g_baseline": "masked row/col linear(32)+mean/max pool ->128",
            "g_vgae": "Global fixed z_g 128 (replaces G field output)",
            "head": "MLP((8*128+2=1026)->128->64->1), dropout0.1, 1 logit BCE",
            "no_expert_net": True,
        }
    else:
        model_cfg = {"backbone": "multi", "node_dim": node_dim,
                     "graph_dim": graph_dim, "graph_branch": graph_branch,
                     "spatial": "conv(3->16->32->64, pool3x3)+coarse_mlp",
                     "pool": "masked_mean(valid)+masked_mean(placed/active)",
                     "head": "MLP(->128->64->1)", "dropout": 0.1}
    config = dict(vars(args))
    config.update({
        "x_dir": x_dir, "traj_dir": traj_dir, "split_file": split_file,
        "legacy_traj_dir": legacy_traj_dir,
        "eval_traj_dir": traj_dir if args.neg_source == "q_dynamic" else None,
        "out": out, "backbone": backbone, "graph_branch": graph_branch,
        "g_encoder": args.g_encoder, "cov_encoder": args.cov_encoder,
        "cov_ckpt": cov_ckpt, "field_mode": args.field_mode,
        "zero_fields": sorted(set(args.zero_fields or [])),
        "graph_ckpt": graph_ckpt, "graph_dim": graph_dim,
        "model": model_cfg,
        "split_counts": {g: len(v) for g, v in groups.items()},
        "manifest_counts": {"val": len(val_manifest), "test": len(test_manifest)},
        "label_rule": "y=1 iff all placed components' (x,y,rot) == expert final layout; k=0 excluded",
        "call": " ".join([sys.executable] + sys.argv),
    })
    _write_json(os.path.join(out, "config.json"), config)
    _write_json(os.path.join(out, "code_version.json"), _code_version())
    traj_fp = os.path.join(traj_dir, "dqn_fingerprint.json")
    data_manifest = {
        "x_dir": x_dir, "n_x_boards": len(x_boards),
        "traj_dir": traj_dir, "n_traj_boards": len(traj_boards),
        "legacy_traj_dir": legacy_traj_dir,
        "trajectory_index_summary": {k: traj_index.get(k) for k in
                                     ("mode", "mode_counts", "n_boards", "n_errors", "generated_at")},
        "traj_fingerprint": json.load(open(traj_fp, encoding="utf-8")) if os.path.isfile(traj_fp) else None,
        "graph_ckpt": ({"path": graph_ckpt, "sha256": _sha256(graph_ckpt),
                        "bytes": os.path.getsize(graph_ckpt)} if graph_ckpt and os.path.isfile(graph_ckpt) else None),
    }
    _write_json(os.path.join(out, "data_manifest.json"), data_manifest)

    if model_early is not None:
        model = model_early
    elif backbone == "raw_x":
        model = RawXLinear(int(args.raw_n_slots), int(args.raw_m_slots),
                           int(args.raw_k_slots)).to(device)
    elif backbone == "field":
        from utils.field_downstream_model import FieldBaselineModel
        model = FieldBaselineModel(
            g_encoder=args.g_encoder, cov_encoder=args.cov_encoder, cov_ckpt=cov_ckpt,
            field_mode=args.field_mode,
            zero_fields=args.zero_fields or [],
            n_slots=int(args.raw_n_slots), m_slots=int(args.raw_m_slots),
            k_slots=int(args.raw_k_slots), field_dim=128).to(device)
    else:
        model = DownstreamModel(node_dim).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"device={device} backbone={backbone} g_encoder={args.g_encoder} "
          f"cov_encoder={args.cov_encoder} field_mode={args.field_mode} "
          f"graph_branch={graph_branch} graph_dim={graph_dim} "
          f"node_dim={node_dim} params={n_params} sampling={args.sampling}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 日志双写
    log_lines: List[str] = []

    def log(msg: str) -> None:
        log_lines.append(msg)
        print(msg, flush=True)

    train_bins_pos = np.zeros((PROGRESS_BINS,), dtype=np.int64)
    train_bins_neg = np.zeros((PROGRESS_BINS,), dtype=np.int64)
    history: List[Dict[str, Any]] = []
    best_auc = -1.0
    best_epoch = 0
    best_state = None
    best_val_metrics: Dict[str, Any] = {}
    wait = 0
    train_board_hashes: Dict[int, Tuple[int, Dict[str, Any]]] = {}
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        te = time.perf_counter()
        if args.neg_source == "q_dynamic":
            stat = _train_q_dynamic_epoch(
                model, opt, device, groups["train"], cfg, ep, args, out,
                train_bins_pos, train_bins_neg, train_board_hashes)
            losses = stat["losses"]
            n_states = stat["n_states"]
            correct = stat["correct"]
        else:
            ds = TrainBatches(groups["train"], cfg, ep, boards_per_batch=max(1, args.batch_size // 2))
            loader = DataLoader(ds, batch_size=None, num_workers=int(args.workers),
                                persistent_workers=False, worker_init_fn=_worker_init_fn)
            model.train()
            losses = []
            n_states = 0
            correct = 0
            for batch in loader:
                meta = batch["_meta"]
                b = _to_device(batch, device)
                logits = model(b)
                y = b["y"]
                loss = F.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
                with torch.no_grad():
                    pred = (torch.sigmoid(logits) >= 0.5).float()
                    correct += int((pred == y).sum().item())
                n_states += len(meta)
                for m in meta:
                    bi = min(PROGRESS_BINS - 1, int(m["progress"] * PROGRESS_BINS))
                    if m["y"] == 1:
                        train_bins_pos[bi] += 1
                    else:
                        train_bins_neg[bi] += 1
                    if ep == 1:
                        h = int(m["hash"])
                        got = train_board_hashes.get(h)
                        if got is None:
                            train_board_hashes[h] = {"y": int(m["y"]), "meta": m,
                                                     "conflict": False, "other": None}
                        elif got["y"] != int(m["y"]) and not got["conflict"]:
                            got["conflict"] = True
                            got["other"] = m
        tr_loss = float(np.mean(losses)) if losses else float("nan")
        tr_acc = correct / max(n_states, 1)
        t_train = time.perf_counter() - te

        tv = time.perf_counter()
        val_res = predict(model, val_manifest, cfg, device, args.eval_batch_size)
        val_meta = val_manifest
        val_metrics = metrics_of(val_meta, val_res["logits"], val_res["bce"])
        t_val = time.perf_counter() - tv
        improved = val_metrics["auc"] > best_auc + 1e-4
        if improved:
            best_auc = val_metrics["auc"]
            best_epoch = ep
            best_val_metrics = dict(val_metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        row = {
            "epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
            "train_states": n_states, "train_steps": len(losses),
            "val_loss": val_res["bce"], "val_auc": val_metrics["auc"],
            "val_ap": val_metrics["ap"], "val_acc": val_metrics["acc@0.5"],
            "best_val_auc": best_auc, "best_epoch": best_epoch, "wait": wait,
            "train_s": round(t_train, 2), "val_s": round(t_val, 2),
        }
        history.append(row)
        log(f"epoch {ep:2d}: train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"({n_states} states, {len(losses)} steps, {t_train:.1f}s) | "
            f"val_loss={val_res['bce']:.4f} val_auc={val_metrics['auc']:.4f} "
            f"val_ap={val_metrics['ap']:.4f} val_acc={val_metrics['acc@0.5']:.4f} "
            f"best={best_auc:.4f}@{best_epoch} wait={wait} ({t_val:.1f}s)")
        if wait >= args.patience:
            log(f"early stop at epoch {ep} (patience={args.patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    # --- val / test 最终评测（固定 manifest）---
    val_res = predict(model, val_manifest, cfg, device, args.eval_batch_size)
    val_metrics = metrics_of(val_manifest, val_res["logits"], val_res["bce"])
    test_res = predict(model, test_manifest, cfg, device, args.eval_batch_size)
    test_metrics = metrics_of(test_manifest, test_res["logits"], test_res["bce"])
    for name, manifest, res, met in (("val", val_manifest, val_res, val_metrics),
                                     ("test", test_manifest, test_res, test_metrics)):
        prob = 1.0 / (1.0 + np.exp(-np.clip(res["logits"], -40, 40)))
        rows = []
        for e, lg, p in zip(manifest, res["logits"], prob):
            rows.append({"idx": e["idx"], "board": e["board"], "k": e["k"],
                         "progress": round(float(e["progress"]), 6), "y": e["y"],
                         "source": e["source"], "logit": float(lg), "prob": float(p)})
        _write_csv(os.path.join(out, "eval", f"{name}_predictions.csv"), rows,
                   ["idx", "board", "k", "progress", "y", "source", "logit", "prob"])
        _write_csv(os.path.join(out, "eval", f"{name}_per_progress.csv"),
                   _per_progress_rows(manifest, res["logits"]),
                   ["bin", "lo", "hi", "n", "n_pos", "n_neg", "auc", "ap",
                    "mean_prob_pos", "mean_prob_neg"])
        met = dict(met)
        met["set"] = name
        met["best_epoch"] = best_epoch
        _write_json(os.path.join(out, "eval", f"{name}_metrics.json"), met)
    _write_csv(os.path.join(out, "eval", "per_progress.csv"),
               _per_progress_rows(test_manifest, test_res["logits"]),
               ["bin", "lo", "hi", "n", "n_pos", "n_neg", "auc", "ap",
                "mean_prob_pos", "mean_prob_neg"])
    metrics_all = {"best_epoch": best_epoch, "best_val_auc": best_auc,
                   "n_params": n_params, "epochs_run": len(history),
                   "val": val_metrics, "test": test_metrics,
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
    _write_json(os.path.join(out, "eval", "metrics.json"), metrics_all)

    # --- audit：progress_balance / label_conflicts / sample_states ---
    val_manifest_meta = val_manifest
    test_manifest_meta = test_manifest
    rows = []
    for sname, manifest in (("train_sampled_all_epochs", None), ("val_manifest", val_manifest_meta),
                            ("test_manifest", test_manifest_meta)):
        if manifest is None:
            for b in range(PROGRESS_BINS):
                rows.append({"set": sname, "bin": b, "lo": b / PROGRESS_BINS,
                             "hi": (b + 1) / PROGRESS_BINS,
                             "n_pos": int(train_bins_pos[b]), "n_neg": int(train_bins_neg[b]),
                             "pos_rate": float(train_bins_pos[b]) /
                             max(int(train_bins_pos[b] + train_bins_neg[b]), 1)})
        else:
            pr = np.asarray([m["progress"] for m in manifest])
            yy = np.asarray([m["y"] for m in manifest])
            bins = np.clip((pr * PROGRESS_BINS).astype(int), 0, PROGRESS_BINS - 1)
            for b in range(PROGRESS_BINS):
                sel = bins == b
                np_ = int((yy[sel] == 1).sum())
                nn = int((yy[sel] == 0).sum())
                rows.append({"set": sname, "bin": b, "lo": b / PROGRESS_BINS,
                             "hi": (b + 1) / PROGRESS_BINS, "n_pos": np_, "n_neg": nn,
                             "pos_rate": float(np_) / max(np_ + nn, 1)})
    _write_csv(os.path.join(out, "audit", "progress_balance.csv"), rows,
               ["set", "bin", "lo", "hi", "n_pos", "n_neg", "pos_rate"])

    conflicts = {"rule": "同一 state_hash 不得同时出现 y=0 与 y=1；k=0 已排除", "val": {}, "test": {},
                 "train_epoch1": {}}
    for name, res, amb in (("val", val_res, val_amb), ("test", test_res, test_amb)):
        buckets: Dict[int, set] = {}
        for m in res["meta"]:
            hh = int(m["hash"])
            buckets.setdefault(hh, set()).add(int(m["y"]))
        conf = [int(hh) for hh, ys in buckets.items() if len(ys) > 1]
        conflicts[name] = {"n_states": len(res["meta"]), "n_unique_hashes": len(buckets),
                           "n_conflicts": len(conf), "conflict_hash_examples": conf[:20],
                           "ambiguous_excluded": len(amb)}
    tr_conf = []
    for h, got in train_board_hashes.items():
        if got.get("conflict"):
            tr_conf.append({"hash": int(h), "example": got.get("meta"), "other": got.get("other")})
    conflicts["train_epoch1"] = {"n_states": len(train_board_hashes), "n_conflicts": len(tr_conf),
                                 "conflicts": tr_conf[:20],
                                 "note": "仅 epoch 1 的全部动态采样做 hash 冲突检查"}
    _write_json(os.path.join(out, "audit", "label_conflicts.json"), conflicts)

    sample_info = _save_sample_states(val_manifest, cfg, os.path.join(out, "audit", "sample_states.npz"))
    log(f"sample_states: {json.dumps(sample_info, ensure_ascii=False)}")

    # --- 保存 history / best.pt / stdout ---
    _write_csv(os.path.join(out, "train", "history.csv"), history,
               ["epoch", "train_loss", "train_acc", "train_states", "train_steps",
                "val_loss", "val_auc", "val_ap", "val_acc", "best_val_auc", "best_epoch",
                "wait", "train_s", "val_s"])
    _write_json(os.path.join(out, "train", "history.json"), history)
    torch.save({"state_dict": model.state_dict(),
                "config": {"backbone": backbone, "g_encoder": args.g_encoder,
                           "cov_encoder": args.cov_encoder, "cov_ckpt": cov_ckpt,
                           "field_mode": args.field_mode,
                           "zero_fields": sorted(set(args.zero_fields or [])),
                           "node_dim": node_dim, "graph_dim": graph_dim,
                           "graph_branch": graph_branch,
                           "raw_slots": {"N": int(args.raw_n_slots), "M": int(args.raw_m_slots),
                                         "K": int(args.raw_k_slots)}},
                "epoch": best_epoch, "val_metrics": best_val_metrics}, os.path.join(out, "train", "best.pt"))
    with open(os.path.join(out, "train", "stdout.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log_lines) + "\n")

    results = {"n_train_boards": len(groups["train"]), "n_val_boards": len(groups["val"]),
               "n_test_boards": len(groups["test"]), "best_epoch": best_epoch,
               "best_val_auc": best_auc,
               "best_val_ap": float(best_val_metrics.get("ap", float("nan"))),
               "test_metrics": test_metrics}
    _write_readme(out, config, results)
    log(f"[done] test auc={test_metrics['auc']:.4f} ap={test_metrics['ap']:.4f} "
        f"progress_only_auc={test_metrics['progress_only_auc']:.4f} "
        f"per_progress_macro_auc={test_metrics['per_progress_macro_auc']:.4f} "
        f"elapsed={metrics_all['elapsed_s']}s out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
