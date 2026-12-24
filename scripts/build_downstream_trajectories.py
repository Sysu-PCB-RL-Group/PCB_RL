# -*- coding: utf-8 -*-
"""下游动态样本的**轨迹动作**预生成（不保存每个完整状态 x）。

产物（默认 `result/trajectories_full/`）：
    expert_orders.npz       每板固定放置顺序（x 节点索引）
    dqn_actions.npz         每板负轨迹每个放置步的位姿（前 dqn_len 步来自 DQN，其余随机合法补齐）
    index.json              逐板：n / mode / dqn_len / stop_reason / step_source 统计
    dqn_fingerprint.json    DQN checkpoint 指纹、env 配置、策略（dqn / random fallback）统计

负轨迹来源：
    1. 有 PcbModel 缓存（`--cache-dir/<board>.pkl`）时，用旧 DQN 贪心策略在 `PcbEnv`
       （`use_lookahead=False, verify=False, with_contrib=False`）里走一局；
    2. 无缓存 / DQN 提前结束时，用**纯 x 的近似合法随机放置**补齐：200×200 格中心 +
       随机旋转，pad AABB 不越板框；与已放 pad 若有共享层则保持 0.2mm 间距。
       找不到时允许重叠（step_source=2，记录在案）。
    3. 专家轨迹 = 同一放置顺序 + 专家最终位姿（运行时从 raw x 的 node_state 直接取）。

x 字段口径与 `scripts/build_x.py` 一致；`pad_x/pad_y` 是 pad 局部 bbox 中心（θ=0）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

STEP_DQN = 0
STEP_RANDOM_LEGAL = 1
STEP_RANDOM_RELAXED = 2
STEP_MASK_RANDOM = 3
STEP_PAD = 255
STEP_SOURCE_NAMES = {STEP_DQN: "dqn", STEP_RANDOM_LEGAL: "random_legal",
                     STEP_RANDOM_RELAXED: "random_relaxed", STEP_MASK_RANDOM: "mask_random",
                     STEP_PAD: "pad"}
GRID_BINS = 200


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_of(*parts: Any) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little")


class BoardData:
    """一块板从 raw x 可由 numpy 直接重建的全部静态信息。"""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as z:
            self.raw = {k: z[k] for k in z.files}
        r = self.raw
        self.board = os.path.basename(path)[:-4]
        self.meta = json.loads(str(r["meta"]))
        self.x0, self.y0, self.x1, self.y1 = (float(v) for v in self.meta["board_bbox"])
        self.L, self.H = (float(v) for v in r["board"])
        self.N = int(len(r["node_type_id"]))
        self.M = int(len(r["pad_com_id"]))
        self.K = int(max(0, len(r["G_net_ptr"]) - 1))
        ns = np.asarray(r["node_state"], dtype=np.float32)
        self.expert_ns = ns
        self.expert_xy = ns[:, 1:3].astype(np.float64)
        self.expert_rot = np.argmax(ns[:, 3:7], axis=1).astype(np.int64)
        self.comp_layer = np.argmax(ns[:, 7:9], axis=1).astype(np.int64)
        self.pad_com = np.asarray(r["pad_com_id"], dtype=np.int64)
        self.pad_net = np.asarray(r["pad_net_id"], dtype=np.int64)
        self.pad_x = np.asarray(r["pad_x"], dtype=np.float64)
        self.pad_y = np.asarray(r["pad_y"], dtype=np.float64)
        self.pad_w = np.asarray(r["pad_w"], dtype=np.float64)
        self.pad_h = np.asarray(r["pad_h"], dtype=np.float64)
        self.pad_lr = np.asarray(r["pad_layer_relation"], dtype=np.int64)
        self.comp_ptr = np.asarray(r["component_pad_ptr"], dtype=np.int64)
        self.pad_count = np.diff(self.comp_ptr)[: self.N]
        if "node_w_mm" in r and "node_h_mm" in r:
            self.node_w_mm = np.asarray(r["node_w_mm"], dtype=np.float64)
            self.node_h_mm = np.asarray(r["node_h_mm"], dtype=np.float64)
            self.node_w = self.node_w_mm / max(self.L, 1e-9)
            self.node_h = self.node_h_mm / max(self.H, 1e-9)
        else:
            self.node_w = np.asarray(r["node_w_norm"], dtype=np.float64)
            self.node_h = np.asarray(r["node_h_norm"], dtype=np.float64)
            self.node_w_mm = self.node_w * max(self.L, 1e-9)
            self.node_h_mm = self.node_h * max(self.H, 1e-9)
        self._rot_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._bits_cache: Dict[int, Tuple[int, ...]] = {}

    def expert_pose(self, c: int) -> Tuple[float, float, int]:
        return float(self.expert_xy[c, 0]), float(self.expert_xy[c, 1]), int(self.expert_rot[c])

    def rot_boxes(self, c: int, rot: int) -> np.ndarray:
        key = (int(c), int(rot))
        got = self._rot_cache.get(key)
        if got is not None:
            return got
        ids = np.arange(self.comp_ptr[c], self.comp_ptr[c + 1])
        lx, ly = self.pad_x[ids], self.pad_y[ids]
        w, h = self.pad_w[ids], self.pad_h[ids]
        th = int(rot) * math.pi / 2.0
        co, si = math.cos(th), math.sin(th)
        rcx = lx * co + ly * si
        rcy = -lx * si + ly * co
        hw = (abs(co) * w + abs(si) * h) / 2.0
        hh = (abs(si) * w + abs(co) * h) / 2.0
        out = np.stack([rcx - hw, rcy - hh, rcx + hw, rcy + hh], axis=1).astype(np.float64)
        self._rot_cache[key] = out
        return out

    def pad_bits(self, c: int) -> np.ndarray:
        got = self._bits_cache.get(int(c))
        if got is not None:
            return got
        ids = np.arange(self.comp_ptr[c], self.comp_ptr[c + 1])
        lr = self.pad_lr[ids]
        lay = int(self.comp_layer[c])
        bits = np.where(lr == 0, 1 << lay, np.where(lr == 1, 1 << (1 - lay), 3)).astype(np.int64)
        self._bits_cache[int(c)] = bits
        return bits

    def fallback_order(self) -> np.ndarray:
        """无 PcbModel 时的确定性顺序：小件在前（随机放置更易合法），tie 用节点索引。"""
        area = self.node_w * self.node_h
        return np.lexsort((np.arange(self.N), self.pad_count, area)).astype(np.int32)


class PlacementRecorder:
    """记录负轨迹的每一步位姿；同时维护已放 pad 的全局 AABB（供随机合法放置判定）。"""

    def __init__(self, bd: BoardData, rng: np.random.Generator):
        self.bd = bd
        self.rng = rng
        self.boxes = np.zeros((0, 4), dtype=np.float64)
        self.bits = np.zeros((0,), dtype=np.int64)

    def boxes_at(self, c: int, rot: int, xn: float, yn: float) -> Tuple[np.ndarray, np.ndarray]:
        bd = self.bd
        rel = bd.rot_boxes(c, rot)
        ax = bd.x0 + float(xn) * bd.L
        ay = bd.y0 + float(yn) * bd.H
        boxes = rel + np.array([ax, ay, ax, ay])[None, :]
        return boxes, bd.pad_bits(c)

    def place(self, c: int, rot: int, xn: float, yn: float) -> np.ndarray:
        boxes, _bits = self.boxes_at(c, rot, xn, yn)
        # 只追加在当前板内的 pad（越界极少见，仅 DQN 理论上不会发生）
        self.boxes = np.concatenate([self.boxes, boxes], axis=0)
        self.bits = np.concatenate([self.bits, self.bd.pad_bits(c)], axis=0)
        return boxes

    def can_place(self, boxes: np.ndarray, bits: np.ndarray, *, gap: float,
                  check_bounds: bool = True) -> bool:
        bd = self.bd
        if check_bounds:
            ok = ((boxes[:, 0] >= bd.x0) & (boxes[:, 2] <= bd.x1)
                  & (boxes[:, 1] >= bd.y0) & (boxes[:, 3] <= bd.y1))
            if not bool(ok.all()):
                return False
        if self.boxes.shape[0] == 0:
            return True
        layer_ov = (bits[:, None] & self.bits[None, :]) != 0
        if not bool(layer_ov.any()):
            return True
        pb = self.boxes
        ox = (boxes[:, None, 0] < pb[None, :, 2] + gap) & (boxes[:, None, 2] > pb[None, :, 0] - gap)
        oy = (boxes[:, None, 1] < pb[None, :, 3] + gap) & (boxes[:, None, 3] > pb[None, :, 1] - gap)
        return not bool((ox & oy & layer_ov).any())

    def sample_pose(self, c: int, *, legal_tries: int = 80, relax_tries: int = 40) -> Tuple[float, float, int, int]:
        """返回 `(xn, yn, rot, step_source)`；避免与专家位姿完全重合。"""
        bd = self.bd
        ex, ey, er = bd.expert_pose(c)
        n = GRID_BINS
        for attempt in range(legal_tries):
            rot = int(self.rng.integers(0, 4))
            i = int(self.rng.integers(0, n))
            j = int(self.rng.integers(0, n))
            xn = (i + 0.5) / n
            yn = (j + 0.5) / n
            if abs(xn - ex) < 1e-6 and abs(yn - ey) < 1e-6 and rot == er:
                continue
            boxes, bits = self.boxes_at(c, rot, xn, yn)
            if self.can_place(boxes, bits, gap=0.2):
                return xn, yn, rot, STEP_RANDOM_LEGAL
        # 放宽间距（0.2mm 软间距取消，仍不越界、pad AABB 仍不重叠）
        for _ in range(relax_tries):
            rot = int(self.rng.integers(0, 4))
            i = int(self.rng.integers(0, n))
            j = int(self.rng.integers(0, n))
            xn = (i + 0.5) / n
            yn = (j + 0.5) / n
            if abs(xn - ex) < 1e-6 and abs(yn - ey) < 1e-6 and rot == er:
                continue
            boxes, bits = self.boxes_at(c, rot, xn, yn)
            if self.can_place(boxes, bits, gap=0.0, check_bounds=True):
                return xn, yn, rot, STEP_RANDOM_RELAXED
        # 最后兜底：允许重叠（仍取板内随机归一化位姿、仍不与专家位姿重合）
        for _ in range(64):
            rot = int(self.rng.integers(0, 4))
            xn = float(self.rng.uniform(0.02, 0.98))
            yn = float(self.rng.uniform(0.02, 0.98))
            if abs(xn - ex) < 1e-6 and abs(yn - ey) < 1e-6 and rot == er:
                continue
            return xn, yn, rot, STEP_RANDOM_RELAXED
        return 0.5, 0.5, int(self.rng.integers(0, 4)), STEP_RANDOM_RELAXED


# ---------------- DQN（worker 内懒加载） ----------------

_W: Dict[str, Any] = {}


def _get_agent():
    if _W.get("agent") is not None:
        return _W["agent"]
    import torch
    from env.dqn_agent import DoubleDQNAgent
    torch.set_num_threads(1)
    ckpt = _W["ckpt"]
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "agent" not in blob:
        raise ValueError(f"权重文件缺少 'agent': {ckpt}")
    agent = DoubleDQNAgent(capacity=1, batch_size=1, device="cpu")
    agent.load_state_dict(blob["agent"])
    agent.net.eval()
    _W["agent"] = agent
    _W["agent_meta"] = {"episode": blob.get("episode"), "eval": blob.get("eval"),
                        "config": blob.get("config")}
    return agent


def _dqn_trajectory(board: str, board_path: str, policy: str = "dqn") -> Dict[str, Any]:
    """用 PcbEnv 走一局，返回放置顺序（x 节点索引）与位姿（归一化）。

    policy="dqn"        : 旧 DQN checkpoint 贪心（mask=action_masks）
    policy="pseudo_dqn" : action_masks 内均匀随机选位姿（不需要 DQN 权重，走合法 mask）
    """
    from env import policy_net as pn
    from env.pcb_env import PcbEnv
    from utils.kicad_utils import model_cache as mc
    from env import order_plan as op

    cache_root = _W["cache_dir"]
    model = mc.load_model(board, root=cache_root)
    refs = [f.ref for f in model.footprints]
    if len(set(refs)) != len(refs):
        raise ValueError("PcbModel 含重复 ref，env 的 BoardState 不可靠")
    if len(model.footprints) != _W["bd"].N:
        raise ValueError(f"model.N={len(model.footprints)} ≠ x.N={_W['bd'].N}")
    # x 节点顺序 = model.footprints 按 (ref, 原索引) 排序
    items = sorted(enumerate(model.footprints), key=lambda t: (t[1].ref, t[0]))
    ref_to_x: Dict[str, int] = {fp.ref: xi for xi, (_mi, fp) in enumerate(items)}

    agent = _get_agent() if policy != "pseudo_dqn" else None
    env = PcbEnv(board=board, boards=[board], cache_root=cache_root,
                 use_lookahead=False, verify=False, with_contrib=False,
                 resample_dead_start=False)
    obs, info = env.reset(options={"board": board})
    bd: BoardData = _W["bd"]
    poses: List[Tuple[float, float, int]] = []
    order_refs: List[str] = list(env.order)
    terminated = False
    rng_pseudo = np.random.default_rng(_seed_of(_W.get("seed", 0), "pseudo_mask", board))
    while True:
        mask = env.action_masks()
        if not mask.any():
            break
        old_idx = int(env.state.index)
        if policy == "pseudo_dqn":
            flat = np.flatnonzero(mask.ravel())
            a_flat = int(flat[int(rng_pseudo.integers(0, len(flat)))])
            action = tuple(int(v) for v in np.unravel_index(a_flat, mask.shape))
        else:
            action = pn.masked_argmax(agent.q_values(obs)[0], mask)
        obs, _r, term, trunc, info = env.step(action)
        ref = env.state.order[old_idx]
        x, y, rot = env.state.poses[ref]
        poses.append((float(x), float(y), int(rot)))
        if term or trunc:
            terminated = True
            break
    if len(order_refs) != bd.N:
        raise ValueError(f"env.order 长度 {len(order_refs)} ≠ x.N {bd.N}")
    stop_reason = "all_placed" if len(poses) >= bd.N else (
        f"deadlock_{info.get('deadlock_kind')}" if info.get("deadlock_kind") else "stopped_early")
    return {"order_comp": np.asarray([ref_to_x[r] for r in order_refs], dtype=np.int32),
            "poses_mm": poses, "stop_reason": stop_reason,
            "order_comp_ref": ref_to_x}


def _process_one(path: str, args_dict: Dict[str, Any]) -> Dict[str, Any]:
    board = os.path.basename(path)[:-4]
    bd = BoardData(path)
    _W["bd"] = bd
    mode = args_dict["mode"]
    cache_dir = args_dict["cache_dir"]
    has_cache = bool(cache_dir) and os.path.isfile(os.path.join(cache_dir, f"{board}.pkl"))
    want_pseudo = mode == "pseudo_dqn"
    want_dqn = want_pseudo or mode == "dqn" or (mode == "auto" and has_cache)
    error = None
    order = None
    neg_poses: List[Tuple[float, float, int, int]] = []
    source = "random"
    dqn_len = 0
    stop_reason = ""
    used_dqn = False
    valid_steps = None
    if want_dqn:
        try:
            d = _dqn_trajectory(board, path, policy=("pseudo_dqn" if want_pseudo else "dqn"))
            order = d["order_comp"]
            poses_mm = d["poses_mm"]
            if want_pseudo:
                # 伪 DQN：只保留 PcbEnv 合法 mask 内实际放下的前缀；mask 空即停
                for t, (mx, my, mrot) in enumerate(poses_mm):
                    xn = (mx - bd.x0) / bd.L
                    yn = (my - bd.y0) / bd.H
                    neg_poses.append((xn, yn, int(mrot), STEP_MASK_RANDOM))
                dqn_len = len(neg_poses)
                valid_steps = int(dqn_len)
                source = "pseudo_dqn_mask"
                stop_reason = d["stop_reason"]
                used_dqn = False
                # 对齐 N 行数组：unused 尾步填 pad 标记（下游只读前 valid_steps）
                while len(neg_poses) < bd.N:
                    neg_poses.append((0.0, 0.0, 0, STEP_PAD))
            else:
                rng = np.random.default_rng(_seed_of(args_dict["seed"], "fill", board))
                rec = PlacementRecorder(bd, rng)
                # 先按 DQN 顺序把已放步写入（并用其位姿占位）
                for t, (mx, my, mrot) in enumerate(poses_mm):
                    c = int(order[t])
                    xn = (mx - bd.x0) / bd.L
                    yn = (my - bd.y0) / bd.H
                    neg_poses.append((xn, yn, int(mrot), STEP_DQN))
                    rec.place(c, int(mrot), xn, yn)
                dqn_len = len(neg_poses)
                # 剩余进度用随机合法放置补齐
                for t in range(dqn_len, bd.N):
                    c = int(order[t])
                    xn, yn, rot, src = rec.sample_pose(c)
                    neg_poses.append((xn, yn, int(rot), src))
                    rec.place(c, int(rot), xn, yn)
                source = "dqn"
                stop_reason = d["stop_reason"]
                used_dqn = True
                valid_steps = int(bd.N)
        except Exception as e:  # DQN 失败 ⇒ 记录并退回随机
            error = f"{type(e).__name__}: {e}"
            if mode in ("dqn", "pseudo_dqn"):
                raise
            order = None
            neg_poses = []
            dqn_len = 0
            source = "random_after_dqn_error"

    if order is None:
        rng = np.random.default_rng(_seed_of(args_dict["seed"], "random", board))
        order = bd.fallback_order()
        rec = PlacementRecorder(bd, rng)
        for t in range(bd.N):
            c = int(order[t])
            xn, yn, rot, src = rec.sample_pose(c)
            neg_poses.append((xn, yn, int(rot), src))
            rec.place(c, int(rot), xn, yn)
        dqn_len = 0
        stop_reason = stop_reason or "random_only"
        valid_steps = int(bd.N)

    if valid_steps is None:
        valid_steps = int(bd.N)
    order_arr = np.asarray(order, dtype=np.int32)
    assert len(order_arr) == bd.N
    dqn_arr = np.asarray([[p[0], p[1], p[2]] for p in neg_poses], dtype=np.float32).reshape(bd.N, 3)
    rot_arr = np.asarray([p[2] for p in neg_poses], dtype=np.int8)
    step_src = np.asarray([p[3] for p in neg_poses], dtype=np.uint8)
    counts = {STEP_SOURCE_NAMES[k]: int((step_src == k).sum()) for k in STEP_SOURCE_NAMES}
    return {
        "board": board,
        "n": int(bd.N),
        "order": order_arr,
        "neg_x": dqn_arr[:, 0],
        "neg_y": dqn_arr[:, 1],
        "neg_rot": rot_arr,
        "step_source": step_src,
        "meta": {
            "board": board, "n": int(bd.N), "source": source,
            "used_dqn": bool(used_dqn), "dqn_len": int(dqn_len),
            "valid_steps": int(valid_steps),
            "stop_reason": stop_reason, "step_counts": counts,
            "error": error,
        },
    }


def _init_worker(args_dict: Dict[str, Any]) -> None:
    _W.clear()
    _W.update({"ckpt": args_dict["ckpt"], "cache_dir": args_dict["cache_dir"],
               "seed": args_dict.get("seed", 0), "agent": None, "bd": None})
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="预生成下游动态样本的轨迹动作（专家顺序 + 负轨迹位姿）")
    ap.add_argument("--x-dir", default=os.path.join("result", "x_all"))
    ap.add_argument("--split-file", default=os.path.join("result", "splits_full.json"))
    ap.add_argument("--out", default=os.path.join("result", "trajectories_full"))
    ap.add_argument("--cache-dir", default=None, help="PcbModel 缓存目录（有则 auto 模式用 DQN）")
    ap.add_argument("--ckpt", default=os.path.join("output", "best.pt"))
    ap.add_argument("--mode", choices=["auto", "dqn", "random", "pseudo_dqn"], default="auto",
                    help="pseudo_dqn=不用权重，PcbEnv 合法 mask 内随机选位姿（需要 --cache-dir）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--boards", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    x_dir = os.path.abspath(args.x_dir)
    boards_dir = os.path.join(x_dir, "boards")
    if not os.path.isdir(boards_dir):
        print(f"x boards 目录不存在：{boards_dir}")
        return 2
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    files = {f[:-4]: os.path.join(boards_dir, f)
             for f in sorted(os.listdir(boards_dir)) if f.endswith(".npz")}
    split_groups: Dict[str, str] = {}
    split_missing = {"train": 0, "val": 0, "test": 0}
    if args.split_file and os.path.isfile(args.split_file):
        with open(args.split_file, encoding="utf-8") as fh:
            sd = json.load(fh)
        groups = sd.get("groups", sd)
        for g in ("train", "val", "test"):
            for b in groups.get(g, []):
                split_groups[b] = g
                if b not in files:
                    split_missing[g] += 1
    if args.boards:
        selected = [b for b in args.boards if b in files]
        missing = [b for b in args.boards if b not in files]
        if missing:
            print(f"以下板不在 x 目录：{missing[:5]}")
            return 2
    else:
        selected = sorted(split_groups.keys() & files.keys()) if split_groups else sorted(files.keys())
    if args.limit:
        selected = selected[: args.limit]
    if not selected:
        print("没有可处理的板")
        return 2

    cache_dir = os.path.abspath(args.cache_dir) if args.cache_dir else None
    ckpt = os.path.abspath(args.ckpt)
    fp = {"policy": args.mode, "seed": args.seed, "cache_dir": cache_dir}
    if cache_dir and os.path.isfile(ckpt) and args.mode != "random":
        blob_meta = {}
        try:
            import torch
            blob = torch.load(ckpt, map_location="cpu", weights_only=False)
            blob_meta = {"episode": blob.get("episode"), "eval": blob.get("eval"),
                         "config": blob.get("config")}
        except Exception as e:
            blob_meta = {"load_error": str(e)}
        fp.update({"ckpt": ckpt, "ckpt_sha256": _sha256(ckpt),
                   "ckpt_bytes": os.path.getsize(ckpt), "ckpt_meta": blob_meta})
    print(f"x={x_dir}｜板 {len(selected)}｜mode={args.mode}｜cache={cache_dir}｜out={out}｜workers={args.workers}")
    t0 = time.perf_counter()
    args_dict = {"mode": args.mode, "cache_dir": cache_dir, "ckpt": ckpt, "seed": args.seed}

    results: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    if args.workers <= 1:
        _init_worker(args_dict)
        for i, b in enumerate(selected, 1):
            try:
                r = _process_one(files[b], args_dict)
                results[b] = r
                print(f"[{i}/{len(selected)}] {b[:54]:54s} {r['meta']['source']} dqn_len={r['meta']['dqn_len']}")
            except Exception:
                errors.append({"board": b, "error": traceback.format_exc()})
                print(f"[{i}/{len(selected)}] {b}: ERROR")
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(args_dict,)) as ex:
            futs = {ex.submit(_process_one, files[b], args_dict): b for b in selected}
            for i, fut in enumerate(as_completed(futs), 1):
                b = futs[fut]
                try:
                    r = fut.result()
                    results[b] = r
                    print(f"[{i}/{len(selected)}] {b[:54]:54s} {r['meta']['source']} dqn_len={r['meta']['dqn_len']}")
                except Exception:
                    errors.append({"board": b, "error": traceback.format_exc()})
                    print(f"[{i}/{len(selected)}] {b}: ERROR")

    # ---- 按板名排序写盘 ----
    names = sorted(results.keys())
    order_ptr = [0]
    dqn_ptr = [0]
    order_flat, comp_flat, nx_flat, ny_flat, rot_flat, src_flat = [], [], [], [], [], []
    idx_boards = []
    for b in names:
        r = results[b]
        n = r["n"]
        order_flat.append(r["order"])
        comp_flat.append(r["order"])
        nx_flat.append(r["neg_x"])
        ny_flat.append(r["neg_y"])
        rot_flat.append(r["neg_rot"])
        src_flat.append(r["step_source"])
        order_ptr.append(order_ptr[-1] + n)
        dqn_ptr.append(dqn_ptr[-1] + n)
        m = dict(r["meta"])
        m["group"] = split_groups.get(b)
        idx_boards.append(m)

    def cat(arrs, dtype):
        return np.concatenate(arrs).astype(dtype) if arrs else np.zeros((0,), dtype=dtype)

    np.savez_compressed(
        os.path.join(out, "expert_orders.npz"),
        ptr=np.asarray(order_ptr, dtype=np.int64),
        comp=cat(order_flat, np.int32),
    )
    np.savez_compressed(
        os.path.join(out, "dqn_actions.npz"),
        ptr=np.asarray(dqn_ptr, dtype=np.int64),
        comp=cat(comp_flat, np.int32),
        x=cat(nx_flat, np.float32),
        y=cat(ny_flat, np.float32),
        rot=cat(rot_flat, np.int8),
        step_source=cat(src_flat, np.uint8),
    )
    mode_counts: Dict[str, int] = {}
    for m in idx_boards:
        mode_counts[m["source"]] = mode_counts.get(m["source"], 0) + 1
    index = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "x_dir": x_dir,
        "split_file": os.path.abspath(args.split_file) if args.split_file else None,
        "split_missing": split_missing,
        "mode": args.mode,
        "seed": args.seed,
        "n_boards": len(idx_boards),
        "n_errors": len(errors),
        "board_order": names,
        "boards": idx_boards,
        "errors": errors,
        "mode_counts": mode_counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    fp.update({
        "cache_dir": cache_dir,
        "boards_processed": len(idx_boards),
        "mode_counts": mode_counts,
        "step_source_names": STEP_SOURCE_NAMES,
        "generated_at": index["generated_at"],
        "elapsed_s": index["elapsed_s"],
    })
    with open(os.path.join(out, "dqn_fingerprint.json"), "w", encoding="utf-8") as fh:
        json.dump(fp, fh, ensure_ascii=False, indent=2)
    print(f"完成 {len(idx_boards)} 块，错误 {len(errors)}；mode_counts={mode_counts}；"
          f"耗时 {index['elapsed_s']}s")
    return 0 if len(idx_boards) == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
