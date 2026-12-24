# -*- coding: utf-8 -*-
"""下游动态样本（expert-consistent 二分类）纯函数 / 采样器的单测（不依赖 KiCad）。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_downstream as td  # noqa: E402


# ===================== 合成板（raw x schema 最小合法样例） =====================


def _make_board_npz(path, name, n=4, neg_shift_first=0.0):
    L, H = 100.0, 50.0
    bbox = [0.0, 0.0, L, H]
    poses = [(10.0 + 20.0 * i, 10.0) for i in range(n)]
    ns = np.zeros((n, 9), dtype=np.float32)
    for i, (x, y) in enumerate(poses):
        ns[i, 0] = 1.0
        ns[i, 1] = x / L
        ns[i, 2] = y / H
        ns[i, 3] = 1.0  # rot=0
        ns[i, 7] = 1.0  # layer=0
    xs = [p[0] for p in poses]
    net_arr = np.asarray([[float(n), (max(xs) - min(xs)) / L, 0.0]], dtype=np.float32)
    arrays = {
        "board": np.asarray([L, H], dtype=np.float32),
        "component_id": np.arange(n, dtype=np.int32),
        "node_type_id": np.zeros((n,), dtype=np.int16),
        "node_w_mm": np.full((n,), 0.02 * L, dtype=np.float32),
        "node_h_mm": np.full((n,), 0.04 * H, dtype=np.float32),
        "node_is_movable": np.ones((n,), dtype=np.bool_),
        "node_state": ns,
        "component_pad_ptr": np.arange(n + 1, dtype=np.int32),
        "component_pad_ids": np.arange(n, dtype=np.int32),
        "pad_com_id": np.arange(n, dtype=np.int32),
        "pad_net_id": np.zeros((n,), dtype=np.int32),
        "pad_x": np.zeros((n,), dtype=np.float32),
        "pad_y": np.zeros((n,), dtype=np.float32),
        "pad_w": np.full((n,), 2.0, dtype=np.float32),
        "pad_h": np.full((n,), 2.0, dtype=np.float32),
        "pad_layer_relation": np.zeros((n,), dtype=np.int8),
        "net_array": net_arr,
        "G_net_ptr": np.asarray([0, n], dtype=np.int32),
        "G_component_ids": np.arange(n, dtype=np.int32),
        "spatial_fine": np.zeros((3, 200, 200), dtype=np.float16),
        "spatial_coarse": np.zeros((1, 20, 20), dtype=np.float16),
        "meta": np.asarray(json.dumps({
            "board": name, "n_components": n, "n_pads": n, "n_signal_nets": 1,
            "board_bbox": bbox, "density_max": 1.0}, ensure_ascii=False)),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    nx = np.asarray([x / L for x, _ in poses], dtype=np.float32)
    ny = np.asarray([y / H for _, y in poses], dtype=np.float32)
    nx[0] = nx[0] + neg_shift_first
    return nx, ny, np.zeros((n,), dtype=np.int8)


def _make_traj_dir(tmp_path, board_xy, orders=None):
    x_dir = tmp_path / "x"
    traj_dir = tmp_path / "traj"
    os.makedirs(traj_dir, exist_ok=True)
    names = sorted(board_xy.keys())
    order_list = []
    negx, negy, negrot = [], [], []
    boards_meta = []
    for name in names:
        nx, ny, nrot = board_xy[name]
        n = len(nx)
        _make_board_npz(str(x_dir / "boards" / f"{name}.npz"), name, n=n,
                        neg_shift_first=0.0)
        # 用传入的 neg 位姿覆盖 dqn_actions（按放置步顺序写入）
        o = np.asarray((orders or {}).get(name, np.arange(n)), dtype=np.int32)
        assert len(o) == n
        order_list.append(o)
        negx.append(nx.astype(np.float32))
        negy.append(ny.astype(np.float32))
        negrot.append(nrot.astype(np.int8))
        boards_meta.append({"board": name, "n": n, "source": "synthetic",
                            "dqn_len": 0, "stop_reason": "synthetic",
                            "step_counts": {"dqn": 0, "random_legal": n, "random_relaxed": 0},
                            "error": None, "group": "train"})
    ptr = [0]
    comp = []
    for o in order_list:
        comp.append(o)
        ptr.append(ptr[-1] + len(o))
    np.savez_compressed(traj_dir / "expert_orders.npz",
                        ptr=np.asarray(ptr, dtype=np.int64),
                        comp=np.concatenate(comp).astype(np.int32))
    np.savez_compressed(traj_dir / "dqn_actions.npz",
                        ptr=np.asarray(ptr, dtype=np.int64),
                        comp=np.concatenate(comp).astype(np.int32),
                        x=np.concatenate(negx).astype(np.float32),
                        y=np.concatenate(negy).astype(np.float32),
                        rot=np.concatenate(negrot).astype(np.int8),
                        step_source=np.zeros((ptr[-1],), dtype=np.uint8))
    with open(traj_dir / "index.json", "w", encoding="utf-8") as fh:
        json.dump({"board_order": names, "boards": boards_meta}, fh, ensure_ascii=False)
    return str(x_dir), str(traj_dir)


# ===================== 指标 / 栅格 =====================


def test_roc_auc_ap_known():
    y = np.asarray([1, 1, 0, 0])
    assert td.roc_auc_ap(y, np.asarray([0.9, 0.8, 0.2, 0.1])) == (1.0, 1.0)
    auc, _ = td.roc_auc_ap(y, np.asarray([0.1, 0.2, 0.8, 0.9]))
    assert auc == 0.0
    a, p = td.roc_auc_ap(np.asarray([1, 0, 0]), np.asarray([0.2, 0.2, 0.1]))
    assert np.isfinite(a) and p == pytest.approx(1.0)


def test_raster_and_gauss_shapes():
    bbox = (0.0, 0.0, 100.0, 50.0)
    img = td._raster_boxes(np.asarray([10.0]), np.asarray([10.0]),
                           np.asarray([20.0]), np.asarray([20.0]), bbox)
    assert img.shape == (200, 200)
    # 10%×20% 的矩形：cell 数 ≈ 20×40
    assert 700 <= int(img.sum()) <= 900
    cnt = td._raster_boxes_count(np.asarray([10.0, 10.0]), np.asarray([10.0, 10.0]),
                                 np.asarray([20.0, 20.0]), np.asarray([20.0, 20.0]), bbox)
    assert cnt.max() == 2.0
    g = td._gauss_fast(np.asarray([50.0]), np.asarray([25.0]), bbox)
    assert g.shape == (200, 200) and g.max() > 0 and np.isfinite(g).all()


# ===================== 状态重建 / 标签 =====================


def test_rebuild_full_matches_expert_and_labels(tmp_path):
    x_dir, _ = _make_traj_dir(tmp_path, {"b0": (
        np.asarray([0.1, 0.3, 0.5, 0.7], dtype=np.float32),
        np.full((4,), 0.2, dtype=np.float32), np.zeros((4,), dtype=np.int8))})
    bd = td.BoardData(os.path.join(x_dir, "boards", "b0.npz"), "b0")
    ws = object.__new__(td.WorkerState)   # 只用纯几何方法，不触发轨迹/模型加载
    order = np.arange(bd.N)
    st = ws.rebuild(bd, order, bd.expert_xy[order, 0], bd.expert_xy[order, 1],
                    bd.expert_rot[order])
    # 全部已放 + 专家位姿：与原始 expert 字段一致（round 到 float32）
    assert np.allclose(st["node_state"], bd.expert_ns, atol=1e-6)
    assert np.allclose(st["net_array"], bd.expert_net, atol=1e-5)
    assert st["spatial_fine"].shape == (3, 200, 200)
    assert st["spatial_coarse"].shape == (1, 20, 20)
    # 只放 1 件：is_placed 计数、net n_placed_pads 正确
    st1 = ws.rebuild(bd, order[:1], bd.expert_xy[:1, 0], bd.expert_xy[:1, 1],
                     bd.expert_rot[:1])
    assert int(st1["node_state"][:, 0].sum()) == 1
    assert st1["net_array"][0, 0] == 1.0
    assert st1["net_array"][0, 1] == 0.0 and st1["net_array"][0, 2] == 0.0

    nx = np.asarray([0.1, 0.3, 0.5, 0.7], dtype=np.float32)
    ny = np.full((4,), 0.2, dtype=np.float32)
    nr = np.zeros((4,), dtype=np.int64)
    assert td._neg_consistent(bd, order[:2], nx[:2], ny[:2], nr[:2])
    nx2 = nx.copy()
    nx2[1] += 0.05
    assert not td._neg_consistent(bd, order[:2], nx2[:2], ny[:2], nr[:2])
    assert td._neg_consistent(bd, order[:1], nx2[:1], ny[:2], nr[:1])


def test_padded_stack_masks():
    s1 = {
        "node_in": np.ones((2, 5), np.float32), "node_mask": np.ones((2,), bool),
        "node_placed": np.asarray([True, False]), "pad_in": np.ones((3, 10), np.float32),
        "pad_mask": np.ones((3,), bool), "pad_placed": np.asarray([True, False, False]),
        "net_in": np.ones((1, 9), np.float32), "net_mask": np.ones((1,), bool),
        "net_active": np.asarray([True]), "spatial_fine": np.zeros((3, 200, 200), np.float32),
        "spatial_coarse": np.zeros((1, 20, 20), np.float32), "board": np.ones((4,), np.float32),
        "progress": np.asarray([0.5], np.float32), "y": 1,
        "meta": {"board": "a", "k": 1, "y": 1, "progress": 0.5, "source": "expert",
                 "hash": 1, "idx": -1},
    }
    s2 = dict(s1)
    s2["node_in"] = np.ones((4, 5), np.float32)
    s2["node_mask"] = np.ones((4,), bool)
    s2["node_placed"] = np.asarray([True, True, False, False])
    s2["pad_in"] = np.ones((5, 10), np.float32)
    s2["pad_mask"] = np.ones((5,), bool)
    s2["pad_placed"] = np.asarray([True, True, False, False, False])
    s2["net_in"] = np.ones((2, 9), np.float32)
    s2["net_mask"] = np.ones((2,), bool)
    s2["net_active"] = np.asarray([True, False])
    s2["y"] = 0
    b = td._padded_stack([s1, s2])
    assert b["node_in"].shape == (2, 4, 5)
    assert b["node_mask"][0, 2:].sum() == 0
    assert b["pad_in"].shape == (2, 5, 10)
    assert b["net_in"].shape == (2, 2, 9)
    assert b["spatial_fine"].shape == (2, 3, 200, 200)
    assert b["node_placed"][0].sum() == 1 and b["node_placed"][1].sum() == 2
    assert float(b["progress"][0, 0]) == 0.5
    assert b["y"].tolist() == [1.0, 0.0]


# ===================== 固定 manifest / 动态采样 =====================


def test_eval_manifest_ambiguous_excluded(tmp_path):
    # board A：负轨迹第 0 件与专家完全一致 ⇒ k=1 的负样本是 expert-consistent，应被排除
    n = 4
    ex_x = np.asarray([0.1, 0.3, 0.5, 0.7], np.float32)
    ex_y = np.full((n,), 0.2, np.float32)
    nx_a = ex_x.copy()
    nx_a[1:] += 0.1
    ny_a = ex_y.copy()
    # board B：负轨迹全部偏离 ⇒ 无歧义
    nx_b = ex_x + 0.1
    ny_b = ex_y.copy()
    x_dir, traj_dir = _make_traj_dir(tmp_path, {
        "a": (nx_a, ny_a, np.zeros((n,), np.int8)),
        "b": (nx_b, ny_b, np.zeros((n,), np.int8)),
    })
    # 直接用 _make_traj_dir 生成的 x（其负位姿由入参决定）
    # 注意 _make_board_npz 的 expert 位姿固定为 (0.1,0.3,0.5,0.7)
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "sampling": "paired_prefix",
           "eval_seed": 7, "eval_per_side": 4}
    entries, amb = td.build_eval_manifest(["a", "b"], cfg)
    assert {a["board"] for a in amb if a["board"] == "a"} and not any(
        a["board"] == "b" for a in amb)
    for b in ("a", "b"):
        es = [e for e in entries if e["board"] == b]
        ys = [e["y"] for e in es]
        assert ys.count(1) == ys.count(0) >= 1
        # 正负同 k
        k_pos = sorted(e["k"] for e in es if e["y"] == 1)
        k_neg = sorted(e["k"] for e in es if e["y"] == 0)
        assert k_pos == k_neg
        assert all(1 <= k <= n for k in k_pos)
        if b == "a":
            assert 1 not in k_pos          # k=1 被排除（歧义）
        else:
            assert len(k_pos) == 4 and set(k_pos) == {1, 2, 3, 4}


def test_train_batches_paired_balanced(tmp_path):
    n = 4
    ex_x = np.asarray([0.1, 0.3, 0.5, 0.7], np.float32)
    ex_y = np.full((n,), 0.2, np.float32)
    nx = ex_x.copy()
    nx[1:] += 0.1
    x_dir, traj_dir = _make_traj_dir(tmp_path, {"a": (nx, ex_y, np.zeros((n,), np.int8))})
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "paired_prefix",
           "seed": 123, "eval_seed": 7, "workers": 0}
    td._WS = None
    td._WS_KEY = None
    ds = td.TrainBatches(["a"], cfg, epoch=1, boards_per_batch=8)
    batches = list(ds)
    metas = [m for b in batches for m in b["_meta"]]
    assert len(metas) == 2
    assert metas[0]["y"] == 1 and metas[1]["y"] == 0
    assert metas[0]["k"] == metas[1]["k"] >= 1
    assert metas[0]["progress"] == metas[1]["progress"]
    assert metas[0]["hash"] != metas[1]["hash"]
    assert "k=0" not in str(metas)


# ===================== 正负样本生成：步序对齐 / 随机剔除 / 进度配对 =====================


def _custom_order_traj(tmp_path, order=(2, 0, 3, 1), step_xy=None):
    """4 板、非恒等放置顺序；step_xy 是**放置步顺序**的 (x,y,rot) 列表。"""
    n = 4
    if step_xy is None:
        step_xy = [(0.90, 0.60, 0), (0.15, 0.60, 1), (0.85, 0.60, 2), (0.35, 0.12, 3)]
    xs = np.asarray([p[0] for p in step_xy], dtype=np.float32)
    ys = np.asarray([p[1] for p in step_xy], dtype=np.float32)
    rs = np.asarray([p[2] for p in step_xy], dtype=np.int8)
    return _make_traj_dir(tmp_path, {"a": (xs, ys, rs)}, orders={"a": np.asarray(order)})


def test_trajectory_actions_follow_comp_order_not_index(tmp_path):
    """回归：dqn_actions 按放置步顺序存储，消费端必须通过 comp 对齐到节点索引。"""
    order = np.asarray([2, 0, 3, 1], dtype=np.int64)
    xs_step = np.asarray([0.90, 0.15, 0.85, 0.35], dtype=np.float32)
    x_dir, traj_dir = _custom_order_traj(tmp_path, order=order)
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "matched_progress",
           "seed": 123, "eval_seed": 7, "workers": 0}
    td._WS = None
    td._WS_KEY = None
    ws = td._ensure_worker(cfg)
    comp_step, sx, sy, sr = ws.neg_step_poses("a")
    assert comp_step.tolist() == order.tolist()
    assert np.allclose(sx, xs_step)
    # 节点索引视角：comp0 的负位姿是第 1 步的 0.15；comp2 是第 0 步的 0.90
    xb, yb, rb = ws.neg_poses("a")
    exp_x = np.zeros(4, dtype=np.float32)
    exp_x[order] = xs_step
    assert np.allclose(xb, exp_x)
    assert xb[0] == pytest.approx(0.15) and xb[2] == pytest.approx(0.90)
    assert rb[2] == 0 and rb[0] == 1


def test_matched_progress_pos_and_neg_share_trajectory_prefix(tmp_path):
    """回归：正负同进度且同放置集合 S = 负轨迹前缀；正=专家位姿，负=负轨迹位姿。"""
    order = (2, 0, 3, 1)
    step_x = np.asarray([0.90, 0.15, 0.85, 0.35], dtype=np.float32)
    step_y = np.asarray([0.60, 0.60, 0.60, 0.12], dtype=np.float32)
    step_r = np.asarray([0, 1, 2, 3], dtype=np.int8)
    x_dir, traj_dir = _custom_order_traj(
        tmp_path, order=order,
        step_xy=[(step_x[t], step_y[t], int(step_r[t])) for t in range(4)])
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "matched_progress",
           "seed": 123, "eval_seed": 7, "workers": 0}
    td._WS = None
    td._WS_KEY = None
    ws = td._ensure_worker(cfg)
    bd = ws.load_board("a")
    comp_step, xs, ys, rs = ws.neg_step_poses("a")
    k_pos_cnt, k_neg_cnt = {}, {}
    for epoch in range(1, 9):
        batches = list(td.TrainBatches(["a"], cfg, epoch=epoch, boards_per_batch=8))
        for b in batches:
            metas = b["_meta"]
            assert [m["y"] for m in metas] == [1, 0]
            mp, mn = metas
            assert mp["k"] == mn["k"] and 1 <= mp["k"] <= 4
            assert mp["progress"] == pytest.approx(mn["progress"])
            assert mp["hash"] != mn["hash"]
            kp = mp["k"]
            k_pos_cnt[kp] = k_pos_cnt.get(kp, 0) + 1
            k_neg_cnt[kp] = k_neg_cnt.get(kp, 0) + 1
            ns = b["node_in"][:, :, 48:57].numpy()   # graph_branch none: [static48, ns9]
            placed = ns[:, :, 0] > 0.5
            pos_idx = np.where(placed[0])[0]
            neg_idx = np.where(placed[1])[0]
            # 关键修复：正负必须使用完全相同的放置集合 S = 轨迹前缀
            assert set(pos_idx.tolist()) == set(neg_idx.tolist()) == set(comp_step[:kp].tolist())
            # 负样本：轨迹前 k 步位姿
            for t in range(kp):
                c = int(comp_step[t])
                assert ns[1, c, 0] > 0.5
                assert ns[1, c, 1] == pytest.approx(float(xs[t]), abs=1e-6)
                assert ns[1, c, 2] == pytest.approx(float(ys[t]), abs=1e-6)
            # 正样本：同一 S 的专家位姿
            for c in pos_idx:
                assert ns[0, c, 0] > 0.5
                assert ns[0, c, 1] == pytest.approx(float(bd.expert_xy[c, 0]), abs=1e-6)
                assert ns[0, c, 2] == pytest.approx(float(bd.expert_xy[c, 1]), abs=1e-6)
    assert k_pos_cnt == k_neg_cnt and len(k_pos_cnt) >= 2


def test_matched_progress_manifest_ambiguous_prefix_excluded(tmp_path):
    """回归：k=1 负前缀第 0 步恰好等于 comp2 的专家位姿 -> 该 k 必须判歧义排除。"""
    order = np.asarray([2, 0, 3, 1], dtype=np.int64)
    # comp2 专家位姿 = (0.5, 0.2, rot0)；step0 完全相同
    step_xy = [(0.50, 0.20, 0), (0.15, 0.60, 1), (0.85, 0.60, 2), (0.35, 0.12, 3)]
    x_dir, traj_dir = _custom_order_traj(tmp_path, order=order, step_xy=step_xy)
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "sampling": "matched_progress",
           "eval_seed": 7, "eval_per_side": 4}
    entries, amb = td.build_eval_manifest(["a"], cfg)
    assert any(a["board"] == "a" and a["k"] == 1 for a in amb)
    ks_pos = sorted(e["k"] for e in entries if e["y"] == 1)
    ks_neg = sorted(e["k"] for e in entries if e["y"] == 0)
    assert ks_pos == ks_neg == [2, 3, 4]
    assert all(e["board"] == "a" for e in entries)


def test_matched_progress_eval_batches_same_prefix_pos_neg(tmp_path):
    """EvalBatches 在 matched_progress 下：正负同 S = 前缀 k 步；正=专家位姿，负=负轨迹位姿。"""
    order = np.asarray([2, 0, 3, 1], dtype=np.int64)
    step_xy = [(0.90, 0.60, 0), (0.15, 0.60, 1), (0.85, 0.60, 2), (0.35, 0.12, 3)]
    x_dir, traj_dir = _custom_order_traj(tmp_path, order=order, step_xy=step_xy)
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "matched_progress",
           "seed": 123, "eval_seed": 7, "workers": 0, "raw_n_slots": 1024,
           "raw_m_slots": 4096, "raw_k_slots": 512}
    td._WS = None
    td._WS_KEY = None
    manifest = [
        {"idx": 0, "board": "a", "k": 3, "y": 1, "source": "expert", "progress": 0.75},
        {"idx": 1, "board": "a", "k": 3, "y": 0, "source": "negative", "progress": 0.75},
    ]
    ws = td._ensure_worker(cfg)
    bd = ws.load_board("a")
    comp_step, xs, ys, rs = ws.neg_step_poses("a")
    pos_exp = td._eval_placed(bd, ws.order("a"), manifest[0], cfg)
    assert np.array_equal(pos_exp, comp_step[:3])
    batches = list(td.EvalBatches(manifest, cfg, batch_size=2))
    assert len(batches) == 1
    b = batches[0]
    ns = b["node_in"][:, :, 48:57].numpy()
    placed = ns[:, :, 0] > 0.5
    pos_idx = np.where(placed[0])[0]
    neg_idx = np.where(placed[1])[0]
    assert set(pos_idx.tolist()) == set(neg_idx.tolist()) == set(comp_step[:3].tolist())
    # 正=专家位姿；负=负轨迹前缀位姿
    for c in pos_idx:
        assert ns[0, c, 1] == pytest.approx(float(bd.expert_xy[c, 0]), abs=1e-6)
        assert ns[0, c, 2] == pytest.approx(float(bd.expert_xy[c, 1]), abs=1e-6)
    for t in range(3):
        c = int(comp_step[t])
        assert ns[1, c, 1] == pytest.approx(float(xs[t]), abs=1e-6)
        assert ns[1, c, 2] == pytest.approx(float(ys[t]), abs=1e-6)


def test_valid_steps_clamps_sampling_manifest_and_pad_tail(tmp_path):
    """伪 DQN：下游 k 只在 1..valid_steps 采样；manifest / EvalBatches 不使用 pad 尾步。"""
    order = np.asarray([2, 0, 3, 1], dtype=np.int64)
    step_xy = [(0.90, 0.60, 0), (0.15, 0.60, 1), (0.85, 0.60, 2), (0.35, 0.12, 3)]
    x_dir, traj_dir = _custom_order_traj(tmp_path, order=order, step_xy=step_xy)
    idx_path = os.path.join(traj_dir, "index.json")
    with open(idx_path, encoding="utf-8") as fh:
        idx = json.load(fh)
    idx["boards"][0]["valid_steps"] = 2
    with open(idx_path, "w", encoding="utf-8") as fh:
        json.dump(idx, fh, ensure_ascii=False)
    # 尾步写 pad 标记（与 build_downstream_trajectories pseudo_dqn 一致）
    act_path = os.path.join(traj_dir, "dqn_actions.npz")
    with np.load(act_path, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["x"][2:] = 0.0
    arrs["y"][2:] = 0.0
    arrs["rot"][2:] = 0
    arrs["step_source"][:2] = 3
    arrs["step_source"][2:] = 255
    np.savez_compressed(act_path, **arrs)
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "matched_progress",
           "seed": 123, "eval_seed": 7, "eval_per_side": 4, "workers": 0,
           "raw_n_slots": 1024, "raw_m_slots": 4096, "raw_k_slots": 512}
    td._WS = None
    td._WS_KEY = None
    ws = td._ensure_worker(cfg)
    assert ws.valid_steps("a") == 2
    comp_step, xs, ys, _rs = ws.neg_step_poses("a")
    seen_ks = set()
    for epoch in range(1, 13):
        for b in td.TrainBatches(["a"], cfg, epoch=epoch, boards_per_batch=8):
            metas = b["_meta"]
            assert [m["y"] for m in metas] == [1, 0]
            mp, mn = metas
            assert mp["k"] == mn["k"] and 1 <= mp["k"] <= 2
            seen_ks.add(mp["k"])
            ns = b["node_in"][:, :, 48:57].numpy()
            pos_idx = np.where(ns[0, :, 0] > 0.5)[0]
            neg_idx = np.where(ns[1, :, 0] > 0.5)[0]
            assert set(pos_idx.tolist()) == set(neg_idx.tolist()) == set(comp_step[:mp["k"]].tolist())
            for t in range(mp["k"]):
                c = int(comp_step[t])
                assert ns[1, c, 1] == pytest.approx(float(xs[t]), abs=1e-6)
                assert ns[1, c, 2] == pytest.approx(float(ys[t]), abs=1e-6)
    assert seen_ks <= {1, 2}
    entries, _amb = td.build_eval_manifest(["a"], cfg)
    ks = sorted({e["k"] for e in entries})
    assert ks == [1, 2] and all(e["k"] <= 2 for e in entries)
    tb = list(td.EvalBatches(entries[:2], cfg, batch_size=2))
    assert len(tb) == 1
    bad = [dict(entries[0], k=3), dict(entries[1], k=3)]
    with pytest.raises(ValueError, match="valid_steps"):
        list(td.EvalBatches(bad, cfg, batch_size=2))


def test_rebuild_subset_excludes_removed_dynamic_parts(tmp_path):
    """局部状态（placed=[0,2]）：未放置元的 node_state/动态 pad/net 接口不参与当前布局。"""
    x_dir, _ = _make_traj_dir(tmp_path, {"a": (
        np.asarray([0.1, 0.3, 0.5, 0.7], np.float32),
        np.full((4,), 0.2, np.float32), np.zeros((4,), np.int8))})
    bd = td.BoardData(os.path.join(x_dir, "boards", "a.npz"), "a")
    ws = object.__new__(td.WorkerState)
    placed = np.asarray([0, 2], dtype=np.int64)
    st = ws.rebuild(bd, placed, bd.expert_xy[placed, 0], bd.expert_xy[placed, 1],
                    bd.expert_rot[placed])
    ns = st["node_state"]
    assert int(ns[:, 0].sum()) == 2
    assert np.all(ns[[1, 3], :] == 0)               # 被剔除元件 node_state 清零
    assert st["pp"].tolist() == [True, False, True, False]   # 其 pad 不处于 placed
    assert st["net_array"][0, 0] == 2.0             # 动态 net 只统计保留元件的 pad，而非全板 4
    # 保留元件的 pad 全局坐标正常，被剔除元件的 pad 不进入 spatial occupied
    assert st["spatial_fine"][0].sum() > 0
    one_only = ws.rebuild(bd, np.asarray([0], dtype=np.int64), bd.expert_xy[:1, 0],
                          bd.expert_xy[:1, 1], bd.expert_rot[:1])
    assert one_only["spatial_fine"][0].sum() < st["spatial_fine"][0].sum()
    assert one_only["net_array"][0, 0] == 1.0


def test_boarddata_v2_intrinsic_mm_component_id_and_board_norm(tmp_path):
    """schema v2：component_id 显式稠密；node_w_mm 固有 mm，板归一化仅在使用时除 L/H。"""
    x_dir, _ = _make_traj_dir(tmp_path, {"a": (
        np.asarray([0.1, 0.3, 0.5, 0.7], np.float32),
        np.full((4,), 0.2, np.float32), np.zeros((4,), np.int8))})
    p = os.path.join(x_dir, "boards", "a.npz")
    bd = td.BoardData(p, "a")
    assert bd.component_id.tolist() == [0, 1, 2, 3]
    assert bd.node_w_mm.tolist() == pytest.approx([2.0] * 4)
    assert bd.node_h_mm.tolist() == pytest.approx([2.0] * 4)
    assert np.allclose(bd.node_w, 2.0 / 100.0)
    assert np.allclose(bd.node_h, 2.0 / 50.0)
    # 同一份固有 mm，板尺寸换成 200×100：mm 不变，归一化尺寸减半
    with np.load(p, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    meta = json.loads(str(raw["meta"]))
    meta["board_bbox"] = [0.0, 0.0, 200.0, 100.0]
    raw["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    raw["board"] = np.asarray([200.0, 100.0], dtype=np.float32)
    p2 = tmp_path / "a_big.npz"
    np.savez_compressed(p2, **raw)
    bd2 = td.BoardData(str(p2), "a_big")
    assert np.allclose(bd2.node_w_mm, bd.node_w_mm)
    assert np.allclose(bd2.node_h_mm, bd.node_h_mm)
    assert np.allclose(bd2.node_w, bd.node_w / 2.0)
    assert np.allclose(bd2.node_h, bd.node_h / 2.0)


def test_field_features_no_expert_net_leak_and_pad_mask(tmp_path):
    """新 field 特征：不读 expert_net；未放置元件的 pad 被 pad_mask 剔除。"""
    x_dir, _ = _make_traj_dir(tmp_path, {"a": (
        np.asarray([0.1, 0.3, 0.5, 0.7], np.float32),
        np.full((4,), 0.2, np.float32), np.zeros((4,), np.int8))})
    p1 = os.path.join(x_dir, "boards", "a.npz")
    with np.load(p1, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    mod = dict(raw)
    mod["net_array"] = raw["net_array"].copy()
    mod["net_array"][:, 1:] = 99.0        # 专家 net bbox 大幅改变（应被忽略）
    p2 = tmp_path / "a_netchanged.npz"
    np.savez_compressed(p2, **mod)
    bd1 = td.BoardData(p1, "a")
    bd2 = td.BoardData(str(p2), "a2")
    assert np.allclose(bd1.net_static2, bd2.net_static2)
    assert np.allclose(bd1.net_static3, bd2.net_static3)
    assert np.allclose(bd1.net_static4, bd2.net_static4)
    ws = object.__new__(td.WorkerState)
    ws.backbone = "field"
    ws.g_encoder = "baseline"
    placed = np.asarray([0, 2], dtype=np.int64)
    outs = []
    for bd in (bd1, bd2):
        st = ws.rebuild(bd, placed, bd.expert_xy[placed, 0], bd.expert_xy[placed, 1],
                        bd.expert_rot[placed])
        fs = ws._build_field_sample(bd, st, {"board": bd.name}, 123, 1)
        assert fs["node_state"].shape == (4, 9)
        assert fs["pad_feat"].shape == (4, 10)
        assert fs["pad_mask"].tolist() == [True, False, True, False]
        assert fs["net_feat"].shape == (1, 7)
        assert fs["g"].shape == (4, 1)
        outs.append(fs)
    for k in ("node_state", "pad_feat", "pad_mask", "net_feat", "g", "spatial_fine"):
        assert np.allclose(outs[0][k], outs[1][k])


def _raw_sample(n, m, k, y):
    return {
        "raw_board": np.asarray([100.0, 50.0], dtype=np.float32),
        "raw_node_type": np.zeros((n,), dtype=np.float32),
        "raw_node_w": np.full((n,), 0.02, dtype=np.float32),
        "raw_node_h": np.full((n,), 0.04, dtype=np.float32),
        "raw_node_movable": np.ones((n,), dtype=np.float32),
        "raw_node_state": np.zeros((n, 9), dtype=np.float32),
        "raw_comp_ptr": np.arange(n + 1, dtype=np.float32),
        "raw_comp_ids": np.arange(m, dtype=np.float32),
        "raw_pad_com": np.zeros((m,), dtype=np.float32),
        "raw_pad_net": np.zeros((m,), dtype=np.float32),
        "raw_pad_x": np.zeros((m,), dtype=np.float32),
        "raw_pad_y": np.zeros((m,), dtype=np.float32),
        "raw_pad_w": np.ones((m,), dtype=np.float32),
        "raw_pad_h": np.ones((m,), dtype=np.float32),
        "raw_pad_lr": np.zeros((m,), dtype=np.float32),
        "raw_net_array": np.zeros((k, 3), dtype=np.float32),
        "raw_G": np.zeros((n, k), dtype=np.float32),
        "raw_spatial_fine": np.zeros((3, td.GRID, td.GRID), dtype=np.float32),
        "raw_spatial_coarse": np.zeros((1, td.COARSE, td.COARSE), dtype=np.float32),
        "y": int(y), "state_hash": int(n), "meta": {"board": f"b{n}", "k": n, "y": int(y),
                                                    "progress": 0.5, "source": "expert",
                                                    "hash": n, "idx": 0},
    }


def test_raw_x_backbone_stack_and_linear():
    s1 = _raw_sample(3, 3, 2, 1)
    s2 = _raw_sample(1, 1, 0, 0)
    samples = [s1, s2]
    cfg = {"backbone": "raw_x"}
    b = td._stack_samples(samples, cfg)
    assert b["raw_node_mask"][0].sum() == 3 and b["raw_node_mask"][1].sum() == 1
    assert b["raw_pad_mask"][0].sum() == 3 and b["raw_pad_mask"][1].sum() == 1
    assert b["raw_G"].shape == (2, 3, 2)
    model = td.RawXLinear(n_slots=4, m_slots=4, k_slots=2)
    out = model(b)
    assert out.shape == (2,) and torch.isfinite(out).all()
    # pad 槽位不应影响输出：把第二个样本 pad 区的垃圾值填上，输出不变
    b2 = td._stack_samples([_raw_sample(3, 3, 2, 1), _raw_sample(1, 1, 0, 0)], cfg)
    b2["raw_pad_com"][1, 1] = 999.0
    b2["raw_node_type"][1, 1] = 999.0
    out2 = model(b2)
    assert torch.allclose(out, out2, atol=1e-4)


def test_graph_branches_forward_shapes(tmp_path):
    # 仅验证无 G 分支时 node_dim=57；forward 能跑通（用合成板）
    n = 4
    ex_x = np.asarray([0.1, 0.3, 0.5, 0.7], np.float32)
    ex_y = np.full((n,), 0.2, np.float32)
    nx = ex_x + 0.1
    x_dir, traj_dir = _make_traj_dir(tmp_path, {"a": (nx, ex_y, np.zeros((n,), np.int8))})
    cfg = {"x_dir": x_dir, "traj_dir": traj_dir, "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "sampling": "paired_prefix",
           "seed": 123, "eval_seed": 7, "workers": 0}
    td._WS = None
    td._WS_KEY = None
    ws = td._ensure_worker(cfg)
    bd = ws.load_board("a")
    order = ws.order("a")
    s_pos = ws.build_features(bd, order[:2], bd.expert_xy[:2, 0], bd.expert_xy[:2, 1],
                              bd.expert_rot[:2], 1, "expert")
    s_neg = ws.build_features(bd, order[:2], nx[:2], bd.expert_xy[:2, 1],
                              np.zeros((2,), np.int64), 0, "negative")
    assert s_pos["node_in"].shape == (n, 48 + 9)
    b = td._padded_stack([s_pos, s_neg])
    model = td.DownstreamModel(node_dim=48 + 9)
    out = model(b)
    assert out.shape == (2,)
