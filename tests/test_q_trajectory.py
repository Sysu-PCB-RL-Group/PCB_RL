# -*- coding: utf-8 -*-
"""Q-guided 负轨迹生成器与动态模式相关纯函数单测。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_downstream_trajectories_q as qgen  # noqa: E402
import train_downstream as td  # noqa: E402


def test_select_topk_legal_only_mask_and_deterministic():
    q = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6)
    mask = np.zeros((4, 5, 6), dtype=bool)
    mask[1, 2, :] = True
    mask[3, 4, 5] = True
    idx1, info1 = qgen.select_topk_legal(q, mask, 4, np.random.default_rng(7))
    idx2, info2 = qgen.select_topk_legal(q, mask, 4, np.random.default_rng(7))
    assert np.array_equal(idx1, idx2)
    assert len(idx1) == 4 and info1 == info2 and info1["n_legal"] == 7
    assert all(mask[tuple(a)] for a in idx1)
    assert len({tuple(a) for a in idx1}) == 4
    # 合法动作少于 k 时全取
    small, info_s = qgen.select_topk_legal(q, mask, 100, np.random.default_rng(7))
    assert info_s["k_eff"] == 7 and len(small) == 7

    # 全部并列时，不同 seed 都应取 k 个合法动作且同 seed 可复现
    q_flat = np.zeros_like(q)
    a, info_a = qgen.select_topk_legal(q_flat, mask, 5, np.random.default_rng(11))
    b, _ = qgen.select_topk_legal(q_flat, mask, 5, np.random.default_rng(11))
    assert np.array_equal(a, b)
    assert info_a["tie_count"] == 7 and len(a) == 5
    assert all(mask[tuple(x)] for x in a)


def test_write_trajectory_dir_workerstate_read_and_pad_tail(tmp_path):
    n1, n2 = 4, 3
    result1 = {
        "board": "b1", "n": n1,
        "order": np.asarray([2, 0, 3, 1], dtype=np.int32),
        "neg_x": np.asarray([0.1, 0.2, 0.0, 0.0], dtype=np.float32),
        "neg_y": np.asarray([0.3, 0.4, 0.0, 0.0], dtype=np.float32),
        "neg_rot": np.asarray([0, 1, 0, 0], dtype=np.int8),
        "step_source": np.asarray([qgen.STEP_Q_MODEL, qgen.STEP_Q_MODEL,
                                   qgen.STEP_PAD, qgen.STEP_PAD], dtype=np.uint8),
        "meta": {"board": "b1", "n": n1, "source": "q_model", "valid_steps": 2,
                 "dqn_len": 2, "stop_reason": "all_placed",
                 "step_counts": {"q_model": 2, "pad": 2}, "error": None},
    }
    result2 = {
        "board": "b2", "n": n2,
        "order": np.asarray([1, 2, 0], dtype=np.int32),
        "neg_x": np.asarray([0.5, 0.0, 0.0], dtype=np.float32),
        "neg_y": np.asarray([0.6, 0.0, 0.0], dtype=np.float32),
        "neg_rot": np.asarray([2, 0, 0], dtype=np.int8),
        "step_source": np.asarray([qgen.STEP_Q_MODEL, qgen.STEP_PAD, qgen.STEP_PAD], dtype=np.uint8),
        "meta": {"board": "b2", "n": n2, "source": "q_model", "valid_steps": 1,
                 "dqn_len": 1, "stop_reason": "deadlock_policy",
                 "step_counts": {"q_model": 1, "pad": 2}, "error": None},
    }
    out_dir = tmp_path / "traj"
    qgen.write_trajectory_dir(str(out_dir), [result1, result2],
                              [{"board": "bad", "error": "x"}],
                              {"policy": "q_model", "lam": 1e6, "topk": 20, "seed": 1})
    idx = json.load(open(out_dir / "index.json", encoding="utf-8"))
    assert idx["n_boards"] == 2 and idx["n_errors"] == 1
    assert idx["mode"] == "q_model"
    assert idx["board_order"] == ["b1", "b2"]

    cfg = {"x_dir": str(tmp_path), "traj_dir": str(out_dir), "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "backbone": "field",
           "g_encoder": "baseline", "cov_encoder": "baseline", "sampling": "matched_progress",
           "seed": 1, "eval_seed": 2, "workers": 0,
           "raw_n_slots": 16, "raw_m_slots": 32, "raw_k_slots": 8}
    ws = td.WorkerState(cfg)
    assert ws.order("b1").tolist() == [2, 0, 3, 1]
    assert ws.valid_steps("b1") == 2 and ws.valid_steps("b2") == 1
    comp, xs, ys, rs = ws.neg_step_poses("b1")
    assert comp.tolist() == [2, 0, 3, 1]
    assert xs[:2].tolist() == pytest.approx([0.1, 0.2])
    assert rs.tolist() == [0, 1, 0, 0]


def test_workerstate_load_traj_false_skips_trajectory_files(tmp_path):
    cfg = {"x_dir": str(tmp_path), "traj_dir": "/nonexistent", "graph_branch": "none",
           "graph_ckpt": None, "graph_dim": 0, "backbone": "field",
           "g_encoder": "baseline", "cov_encoder": "baseline",
           "raw_n_slots": 16, "raw_m_slots": 32, "raw_k_slots": 8,
           "sampling": "matched_progress", "seed": 1, "eval_seed": 2, "workers": 0}
    ws = td.WorkerState(cfg, load_traj=False)
    assert ws.board_meta == {} and ws.pos_of == {}
    assert len(ws.e_comp) == 0 and len(ws.a_x) == 0


def test_normalize_model_cfg_and_ws_cfg():
    raw = {
        "g_encoder": "vgae", "cov_encoder": "pca", "cov_ckpt": "/pca.pt",
        "zero_fields": ["g"], "raw_slots": {"N": 32, "M": 64, "K": 8},
        "sampling": "matched_progress",
    }
    mcfg = qgen.normalize_model_cfg(raw, cov_ckpt_override="/local/pca.pt")
    assert mcfg["g_encoder"] == "vgae" and mcfg["cov_encoder"] == "pca"
    assert mcfg["cov_ckpt"] == "/local/pca.pt"
    assert (mcfg["raw_n_slots"], mcfg["raw_m_slots"], mcfg["raw_k_slots"]) == (32, 64, 8)
    assert mcfg["zero_fields"] == ["g"]
    ws_cfg = qgen.normalize_ws_cfg(raw, mcfg, x_dir="/x", graph_ckpt="/vgae.pt")
    assert ws_cfg["graph_dim"] == 128 and ws_cfg["graph_ckpt"] == "/vgae.pt"
    assert ws_cfg["backbone"] == "field" and ws_cfg["g_encoder"] == "vgae"
