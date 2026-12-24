# -*- coding: utf-8 -*-
"""Q-guided 负轨迹生成器（新接口；旧 build_downstream_trajectories.py 保持不变）。

每步：
  1. PcbEnv 当前状态 -> legal mask + 旧 DQN 的 Q(s, ·)
  2. 合法动作取 Q top-k（默认 20；Q 并列时按 seed/board/step 确定性抽选）
  3. 对 top-k 候选各构造下一状态 s'，冻结下游模型输出 prob = sigmoid(logit) ∈ [0,1]
  4. 选 argmax [ Q(s,a) + lam * prob ]，执行 env.step

输出与旧轨迹生成器相同的四件套（expert_orders.npz / dqn_actions.npz / index.json /
dqn_fingerprint.json），可直接被 train_downstream.WorkerState / TrainBatches 读取。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

STEP_Q_MODEL = 4
STEP_PAD = 255
STEP_SOURCE_NAMES = {STEP_Q_MODEL: "q_model", STEP_PAD: "pad"}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_of(*parts: Any) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little")


def state_dict_fingerprint(state_dict: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        if torch.is_tensor(v):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().astype(np.float32).tobytes())
        else:
            h.update(k.encode("utf-8"))
            h.update(str(v).encode("utf-8"))
    return h.hexdigest()


def normalize_model_cfg(raw: Dict[str, Any], *, cov_ckpt_override: Optional[str] = None) -> Dict[str, Any]:
    """把 train_downstream config.json / best.pt config 归一化成 FieldBaselineModel 构造参数。"""
    rs = raw.get("raw_slots") or {}
    cfg = {
        "g_encoder": raw.get("g_encoder", "baseline"),
        "cov_encoder": raw.get("cov_encoder", "baseline"),
        "cov_ckpt": raw.get("cov_ckpt"),
        "field_mode": raw.get("field_mode", "all"),
        "zero_fields": list(raw.get("zero_fields") or []),
        "raw_n_slots": int(raw.get("raw_n_slots", rs.get("N", 1024))),
        "raw_m_slots": int(raw.get("raw_m_slots", rs.get("M", 4096))),
        "raw_k_slots": int(raw.get("raw_k_slots", rs.get("K", 512))),
    }
    if cov_ckpt_override is not None:
        cfg["cov_ckpt"] = cov_ckpt_override
    return cfg


def normalize_ws_cfg(raw: Dict[str, Any], model_cfg: Dict[str, Any], *,
                     x_dir: str, graph_ckpt: Optional[str]) -> Dict[str, Any]:
    g_enc = model_cfg["g_encoder"]
    return {
        "x_dir": x_dir,
        "traj_dir": raw.get("traj_dir", ""),
        "split_file": raw.get("split_file", ""),
        "backbone": "field",
        "g_encoder": g_enc,
        "cov_encoder": model_cfg["cov_encoder"],
        "cov_ckpt": model_cfg.get("cov_ckpt"),
        "field_mode": model_cfg.get("field_mode", "all"),
        "zero_fields": model_cfg.get("zero_fields", []),
        "graph_branch": "none",
        "graph_ckpt": graph_ckpt,
        "graph_dim": 128 if g_enc == "vgae" else 0,
        "raw_n_slots": int(model_cfg["raw_n_slots"]),
        "raw_m_slots": int(model_cfg["raw_m_slots"]),
        "raw_k_slots": int(model_cfg["raw_k_slots"]),
        "sampling": raw.get("sampling", "matched_progress"),
        "seed": int(raw.get("seed", 20261212)),
        "eval_seed": int(raw.get("eval_seed", 20261213)),
        "workers": 0,
    }


def select_topk_legal(q: np.ndarray, mask: np.ndarray, k: int,
                      rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, int]]:
    legal_idx = np.argwhere(mask)  # (n,3) [rot,i,j]
    n = len(legal_idx)
    if n <= k:
        return legal_idx, {"n_legal": int(n), "tie_count": 0, "k_eff": int(n)}
    qv = q[legal_idx[:, 0], legal_idx[:, 1], legal_idx[:, 2]].astype(np.float64)
    order = np.argsort(-qv, kind="stable")
    thr = float(qv[order[k - 1]])
    strict = legal_idx[qv > thr]
    ties = legal_idx[qv == thr]
    need = int(k - len(strict))
    if need > 0:
        sel = rng.choice(len(ties), size=need, replace=False)
        chosen = np.vstack([strict, ties[np.sort(sel)]])
    else:
        chosen = strict[:k]
    return chosen, {"n_legal": int(n), "tie_count": int(len(ties)), "k_eff": int(len(chosen))}


# ===================== worker 全局 =====================
_GW: Dict[str, Any] = {}


def _worker_init(spec: Dict[str, Any]) -> None:
    import train_downstream as td
    from env.dqn_agent import DoubleDQNAgent
    _GW.clear()
    _GW["spec"] = spec
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    blob = torch.load(spec["dqn_ckpt"], map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "agent" not in blob:
        raise ValueError(f"DQN checkpoint 缺少 'agent': {spec['dqn_ckpt']}")
    agent = DoubleDQNAgent(capacity=1, batch_size=1, device="cpu")
    agent.load_state_dict(blob["agent"])
    agent.net.eval()
    _GW["agent"] = agent
    _GW["ws"] = td.WorkerState(spec["ws_cfg"], load_traj=False)
    _GW["model"] = None
    _GW["model_key"] = None
    _GW["model_ckpt"] = None


def _get_model(model_ckpt: str, model_tag: str):
    from utils.field_downstream_model import FieldBaselineModel
    key = (model_ckpt, model_tag)
    if _GW.get("model") is not None and _GW.get("model_key") == key:
        return _GW["model"]
    spec = _GW["spec"]
    mc = spec["model_cfg"]
    blob = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "state_dict" not in blob:
        raise ValueError(f"下游模型 checkpoint 缺少 state_dict：{model_ckpt}")
    model = FieldBaselineModel(
        g_encoder=mc["g_encoder"], cov_encoder=mc["cov_encoder"], cov_ckpt=mc.get("cov_ckpt"),
        field_mode=mc.get("field_mode", "all"), zero_fields=mc.get("zero_fields", []),
        n_slots=int(mc["raw_n_slots"]), m_slots=int(mc["raw_m_slots"]),
        k_slots=int(mc["raw_k_slots"]), field_dim=128)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    device = torch.device(spec.get("device", "cpu"))
    model.to(device)
    _GW["model"] = model
    _GW["model_key"] = key
    _GW["model_ckpt"] = model_ckpt
    return model


def _score_candidates(samples: List[Dict[str, Any]], spec: Dict[str, Any], model) -> np.ndarray:
    import train_downstream as td
    ws_cfg = spec["ws_cfg"]
    device = torch.device(spec.get("device", "cpu"))
    logits: List[float] = []
    model.eval()
    bs = 32
    for i in range(0, len(samples), bs):
        batch = td._stack_samples(samples[i:i + bs], ws_cfg)
        batch = td._to_device(batch, device)
        with torch.no_grad():
            out = model(batch)
        logits.extend(float(v) for v in out.detach().cpu().numpy().reshape(-1))
    x = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def generate_one_board(board: str, spec: Dict[str, Any], model_ckpt: str,
                       model_tag: str) -> Dict[str, Any]:
    import train_downstream as td
    from env import policy_net as pn
    from env.pcb_env import PcbEnv
    from utils.kicad_utils import model_cache as mc

    t0 = time.perf_counter()
    x_dir = spec["x_dir"]
    cache_dir = spec["cache_dir"]
    path = os.path.join(x_dir, "boards", f"{board}.npz")
    bd = td.BoardData(path, board)
    model_pcb = mc.load_model(board, root=cache_dir, allow_build=False)
    if len(model_pcb.footprints) != bd.N:
        raise ValueError(f"PcbModel N={len(model_pcb.footprints)} != x.N={bd.N}")
    refs = [f.ref for f in model_pcb.footprints]
    if len(set(refs)) != len(refs):
        raise ValueError("PcbModel 含重复 ref")
    items = sorted(enumerate(model_pcb.footprints), key=lambda t: (t[1].ref, t[0]))
    fps = [fp for _, fp in items]
    ref_to_x = {fp.ref: xi for xi, fp in enumerate(fps)}

    ws = _GW["ws"]
    agent = _GW["agent"]
    model = _get_model(model_ckpt, model_tag) if float(spec["lam"]) != 0.0 else None
    env = PcbEnv(board=board, boards=[board], cache_root=cache_dir,
                 use_lookahead=False, verify=False, with_contrib=False,
                 resample_dead_start=False)
    obs, info = env.reset(options={"board": board})
    order_refs = list(env.order)
    if len(order_refs) != bd.N or len(set(order_refs)) != bd.N:
        raise ValueError(f"env.order 长度/唯一性异常：{len(order_refs)} vs N={bd.N}")
    order_comp = np.asarray([ref_to_x[r] for r in order_refs], dtype=np.int32)
    if len(np.unique(order_comp)) != bd.N:
        raise ValueError("order_comp 非排列")

    neg_poses: List[Tuple[float, float, int, int]] = []
    tie_counts: List[int] = []
    changed_vs_dqn = 0
    chosen_probs: List[float] = []
    chosen_qs: List[float] = []
    stop_reason = ""
    term = False
    while True:
        if env.state.index >= len(order_refs):
            stop_reason = "all_placed"
            break
        mask = env.action_masks()
        if not mask.any():
            stop_reason = f"deadlock_{info.get('deadlock_kind') or 'structural'}"
            break
        old_idx = int(env.state.index)
        q = agent.q_values(obs)[0].detach().cpu().numpy().astype(np.float64)
        if float(spec["lam"]) == 0.0:
            action = pn.masked_argmax(q, mask)
            chosen = np.asarray([action], dtype=np.int64)
            tie_counts.append(0)
            probs = np.ones((1,), dtype=np.float64)
            q_c = np.asarray([q[action[0], action[1], action[2]]], dtype=np.float64)
            best_local = 0
        else:
            rng = np.random.default_rng(_seed_of(spec.get("seed", 0), board, old_idx, "qtopk"))
            chosen, tie_info = select_topk_legal(q, mask, int(spec["topk"]), rng)
            tie_counts.append(int(tie_info["tie_count"]))
            placed_fps = list(env.state.placed)
            placed_idx = np.asarray([ref_to_x[f.ref] for f in placed_fps], dtype=np.int64)
            placed_px = np.asarray([(float(f.anchor[0]) - bd.x0) / max(bd.L, 1e-9) for f in placed_fps], dtype=np.float64)
            placed_py = np.asarray([(float(f.anchor[1]) - bd.y0) / max(bd.H, 1e-9) for f in placed_fps], dtype=np.float64)
            placed_rot = np.asarray([int(f.rotation_index) for f in placed_fps], dtype=np.int64)
            next_c = int(ref_to_x[env.state.comp.ref])
            grid = env.grid
            samples = []
            for a_i, (rr, ii, jj) in enumerate(chosen):
                mx, my = grid.mm_of(int(ii), int(jj))
                nx = (mx - bd.x0) / max(bd.L, 1e-9)
                ny = (my - bd.y0) / max(bd.H, 1e-9)
                c_idx = np.concatenate([placed_idx, np.asarray([next_c], dtype=np.int64)])
                c_px = np.concatenate([placed_px, np.asarray([nx], dtype=np.float64)])
                c_py = np.concatenate([placed_py, np.asarray([ny], dtype=np.float64)])
                c_rot = np.concatenate([placed_rot, np.asarray([int(rr)], dtype=np.int64)])
                samples.append(ws.build_features(bd, c_idx, c_px, c_py, c_rot, 1, "q_model_cand", a_i))
            probs = _score_candidates(samples, spec, model)
            q_c = np.asarray([q[int(rr), int(ii), int(jj)] for rr, ii, jj in chosen], dtype=np.float64)
            total = q_c + float(spec["lam"]) * probs
            best_local = int(np.argmax(total))
            dqn_local = int(np.argmax(q_c))
            changed_vs_dqn += int(best_local != dqn_local)
            action = tuple(int(v) for v in chosen[best_local])
        chosen_probs.append(float(probs[best_local]))
        chosen_qs.append(float(q_c[best_local]))
        obs, _rew, term, trunc, info = env.step(action)
        ref = env.state.order[old_idx]
        x, y, rot = env.state.poses[ref]
        xn = (float(x) - bd.x0) / max(bd.L, 1e-9)
        yn = (float(y) - bd.y0) / max(bd.H, 1e-9)
        neg_poses.append((xn, yn, int(rot), STEP_Q_MODEL))
        if term or trunc:
            stop_reason = info.get("deadlock_kind") or ("terminated" if term else "truncated")
            break

    valid_steps = len(neg_poses)
    while len(neg_poses) < bd.N:
        neg_poses.append((0.0, 0.0, 0, STEP_PAD))
    assert len(neg_poses) == bd.N
    dqn_arr = np.asarray([[p[0], p[1], p[2]] for p in neg_poses], dtype=np.float32).reshape(bd.N, 3)
    rot_arr = np.asarray([p[2] for p in neg_poses], dtype=np.int8)
    step_src = np.asarray([p[3] for p in neg_poses], dtype=np.uint8)
    counts = {STEP_SOURCE_NAMES[k]: int((step_src == k).sum()) for k in STEP_SOURCE_NAMES}
    meta = {
        "board": board, "n": int(bd.N), "source": "q_model", "mode": "q_model",
        "used_dqn": True, "dqn_len": int(valid_steps), "valid_steps": int(valid_steps),
        "stop_reason": stop_reason, "step_counts": counts, "error": None,
        "model_tag": str(model_tag), "lam": float(spec["lam"]), "topk": int(spec["topk"]),
        "seed": int(spec.get("seed", 0)),
        "tie_count_mean": float(np.mean(tie_counts)) if tie_counts else 0.0,
        "changed_vs_dqn": int(changed_vs_dqn),
        "chosen_prob_mean": float(np.mean(chosen_probs)) if chosen_probs else None,
        "chosen_q_mean": float(np.mean(chosen_qs)) if chosen_qs else None,
    }
    return {
        "board": board, "n": int(bd.N), "order": order_comp.astype(np.int32),
        "neg_x": dqn_arr[:, 0], "neg_y": dqn_arr[:, 1], "neg_rot": rot_arr,
        "step_source": step_src, "meta": meta,
    }


def _task(args):
    board, spec, model_ckpt, model_tag = args
    try:
        return generate_one_board(board, spec, model_ckpt, model_tag), None
    except Exception:
        return None, {"board": board, "error": traceback.format_exc()}


def generate_trajectories_for_boards(boards: List[str], spec: Dict[str, Any], *,
                                     model_ckpt: str, model_tag: str,
                                     workers: int = 1) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按板生成 Q-guided 轨迹；返回 (results, errors)。workers>1 时进程池按板并行。"""
    boards = list(boards)
    if not boards:
        return [], []
    if workers > 1:
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        tasks = [(b, spec, model_ckpt, model_tag) for b in boards]
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init,
                                 initargs=(spec,)) as ex:
            futs = [ex.submit(_task, t) for t in tasks]
            for fut in as_completed(futs):
                r, e = fut.result()
                if r is not None:
                    results.append(r)
                if e is not None:
                    errors.append(e)
        return results, errors
    _worker_init(spec)
    results, errors = [], []
    for b in boards:
        r, e = _task((b, spec, model_ckpt, model_tag))
        if r is not None:
            results.append(r)
        if e is not None:
            errors.append(e)
    return results, errors


def write_trajectory_dir(out_dir: str, results: List[Dict[str, Any]],
                         errors: List[Dict[str, Any]], fingerprint: Dict[str, Any],
                         board_groups: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(r["board"] for r in results)
    by_name = {r["board"]: r for r in results}
    order_ptr = [0]
    dqn_ptr = [0]
    order_flat, comp_flat, nx_flat, ny_flat, rot_flat, src_flat = [], [], [], [], [], []
    idx_boards = []
    for b in names:
        r = by_name[b]
        n = int(r["n"])
        order_flat.append(r["order"])
        comp_flat.append(r["order"])
        nx_flat.append(r["neg_x"])
        ny_flat.append(r["neg_y"])
        rot_flat.append(r["neg_rot"])
        src_flat.append(r["step_source"])
        order_ptr.append(order_ptr[-1] + n)
        dqn_ptr.append(dqn_ptr[-1] + n)
        m = dict(r["meta"])
        if board_groups:
            m["group"] = board_groups.get(b)
        idx_boards.append(m)

    def cat(arrs, dtype):
        return np.concatenate(arrs).astype(dtype) if arrs else np.zeros((0,), dtype=dtype)

    np.savez_compressed(os.path.join(out_dir, "expert_orders.npz"),
                        ptr=np.asarray(order_ptr, dtype=np.int64),
                        comp=cat(order_flat, np.int32))
    np.savez_compressed(os.path.join(out_dir, "dqn_actions.npz"),
                        ptr=np.asarray(dqn_ptr, dtype=np.int64),
                        comp=cat(comp_flat, np.int32),
                        x=cat(nx_flat, np.float32), y=cat(ny_flat, np.float32),
                        rot=cat(rot_flat, np.int8), step_source=cat(src_flat, np.uint8))
    mode_counts: Dict[str, int] = {}
    for m in idx_boards:
        mode_counts[m.get("source", "q_model")] = mode_counts.get(m.get("source", "q_model"), 0) + 1
    index = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "q_model",
        "n_boards": len(idx_boards),
        "n_errors": len(errors),
        "board_order": names,
        "boards": idx_boards,
        "errors": errors,
        "mode_counts": mode_counts,
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    fp = dict(fingerprint)
    fp.update({"mode": "q_model", "boards_processed": len(idx_boards), "n_errors": len(errors),
               "generated_at": index["generated_at"]})
    with open(os.path.join(out_dir, "dqn_fingerprint.json"), "w", encoding="utf-8") as fh:
        json.dump(fp, fh, ensure_ascii=False, indent=2)
    return index


def main() -> int:
    ap = argparse.ArgumentParser(description="Q-guided 负轨迹生成（DQN top-k + 冻结下游 prob）")
    ap.add_argument("--x-dir", default=os.path.join("result", "x_all"))
    ap.add_argument("--cache-dir", default=os.path.join("data", "model_cache_text"))
    ap.add_argument("--dqn-ckpt", default=os.path.join("output", "best.pt"))
    ap.add_argument("--model-ckpt", required=True, help="冻结下游模型 checkpoint（best.pt/snapshot）")
    ap.add_argument("--config", default=None, help="train_downstream config.json（可选；缺省读 model ckpt 内 config）")
    ap.add_argument("--cov-ckpt", default=None, help="覆盖 coverage PCA checkpoint 路径")
    ap.add_argument("--graph-ckpt", default=None, help="覆盖 VGAE checkpoint 路径（g_encoder=vgae 时需要）")
    ap.add_argument("--boards", nargs="*", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--groups", nargs="*", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("result", "trajectories_q"))
    ap.add_argument("--lam", type=float, default=1e6)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    x_dir = os.path.abspath(args.x_dir)
    cache_dir = os.path.abspath(args.cache_dir)
    out = os.path.abspath(args.out)
    dqn_ckpt = os.path.abspath(args.dqn_ckpt)
    model_ckpt = os.path.abspath(args.model_ckpt)
    if not os.path.isfile(model_ckpt):
        print(f"下游 model checkpoint 不存在：{model_ckpt}")
        return 2
    if not os.path.isfile(dqn_ckpt):
        print(f"DQN checkpoint 不存在：{dqn_ckpt}")
        return 2
    if args.config:
        raw_cfg = json.load(open(args.config, encoding="utf-8"))
    else:
        blob = torch.load(model_ckpt, map_location="cpu", weights_only=False)
        raw_cfg = blob.get("config", {}) if isinstance(blob, dict) else {}
    model_cfg = normalize_model_cfg(raw_cfg, cov_ckpt_override=args.cov_ckpt)
    if model_cfg["cov_encoder"] == "pca":
        if not model_cfg.get("cov_ckpt") or not os.path.isfile(model_cfg["cov_ckpt"]):
            print(f"cov_ckpt 不存在：{model_cfg.get('cov_ckpt')}")
            return 2
    graph_ckpt = os.path.abspath(args.graph_ckpt or raw_cfg.get("graph_ckpt") or "") if (
        args.graph_ckpt or raw_cfg.get("graph_ckpt")) else None
    if model_cfg["g_encoder"] == "vgae":
        if not graph_ckpt or not os.path.isfile(graph_ckpt):
            print(f"VGAE graph_ckpt 不存在：{graph_ckpt}")
            return 2
    ws_cfg = normalize_ws_cfg(raw_cfg, model_cfg, x_dir=x_dir, graph_ckpt=graph_ckpt)

    if args.boards:
        boards = list(args.boards)
    elif args.split_file:
        sd = json.load(open(args.split_file, encoding="utf-8"))
        g = sd.get("groups", sd)
        boards = []
        for grp in args.groups:
            boards.extend(g.get(grp, []))
        boards = sorted(set(boards))
    else:
        boards_dir = os.path.join(x_dir, "boards")
        boards = [f[:-4] for f in sorted(os.listdir(boards_dir)) if f.endswith(".npz")]
    # 预过滤缺 x 的板（真正的 cache/几何错误由 worker 记录）
    boards = [b for b in boards if os.path.isfile(os.path.join(x_dir, "boards", f"{b}.npz"))]
    if args.limit:
        boards = boards[:int(args.limit)]
    if not boards:
        print("没有可处理的板")
        return 2

    model_tag = state_dict_fingerprint(
        torch.load(model_ckpt, map_location="cpu", weights_only=False)["state_dict"])
    spec = {
        "x_dir": x_dir, "cache_dir": cache_dir, "dqn_ckpt": dqn_ckpt,
        "model_cfg": model_cfg, "ws_cfg": ws_cfg, "graph_ckpt": graph_ckpt,
        "lam": float(args.lam), "topk": int(args.topk), "seed": int(args.seed),
        "device": args.device,
    }
    t0 = time.perf_counter()
    print(f"Q-traj boards={len(boards)} lam={args.lam} topk={args.topk} "
          f"workers={args.workers} out={out}", flush=True)
    results, errors = generate_trajectories_for_boards(
        boards, spec, model_ckpt=model_ckpt, model_tag=model_tag, workers=int(args.workers))
    fingerprint = {
        "policy": "q_model", "lam": float(args.lam), "topk": int(args.topk),
        "seed": int(args.seed), "dqn_ckpt": dqn_ckpt,
        "dqn_ckpt_sha256": _sha256_file(dqn_ckpt),
        "model_ckpt": model_ckpt, "model_tag": model_tag,
        "model_cfg": model_cfg, "graph_ckpt": graph_ckpt,
        "cache_dir": cache_dir, "x_dir": x_dir, "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    index = write_trajectory_dir(out, results, errors, fingerprint)
    print(f"done: boards={index['n_boards']} errors={index['n_errors']} "
          f"elapsed={fingerprint['elapsed_s']}s out={out}", flush=True)
    return 0 if len(errors) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
