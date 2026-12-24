# -*- coding: utf-8 -*-
"""在**全部训练集**的当前采样状态上拟合 net_coverage 的全局 SVD/PCA (128 维)。

- 样本来源：官方 split 的 train 板，按当前下游训练采样 `matched_progress`
  （每板每 pair：正负同进度且同放置集合 S = 负轨迹前缀 m 步；正=专家位姿，负=负轨迹位姿）；
  默认 `--pairs-per-board 1` 即每个训练板 1 正 + 1 负（覆盖全部训练板）；
  可增加 pairs-per-board 覆盖更多随机进度。
- 输入矩阵：每个状态取 `spatial_fine[:, 1]`（net_coverage），200×200 展平 40000 维；
  状态以 float16 临时 memmap 落盘后流式做随机化 SVD（center + oversample + power iteration），
  不需要把 4 万×4 万协方差矩阵放进内存。
- 产物：`out/model.pt`（mean, components(128×40000), whiten_scale, singular_values, config）
        `out/report.json`（样本量/方差解释/重建误差等）
下游：`train_downstream.py --backbone field --cov-encoder pca --cov-ckpt .../model.pt`；
      默认在总启动脚本 `run_pipeline.py` 中开启，可用 `--disable-cov-pca` 单独关闭。

用法（服务器，全部训练集）：
  python scripts/fit_coverage_pca.py --x-dir result/x_all --traj-dir result/trajectories_all \
      --split-file result/splits_full.json --out result/coverage_pca --workers 16 --pairs-per-board 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_downstream as td  # noqa: E402

GRID = 200
DIM = GRID * GRID


def _pca_stats(svals: np.ndarray, total_energy: float, k: int) -> Dict[str, Any]:
    sv = svals[:k].astype(np.float64)
    ratio = (sv * sv) / max(float(total_energy), 1e-12)
    cum = np.cumsum(ratio)
    def top(n: int) -> float:
        return float(cum[min(n, len(cum)) - 1]) if len(cum) else 0.0
    return {
        "explained_variance_top1": float(ratio[0]) if len(ratio) else 0.0,
        "explained_variance_top2": top(2),
        "explained_variance_top4": top(4),
        "explained_variance_top10": top(10),
        "explained_variance_top32": top(32),
        "explained_variance_top64": top(64),
        "explained_variance_top128": top(128),
        "explained_variance_cumulative": [float(v) for v in cum],
        "relative_l2_error": float(math.sqrt(max(0.0, 1.0 - top(k)))),
        "total_centered_energy": float(total_energy),
    }


def _fit_streaming(X: np.memmap, n_components: int, *, oversample: int, power_iters: int,
                   seed: int, chunk_size: int, log) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                   np.ndarray, float]:
    M, D = X.shape
    k = int(n_components)
    if k > D or k > M - 1:
        raise ValueError(f"PCA 主成分数 {k} 超过中心化矩阵最大秩 min(D,M-1)={min(D, M - 1)}")
    q = min(D, max(k, min(k + int(oversample), M)))
    log(f"states={M} dim={D} n_components={k} sketch={q} (oversample={oversample}, power={power_iters})")
    # ---- mean / total centered energy ----
    t0 = time.time()
    sum_x = np.zeros(D, dtype=np.float64)
    sumsq = 0.0
    for s in range(0, M, chunk_size):
        x = np.asarray(X[s:s + chunk_size], dtype=np.float32)
        sum_x += x.sum(axis=0, dtype=np.float64)
        sumsq += float(np.sum(np.square(x), dtype=np.float64))
    mean = (sum_x / max(M, 1)).astype(np.float32)
    mean64 = mean.astype(np.float64)
    total_energy = max(0.0, float(sumsq - M * float(np.dot(mean64, mean64))))
    log(f"mean+energy {time.time()-t0:.1f}s total_centered_energy={total_energy:.3e}")

    def right_mul(omega: np.ndarray) -> np.ndarray:
        Y = np.empty((M, omega.shape[1]), dtype=np.float32)
        for s in range(0, M, chunk_size):
            x = np.asarray(X[s:s + chunk_size], dtype=np.float32) - mean
            Y[s:s + x.shape[0]] = x @ omega
        return Y

    def left_mul(Qrows: np.ndarray) -> np.ndarray:
        Z = np.zeros((Qrows.shape[1], D), dtype=np.float32)
        for s in range(0, M, chunk_size):
            x = np.asarray(X[s:s + chunk_size], dtype=np.float32) - mean
            Z += Qrows[s:s + x.shape[0]].T @ x
        return Z

    rng = np.random.default_rng(int(seed))
    omega = rng.standard_normal((D, q)).astype(np.float32)
    t0 = time.time()
    Y = right_mul(omega)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    log(f"range finder pass {time.time()-t0:.1f}s")
    for it in range(int(power_iters)):
        t0 = time.time()
        Z = left_mul(Q)                     # (q, D) = Xc^T Q
        Qz, _ = np.linalg.qr(Z.T, mode="reduced")   # (D, q)
        Y = right_mul(Qz)                   # (M, q) = Xc Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
        log(f"power iter {it+1} {time.time()-t0:.1f}s")
    t0 = time.time()
    B = left_mul(Q)                         # (q, D) = Q^T Xc
    _u, S, Vt = np.linalg.svd(B, full_matrices=False)
    comps = Vt[:k].astype(np.float32).copy()
    svals = S[:k].astype(np.float32).copy()
    for j in range(k):
        idx = int(np.argmax(np.abs(comps[j])))
        if comps[j, idx] < 0:
            comps[j] *= -1.0
    log(f"small svd {time.time()-t0:.1f}s")
    # global scalar score scale = std of top PC score (avoid per-component whitening amplifying tail noise)
    raw_std1 = float(svals[0]) / math.sqrt(max(M - 1, 1)) if len(svals) else 1.0
    score_scale = float(raw_std1) if raw_std1 > 1e-8 else 1.0
    return mean, comps, svals, total_energy, score_scale


def main() -> int:
    ap = argparse.ArgumentParser(description="拟合 net_coverage 全局 SVD/PCA（全部训练集采样状态）")
    ap.add_argument("--x-dir", default=os.path.join("result", "x_all"))
    ap.add_argument("--traj-dir", default=os.path.join("result", "trajectories_all"))
    ap.add_argument("--split-file", default=os.path.join("result", "splits_full.json"))
    ap.add_argument("--out", default=os.path.join("result", "coverage_pca"))
    ap.add_argument("--components", type=int, default=128)
    ap.add_argument("--pairs-per-board", type=int, default=1,
                    help="每个训练板的采样 pair 数（1 pair = 1 正 + 1 负，同进度）")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--batch-boards", type=int, default=32)
    ap.add_argument("--oversample", type=int, default=32)
    ap.add_argument("--power-iters", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--train-limit-boards", type=int, default=0, help="调试用；0=全部训练板")
    ap.add_argument("--keep-states", action="store_true", help="保留临时 float16 状态文件用于调试")
    args = ap.parse_args()
    if args.threads if hasattr(args, 'threads') else False:
        pass
    if args.components < 1 or args.components > 128:
        print("--components 必须在 1..128（当前字段接口 dim=128）")
        return 2
    if args.pairs_per_board < 1:
        print("--pairs-per-board 必须 >=1")
        return 2
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t_all = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[cov_pca] {msg}", flush=True)

    with open(args.split_file, encoding="utf-8") as fh:
        sd = json.load(fh)
    groups = sd.get("groups", sd)
    train_split = [str(x) for x in groups.get("train", [])]
    x_dir = os.path.abspath(args.x_dir)
    traj_dir = os.path.abspath(args.traj_dir)
    x_boards = {f[:-4] for f in os.listdir(os.path.join(x_dir, "boards")) if f.endswith(".npz")}
    with open(os.path.join(traj_dir, "index.json"), encoding="utf-8") as fh:
        traj_index = json.load(fh)
    traj_boards = set(traj_index.get("board_order", []))
    boards = sorted(set(train_split) & x_boards & traj_boards)
    missing_x = sorted(set(train_split) - x_boards)
    missing_traj = sorted(set(train_split) - traj_boards)
    if args.train_limit_boards:
        boards = boards[:int(args.train_limit_boards)]
    if not boards:
        print("没有可用的训练板（检查 x-dir / traj-dir / split-file）")
        return 2
    log(f"train boards used={len(boards)} missing_x={len(missing_x)} missing_traj={len(missing_traj)}")

    cfg: Dict[str, Any] = {
        "x_dir": x_dir, "traj_dir": traj_dir, "split_file": os.path.abspath(args.split_file),
        "backbone": "field", "g_encoder": "baseline", "cov_encoder": "baseline",
        "cov_ckpt": None, "field_mode": "all", "zero_fields": [],
        "graph_branch": "none", "graph_ckpt": None, "graph_dim": 0,
        "sampling": "matched_progress", "seed": int(args.seed), "eval_seed": int(args.seed) + 1,
        "workers": int(args.workers), "eval_per_side": 4,
        "raw_n_slots": 1024, "raw_m_slots": 4096, "raw_k_slots": 512,
    }
    state_path = os.path.join(out, "_coverage_states_f16.raw")
    if os.path.exists(state_path):
        os.remove(state_path)
    ys: List[int] = []
    progs: List[float] = []
    ks: List[int] = []
    try:
        with open(state_path, "wb") as fh:
            for ep in range(1, int(args.pairs_per_board) + 1):
                ds = td.TrainBatches(boards, cfg, epoch=ep, boards_per_batch=int(args.batch_boards))
                if args.workers > 0:
                    loader = DataLoader(ds, batch_size=None, num_workers=int(args.workers),
                                        worker_init_fn=td._worker_init_fn)
                else:
                    loader = ds
                n_ep = 0
                for batch in loader:
                    sp = batch["spatial_fine"][:, 1].numpy().reshape(len(batch["_meta"]), -1)
                    sp.astype(np.float16).tofile(fh)
                    n_ep += len(sp)
                    for m in batch["_meta"]:
                        ys.append(int(m["y"])); progs.append(float(m["progress"])); ks.append(int(m["k"]))
                log(f"epoch/pair {ep}/{args.pairs_per_board}: states={n_ep} total={len(ys)}")
        M = len(ys)
        if M < 2:
            print("采样状态不足")
            return 2
        X = np.memmap(state_path, dtype=np.float16, mode="r", shape=(M, DIM))
        mean, comps, svals, total_energy, score_scale = _fit_streaming(
            X, int(args.components), oversample=int(args.oversample),
            power_iters=int(args.power_iters), seed=int(args.seed),
            chunk_size=int(args.chunk_size), log=log)
        del X
    finally:
        if not args.keep_states and os.path.exists(state_path):
            os.remove(state_path)

    k = int(comps.shape[0])
    cfg_model = {
        "arch": "coverage_pca_v1",
        "input_field": "spatial_fine[:, 1]",
        "grid": GRID, "input_dim": DIM,
        "n_components": k,
        "score_scale": float(score_scale),
        "score_scaling": "global scalar: z = ((x - mean) @ components.T) / score_scale; "
                         "score_scale = training std of top PC score (preserves relative variances, no per-PC whitening)",
        "sampling": "matched_progress",
        "seed": int(args.seed),
        "pairs_per_board": int(args.pairs_per_board),
    }
    torch.save({
        "mean": torch.from_numpy(mean.astype(np.float32)),
        "components": torch.from_numpy(comps.astype(np.float32)),
        "score_scale": torch.tensor(float(score_scale), dtype=torch.float32),
        "singular_values": torch.from_numpy(svals.astype(np.float32)),
        "config": cfg_model,
    }, os.path.join(out, "model.pt"))

    pstats = _pca_stats(svals, total_energy, k)
    ys_arr = np.asarray(ys)
    progs_arr = np.asarray(progs)
    hist, _ = np.histogram(progs_arr, bins=np.linspace(0.0, 1.0, 11))
    report = {
        "arch": cfg_model["arch"], "input_field": cfg_model["input_field"],
        "n_components": k, "score_scale": float(score_scale),
        "method": "streaming randomized SVD (centered)",
        "oversample": int(args.oversample), "power_iters": int(args.power_iters),
        "n_train_boards_used": len(boards),
        "missing_x_boards": len(missing_x), "missing_traj_boards": len(missing_traj),
        "pairs_per_board": int(args.pairs_per_board),
        "n_states": int(M), "n_pos": int((ys_arr == 1).sum()), "n_neg": int((ys_arr == 0).sum()),
        "progress_mean": float(progs_arr.mean()),
        "progress_hist10": [int(v) for v in hist.tolist()],
        "k_mean": float(np.mean(ks)) if ks else 0.0,
        "pca_stats": pstats,
        "model_file": os.path.join(out, "model.pt"),
        "config": cfg_model,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    log(f"done model={os.path.join(out, 'model.pt')} states={M} top128={pstats['explained_variance_top128']:.4f} "
        f"rel_l2={pstats['relative_l2_error']:.4f} elapsed={report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
