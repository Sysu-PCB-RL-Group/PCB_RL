# -*- coding: utf-8 -*-
"""固定 128 维图级瓶颈的二分图 VGAE 预训练（只编码静态 G 字段）。

输入：`result/x_all_packed/boards`（或 raw x）的静态字段：
  - G 关联矩阵（component × signal net，0/1）；
  - component: node_type_id → learnable embedding8（不使用 one-hot45）
    + encoder slot embedding8 + node_attr3 (w_mm/L, h_mm/H, movable) = 19 维；
  - net: 静态 2 维 [log1p(net_total pads), log1p(net_deg)] + encoder slot embedding8 = 10 维；
  - 不使用 expert_net bbox / 动态 node_state / 当前 net_array / spatial。
输出：result/vgae_g_global/{model.pt, report.json, test_predictions.npz, history.json}
下游：把 `z_g`（128 维）作为 G 字段输出，接统一 field 分类器接口（`--backbone field --g-encoder vgae`）。

用法：
  python scripts/vgae_g_global.py --src result/x_all_packed/boards --split-file result/splits_full.json --out result/vgae_g_global --device cuda --epochs 100 --batch-size 64
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.vgae_global_model import (  # noqa: E402
    DEFAULT_CFG, GlobalBipartiteVGAE, kl_gaussian)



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


def _load_record(path: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """从 raw/packed x 读静态 G/属性 → (node_type_id[N] int64, node_attr[N,3], Xn[K,2], G[N,K])；K=0 返回 None。"""
    with np.load(path, allow_pickle=False) as z:
        if "node_mask" in z.files:
            n = int(np.asarray(z["node_mask"]).sum())
        else:
            n = int(len(z["node_type_id"]))
        if "net_mask" in z.files:
            k = int(np.asarray(z["net_mask"]).sum())
        else:
            k = int(max(0, len(z["G_net_ptr"]) - 1))
        if n == 0 or k == 0:
            return None
        nt = np.asarray(z["node_type_id"][:n], dtype=np.int64)
        Lb, Hb = float(z["board"][0]), float(z["board"][1])
        if "node_w_mm" in z.files and "node_h_mm" in z.files:
            w = np.asarray(z["node_w_mm"][:n], dtype=np.float32) / max(Lb, 1e-9)
            h = np.asarray(z["node_h_mm"][:n], dtype=np.float32) / max(Hb, 1e-9)
        else:
            w = np.asarray(z["node_w_norm"][:n], dtype=np.float32)
            h = np.asarray(z["node_h_norm"][:n], dtype=np.float32)
        mv = np.asarray(z["node_is_movable"][:n], dtype=np.float32)
        attr = np.stack([w, h, mv], axis=1).astype(np.float32)   # (N,3), no one-hot45
        if "G" in z.files:
            G = np.asarray(z["G"][:n, :k], dtype=np.bool_)
        else:
            gp = np.asarray(z["G_net_ptr"], dtype=np.int64)
            gc = np.asarray(z["G_component_ids"], dtype=np.int64)
            G = np.zeros((n, k), dtype=np.bool_)
            if k > 0 and len(gc):
                cols = np.repeat(np.arange(k, dtype=np.int64), np.diff(gp))
                G[gc, cols] = True
        pad_net = np.asarray(z["pad_net_id"], dtype=np.int64)
        if "pad_mask" in z.files:
            pm = np.asarray(z["pad_mask"], dtype=np.bool_)
            pad_net = pad_net[pm]
        pad_net = pad_net[(pad_net >= 0) & (pad_net < k)]
        net_total = np.bincount(pad_net, minlength=k).astype(np.float32)
        net_deg = G.sum(axis=0).astype(np.float32)
        xn = np.stack([np.log1p(net_total), np.log1p(net_deg)], axis=1).astype(np.float32)
        return nt, attr, xn, G


def _load_group(src: str, names: Sequence[str]) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], List[str]]:
    recs = []
    skipped: List[str] = []
    for b in names:
        p = os.path.join(src, f"{b}.npz")
        if not os.path.isfile(p):
            continue
        r = _load_record(p)
        if r is None:
            skipped.append(b)
            continue
        recs.append(r)
    return recs, skipped


def _collate(records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(records)
    Nmax = max(r[0].shape[0] for r in records)
    Kmax = max(r[2].shape[0] for r in records)
    nt = np.zeros((B, Nmax), dtype=np.int64)
    attr = np.zeros((B, Nmax, 3), dtype=np.float32)
    xn = np.zeros((B, Kmax, 2), dtype=np.float32)
    adj = np.zeros((B, Nmax, Kmax), dtype=np.float32)
    nm = np.zeros((B, Nmax), dtype=np.bool_)
    km = np.zeros((B, Kmax), dtype=np.bool_)
    for i, (t, a, nf, g) in enumerate(records):
        n, k = t.shape[0], nf.shape[0]
        nt[i, :n] = t
        attr[i, :n] = a
        xn[i, :k] = nf
        adj[i, :n, :k] = g
        nm[i, :n] = True
        km[i, :k] = True
    return (torch.from_numpy(nt), torch.from_numpy(attr), torch.from_numpy(xn),
            torch.from_numpy(adj), torch.from_numpy(nm), torch.from_numpy(km))


@torch.no_grad()
def _eval_group(model: nn.Module, records, batch_size: int, device: torch.device,
                kl_beta: float, return_pairs: bool = False):
    model.eval()
    losses, ys, ss = [], [], []
    for i in range(0, len(records), batch_size):
        recs = records[i:i + batch_size]
        nt, attr, xn, adj, nm, km = [t.to(device) for t in _collate(recs)]
        out = model(nt, attr, xn, adj, nm, km, sample=False)
        mask = out["edge_mask"]
        yy = adj[mask]
        ll = out["logits"][mask]
        pw = torch.tensor([max(1.0, (mask.sum().item() - yy.sum().item())
                               / max(yy.sum().item(), 1.0))], device=device)
        rec = F.binary_cross_entropy_with_logits(ll, yy, pos_weight=pw)
        loss = rec + float(kl_beta) * kl_gaussian(out["mu"], out["lv"]).mean()
        losses.append(float(loss.item()))
        ys.append(yy.detach().cpu().numpy().astype(np.int64))
        ss.append(ll.detach().cpu().numpy().astype(np.float64))
    if not ys:
        return {"loss": float("nan"), "auc": float("nan"), "ap": float("nan"),
                "edges": 0, "pairs": 0, "density": float("nan")}
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    auc, ap = roc_auc_ap(y, s)
    res = {"loss": float(np.mean(losses)), "auc": auc, "ap": ap,
           "edges": int(y.sum()), "pairs": int(len(y)),
           "density": float(y.mean()) if len(y) else float("nan")}
    if return_pairs:
        res["y"] = y
        res["logits"] = s
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="固定 128 维图级瓶颈 VGAE（静态 G 字段）")
    ap.add_argument("--src", default=os.path.join("result", "x_all_packed", "boards"))
    ap.add_argument("--split-file", default=os.path.join("result", "splits_full.json"))
    ap.add_argument("--out", default=os.path.join("result", "vgae_g_global"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=1e-3,
                    help="KL 项权重（全局 z_dim=128，与旧 per-node KL 量级不同，需单独调）")
    ap.add_argument("--z-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--dec-dim", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=1024)
    ap.add_argument("--k-slots", type=int, default=512)
    ap.add_argument("--type-dim", type=int, default=8,
                    help="component node_type_id embedding 维（替代 one-hot45）")
    ap.add_argument("--slot-enc-dim", type=int, default=8,
                    help="encoder slot/instance embedding 维（与 decoder slot16 独立）")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：每组最多板数；0=全部")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("CUDA 不可用，拒绝 --device cuda")
            return 2
        idx = torch.device(args.device).index or 0
        free_b, _ = torch.cuda.mem_get_info(idx)
        if free_b / 1024**3 < args.min_free_gb:
            print("空闲显存不足")
            return 2
    device = torch.device(args.device)
    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    with open(args.split_file, encoding="utf-8") as fh:
        sd = json.load(fh)
    groups = sd.get("groups", sd)
    loaded: Dict[str, List] = {}
    skipped: Dict[str, List[str]] = {}
    missing: Dict[str, List[str]] = {}
    for g in ("train", "val", "test"):
        names = [str(x) for x in groups.get(g, [])]
        if not os.path.isdir(src):
            print(f"源目录不存在：{src}")
            return 2
        have = {f[:-4] for f in os.listdir(src) if f.endswith(".npz")}
        missing[g] = [b for b in names if b not in have]
        use = [b for b in names if b in have]
        if args.limit:
            use = use[:args.limit]
        recs, sk = _load_group(src, use)
        loaded[g] = recs
        skipped[g] = sk
        print(f"{g}: usable {len(recs)}（K=0 skip {len(sk)}，missing {len(missing[g])}）")
    if not loaded["train"] or not loaded["val"]:
        print("无可用 train/val 数据")
        return 2

    cfg_model = dict(DEFAULT_CFG)
    cfg_model.update({"hidden": args.hidden, "z_dim": args.z_dim,
                      "dec_dim": args.dec_dim, "n_slots": args.n_slots,
                      "k_slots": args.k_slots, "type_dim": args.type_dim,
                      "slot_enc_dim": args.slot_enc_dim})
    model = GlobalBipartiteVGAE.from_config(cfg_model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} arch={cfg_model['arch']} z_dim={cfg_model['z_dim']} "
          f"params={n_params}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    history = []
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    t0 = time.perf_counter()
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        model.train()
        perm = rng.permutation(len(loaded["train"]))
        buf = []
        losses = []
        for idx in perm:
            buf.append(loaded["train"][idx])
            if len(buf) < args.batch_size:
                continue
            nt, attr, xn, adj, nm, km = [t.to(device) for t in _collate(buf)]
            mo = model(nt, attr, xn, adj, nm, km)
            mask = mo["edge_mask"]
            y = adj[mask]
            pw = torch.tensor([max(1.0, (mask.sum().item() - y.sum().item())
                                   / max(y.sum().item(), 1.0))], device=device)
            rec = F.binary_cross_entropy_with_logits(mo["logits"][mask], y, pos_weight=pw)
            kl = kl_gaussian(mo["mu"], mo["lv"]).mean()
            loss = rec + args.kl_beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            buf = []
        if buf:
            nt, attr, xn, adj, nm, km = [t.to(device) for t in _collate(buf)]
            mo = model(nt, attr, xn, adj, nm, km)
            mask = mo["edge_mask"]
            y = adj[mask]
            pw = torch.tensor([max(1.0, (mask.sum().item() - y.sum().item())
                                   / max(y.sum().item(), 1.0))], device=device)
            loss = F.binary_cross_entropy_with_logits(mo["logits"][mask], y, pos_weight=pw) \
                + args.kl_beta * kl_gaussian(mo["mu"], mo["lv"]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        val = _eval_group(model, loaded["val"], args.eval_batch_size, device, args.kl_beta)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "val_loss": val["loss"], "val_auc": val["auc"], "val_ap": val["ap"],
               "best_ap": max(best_ap, val["ap"]) if math.isfinite(val["ap"]) else best_ap,
               "wait": wait}
        history.append(row)
        print(f"epoch {epoch:3d}: train_loss={row['train_loss']:.4f} "
              f"val_loss={val['loss']:.4f} val_auc={val['auc']:.4f} val_ap={val['ap']:.4f}")
        if math.isfinite(val["ap"]) and val["ap"] > best_ap + 1e-4:
            best_ap = float(val["ap"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stop at epoch {epoch} (patience={args.patience})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test = _eval_group(model, loaded["test"], args.eval_batch_size, device, args.kl_beta,
                       return_pairs=True)
    test_pred = {"y": test.pop("y"), "logits": test.pop("logits")}
    np.savez_compressed(os.path.join(out, "test_predictions.npz"), **test_pred)
    torch.save({"state_dict": model.state_dict(), "config": cfg_model,
                "epoch": int(best_epoch), "best_val_ap": float(best_ap)},
               os.path.join(out, "model.pt"))
    report = {
        "arch": cfg_model["arch"], "model": "global fixed-z bipartite VGAE (static G field)",
        "z_dim": int(args.z_dim), "n_params": int(n_params),
        "n_train_boards": len(loaded["train"]), "n_val_boards": len(loaded["val"]),
        "n_test_boards": len(loaded["test"]),
        "skipped_k0": {g: len(skipped[g]) for g in skipped},
        "split_missing": {g: len(missing[g]) for g in missing},
        "max_epochs": int(args.epochs), "epochs_run": int(epochs_run),
        "best_epoch": int(best_epoch), "stopped_early": bool(epochs_run < args.epochs),
        "best_val_ap": float(best_ap), "best_val_auc": float(max(
            [r["val_auc"] for r in history if r["epoch"] == best_epoch] or [float("nan")])),
        "test_loss": test["loss"], "test_auc": test["auc"], "test_ap": test["ap"],
        "test_edges": test["edges"], "test_pairs": test["pairs"],
        "test_density": test["density"],
        "kl_beta": float(args.kl_beta), "batch_size": int(args.batch_size),
        "lr": float(args.lr), "seed": int(args.seed), "device": str(args.device),
        "split_file": os.path.abspath(args.split_file),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": cfg_model,
    }
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, ensure_ascii=False, indent=2)
    print(f"[done] test auc={test['auc']:.4f} ap={test['ap']:.4f} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
