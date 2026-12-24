# -*- coding: utf-8 -*-
"""对 G 做 component-net 二部图 VGAE 小实验。

输出：result/vgae_g/report.json，model.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261212
TYPE_N = 45


def node_features(z) -> np.ndarray:
    n = int(z["node_mask"].sum())
    t = z["node_type_id"][:n]
    one = np.zeros((n, TYPE_N), dtype=np.float32)
    one[np.arange(n), np.clip(t, 0, TYPE_N - 1)] = 1.0
    if "node_w_norm" in z.files:
        w = z["node_w_norm"][:n]
        h = z["node_h_norm"][:n]
    else:
        Lb, Hb = float(z["board"][0]), float(z["board"][1])
        w = z["node_w_mm"][:n] / max(Lb, 1e-9)
        h = z["node_h_mm"][:n] / max(Hb, 1e-9)
    return np.concatenate([
        one,
        w[:, None].astype(np.float32),
        h[:, None].astype(np.float32),
        z["node_is_movable"][:n, None].astype(np.float32),
    ], axis=1)


def net_features(z) -> np.ndarray:
    """net 静态特征 3 维：log1p(net_total pads), log1p(G degree), 0。

    不使用 raw x 的 `net_array`（专家最终布局的 net bbox），避免专家几何泄漏。
    """
    k = int(z["net_mask"].sum()) if "net_mask" in z.files else \
        int(max(0, len(z["G_net_ptr"]) - 1))
    if k == 0:
        return np.zeros((0, 3), dtype=np.float32)
    n = int(z["node_mask"].sum()) if "node_mask" in z.files else int(len(z["node_type_id"]))
    if "G" in z.files and getattr(z["G"], "size", 0) > 0:
        G = np.asarray(z["G"], dtype=np.bool_)[:n, :k]
    else:
        ptr = np.asarray(z["G_net_ptr"], dtype=np.int64)
        comp = np.asarray(z["G_component_ids"], dtype=np.int64)
        G = np.zeros((n, k), dtype=np.bool_)
        if len(comp):
            cols = np.repeat(np.arange(k, dtype=np.int64), np.diff(ptr))
            G[comp, cols] = True
    pad_net = np.asarray(z["pad_net_id"], dtype=np.int64)
    if "pad_mask" in z.files:
        pad_net = pad_net[np.asarray(z["pad_mask"], dtype=np.bool_)]
    pad_net = pad_net[(pad_net >= 0) & (pad_net < k)]
    total = np.bincount(pad_net, minlength=k).astype(np.float32)
    deg = G.sum(axis=0).astype(np.float32)
    return np.stack([np.log1p(total), np.log1p(deg),
                     np.zeros((k,), dtype=np.float32)], axis=1).astype(np.float32)


def load_records(paths: List[str]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            n = int(z["node_mask"].sum())
            k = int(z["net_mask"].sum())
            if n == 0 or k == 0:
                continue
            out.append((node_features(z), net_features(z), z["G"][:n, :k].astype(np.bool_)))
    return out


def collate(recs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    n = max(r[0].shape[0] for r in recs)
    k = max(r[1].shape[0] for r in recs)
    b = len(recs)
    xc = torch.zeros((b, n, recs[0][0].shape[1]), dtype=torch.float32)
    xn = torch.zeros((b, k, recs[0][1].shape[1]), dtype=torch.float32)
    a = torch.zeros((b, n, k), dtype=torch.float32)
    mc = torch.zeros((b, n), dtype=torch.bool)
    mn = torch.zeros((b, k), dtype=torch.bool)
    for i, (c, nf, g) in enumerate(recs):
        nc, nk = c.shape[0], nf.shape[0]
        xc[i, :nc] = torch.from_numpy(c)
        xn[i, :nk] = torch.from_numpy(nf)
        a[i, :nc, :nk] = torch.from_numpy(g.astype(np.float32))
        mc[i, :nc] = True
        mn[i, :nk] = True
    return xc, xn, a, mc, mn


class BipartiteVGAE(nn.Module):
    def __init__(self, c_dim: int, n_dim: int, d: int = 32):
        super().__init__()
        self.d = d
        self.fc = nn.Sequential(nn.Linear(c_dim, 64), nn.ReLU(), nn.Linear(64, d))
        self.fn = nn.Sequential(nn.Linear(n_dim, 64), nn.ReLU(), nn.Linear(64, d))
        self.gc = nn.Linear(2 * d, d)
        self.gn = nn.Linear(2 * d, d)
        self.mu_c = nn.Linear(d, d)
        self.lv_c = nn.Linear(d, d)
        self.mu_n = nn.Linear(d, d)
        self.lv_n = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, xc, xn, a, mc, mn):
        hc = F.relu(self.fc(xc)) * mc[..., None]
        hn = F.relu(self.fn(xn)) * mn[..., None]
        for _ in range(2):
            dc = a.sum(dim=2).clamp(min=1.0)
            aggc = torch.bmm(a, hn) / dc[..., None]
            hc = F.relu(self.gc(torch.cat([hc, aggc], dim=-1))) * mc[..., None]
            dn = a.transpose(1, 2).sum(dim=2).clamp(min=1.0)
            aggn = torch.bmm(a.transpose(1, 2), hc) / dn[..., None]
            hn = F.relu(self.gn(torch.cat([hn, aggn], dim=-1))) * mn[..., None]
        muc, lvc = self.mu_c(hc), self.lv_c(hc)
        mun, lvn = self.mu_n(hn), self.lv_n(hn)
        lvc = lvc.clamp(-8, 8)
        lvn = lvn.clamp(-8, 8)
        if self.training:
            zc = muc + torch.randn_like(muc) * torch.exp(0.5 * lvc)
            zn = mun + torch.randn_like(mun) * torch.exp(0.5 * lvn)
        else:
            zc, zn = muc, mun
        zc = zc * mc[..., None]
        zn = zn * mn[..., None]
        logits = torch.einsum("bnd,bkd->bnk", zc, zn) + self.bias
        return logits, (muc, lvc, mc), (mun, lvn, mn), zc, zn


def kl(mu, lv, mask):
    k = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1)
    return (k * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def roc_auc_ap(y: np.ndarray, s: np.ndarray) -> Tuple[float, float]:
    # AUC by rank
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan"), float("nan")
    auc = (ranks[y.astype(bool)].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    # AP
    idx = np.argsort(-s)
    yy = y[idx]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    ap = float((prec * yy).sum() / max(npos, 1))
    return float(auc), ap


def run_eval(model, recs, batch_size: int, pw: float, device: torch.device,
             return_scores: bool = False):
    model.eval()
    losses, ys, ss = [], [], []
    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            batch = recs[i:i + batch_size]
            xc, xn, a, mc, mn = [t.to(device) for t in collate(batch)]
            logits, (muc, lvc, mck), (mun, lvn, mnk), _, _ = model(xc, xn, a, mc, mn)
            mask = mc[:, :, None] & mn[:, None, :]
            rec = F.binary_cross_entropy_with_logits(
                logits[mask], a[mask], pos_weight=torch.tensor([pw], device=device))
            loss = rec + 1e-3 * (kl(muc, lvc, mck) + kl(mun, lvn, mnk))
            losses.append(float(loss.item()))
            ys.append(a[mask].cpu().numpy())
            ss.append(logits[mask].cpu().numpy())
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    auc, apr = roc_auc_ap(y, s)
    if return_scores:
        return float(np.mean(losses)), auc, apr, int(y.sum()), int(len(y)), y, s
    return float(np.mean(losses)), auc, apr, int(y.sum()), int(len(y))


def load_split_indices(split_file: str, files: List[str]):
    with open(split_file, encoding="utf-8") as f:
        d = json.load(f)
    groups = d.get("groups", d)
    by_board = {os.path.basename(p)[:-4]: i for i, p in enumerate(files)}
    out = {}
    for g in ("train", "val", "test"):
        names = groups.get(g, [])
        idx = [by_board[n] for n in names if n in by_board]
        out[g] = idx
    missing = {g: sorted(set(groups.get(g, [])) - set(by_board)) for g in ("train", "val", "test")}
    return out, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join("result", "x_b0_packed", "boards"))
    ap.add_argument("--features", default=os.path.join("result", "repr_quick", "features.npz"))
    ap.add_argument("--split-file", default=None, help="train/val/test 板名清单 JSON")
    ap.add_argument("--out", default=os.path.join("result", "vgae_g"))
    ap.add_argument("--device", default="cpu", help="cpu / cuda / cuda:0")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--train-limit", type=int, default=0, help="0=全部")
    ap.add_argument("--val-limit", type=int, default=0, help="0=全部")
    ap.add_argument("--test-limit", type=int, default=0, help="0=全部")
    ap.add_argument("--val-size", type=int, default=200, help="无 split-file 时从 train 切 val")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU 线程数；0=默认")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="CUDA 空闲显存低于此值则拒绝启动（避免抢占已有进程）")
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA 不可用，拒绝 --device cuda；请先检查 torch/cuda 或改用 --device cpu")
        return 2
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        dev = torch.device(args.device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            free_gb = free_b / (1024 ** 3)
            print(f"device={args.device} {torch.cuda.get_device_name(idx)} "
                  f"count={torch.cuda.device_count()} free={free_gb:.2f}GiB "
                  f"total={total_b / (1024 ** 3):.2f}GiB "
                  f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
            if free_gb < float(args.min_free_gb):
                print(f"空闲显存 {free_gb:.2f}GiB < --min-free-gb {args.min_free_gb} ⇒ 拒绝启动")
                return 2
        except Exception as e:  # 老驱动/无驱动接口
            print(f"device={args.device} {torch.cuda.get_device_name(idx)} "
                  f"count={torch.cuda.device_count()} (mem_get_info 失败: {e})")
    else:
        print(f"device={args.device}")
    device = torch.device(args.device)

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    files = sorted(os.path.join(os.path.abspath(args.src), f)
                   for f in os.listdir(os.path.abspath(args.src)) if f.endswith(".npz"))
    rng = np.random.default_rng(args.seed)
    split_missing = {}
    if args.split_file:
        split, split_missing = load_split_indices(args.split_file, files)
        tr_idx = np.asarray(split["train"], dtype=np.int64)
        va_idx = np.asarray(split["val"], dtype=np.int64)
        te_idx = np.asarray(split["test"], dtype=np.int64)
        rng.shuffle(tr_idx)
        if args.train_limit > 0:
            tr_idx = tr_idx[:args.train_limit]
        if args.val_limit > 0:
            va_idx = va_idx[:args.val_limit]
        if args.test_limit > 0:
            te_idx = te_idx[:args.test_limit]
        train = load_records([files[i] for i in tr_idx])
        val = load_records([files[i] for i in va_idx])
        test = load_records([files[i] for i in te_idx])
        print(f"split-file={args.split_file} missing={ {k: len(v) for k, v in split_missing.items()} }")
    else:
        with np.load(args.features, allow_pickle=False) as z:
            tr_idx, te_idx = z["tr"], z["te"]
        tr_idx = rng.permutation(tr_idx)
        te_idx = rng.permutation(te_idx)
        if args.train_limit > 0:
            tr_idx = tr_idx[:args.train_limit]
        if args.test_limit > 0:
            te_idx = te_idx[:args.test_limit]
        all_train = load_records([files[i] for i in tr_idx])
        test = load_records([files[i] for i in te_idx])
        val_n = min(args.val_size, max(1, len(all_train) // 5))
        perm = rng.permutation(len(all_train))
        val = [all_train[i] for i in perm[:val_n]]
        train = [all_train[i] for i in perm[val_n:]]
    print(f"train records {len(train)} val records {len(val)} test records {len(test)}")

    c_dim = 48
    n_dim = 3
    m = BipartiteVGAE(c_dim, n_dim, args.d).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)

    pos = sum(int(g.sum()) for _, _, g in train)
    tot = sum(g.size for _, _, g in train)
    pw = float(min(10.0, (tot - pos) / max(pos, 1)))
    print(f"train edge density {pos / max(tot, 1):.4f}, pos_weight {pw:.2f}")

    t0 = time.perf_counter()
    history = []
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    stopped = False
    train_order = np.arange(len(train))

    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_order)
        m.train()
        batch_losses = []
        for i in range(0, len(train), args.batch_size):
            recs = [train[j] for j in train_order[i:i + args.batch_size]]
            xc, xn, a, mc, mn = [t.to(device) for t in collate(recs)]
            logits, (muc, lvc, mck), (mun, lvn, mnk), _, _ = m(xc, xn, a, mc, mn)
            mask = mc[:, :, None] & mn[:, None, :]
            rec = F.binary_cross_entropy_with_logits(
                logits[mask], a[mask], pos_weight=torch.tensor([pw], device=device))
            loss = rec + 1e-3 * (kl(muc, lvc, mck) + kl(mun, lvn, mnk))
            opt.zero_grad()
            loss.backward()
            opt.step()
            batch_losses.append(float(loss.item()))
        tr_loss = float(np.mean(batch_losses))
        val_loss, val_auc, val_ap, _, _ = run_eval(m, val, args.batch_size, pw, device)
        improved = val_ap > best_ap + args.min_delta
        if improved:
            best_ap = val_ap
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            wait = 0
        else:
            wait += 1
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "val_auc": val_auc, "val_ap": val_ap,
                        "best_val_ap": best_ap, "wait": wait})
        print(f"epoch {ep:3d}: train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"val_auc={val_auc:.4f} val_ap={val_ap:.4f} best_ap={best_ap:.4f} wait={wait}")
        if wait >= args.patience:
            stopped = True
            print(f"early stop at epoch {ep} (patience={args.patience}, min_delta={args.min_delta})")
            break

    if best_state is not None:
        m.load_state_dict(best_state)
    test_loss, test_auc, test_ap, test_edges, test_pairs, y_te, s_te = run_eval(
        m, test, args.batch_size, pw, device, return_scores=True)
    np.savez_compressed(os.path.join(out, "test_predictions.npz"),
                        y=y_te.astype(np.bool_), logits=s_te.astype(np.float32))
    report = {
        "n_train_boards": len(train), "n_val_boards": len(val), "n_test_boards": len(test),
        "d": args.d, "max_epochs": args.epochs, "epochs_run": len(history),
        "best_epoch": best_epoch, "stopped_early": stopped, "patience": args.patience,
        "min_delta": args.min_delta, "batch_size": args.batch_size,
        "device": str(device), "seed": args.seed, "split_file": args.split_file,
        "split_missing": split_missing,
        "best_val_ap": best_ap,
        "test_loss": test_loss, "test_edges": test_edges, "test_pairs": test_pairs,
        "test_density": test_edges / max(test_pairs, 1),
        "test_auc": test_auc, "test_ap": test_ap,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "model": "component-net bipartite VGAE, 2 rounds, BCE+KL",
    }
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "history.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_auc", "val_ap", "best_val_ap", "wait"])
        wr.writeheader()
        wr.writerows(history)
    torch.save(m.state_dict(), os.path.join(out, "model.pt"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
