# -*- coding: utf-8 -*-
"""在 G 上对比：确定性二部 AE 与 MoCo（component 小幅移动增强）。

输出：result/ae_g, result/moco_g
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
# feature layout: type one-hot 45, w, h, movable, x, y
X_COL = 48
Y_COL = 49


def node_features(z) -> np.ndarray:
    n = int(z["node_mask"].sum())
    t = z["node_type_id"][:n]
    one = np.zeros((n, TYPE_N), dtype=np.float32)
    one[np.arange(n), np.clip(t, 0, TYPE_N - 1)] = 1.0
    ns = z["node_state"][:n]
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
        ns[:, 1:3],
    ], axis=1).astype(np.float32)


def net_features(z) -> np.ndarray:
    k = int(z["net_mask"].sum())
    a = z["net_array"][:k].astype(np.float32)
    if k == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack([np.log1p(a[:, 0]), a[:, 1], a[:, 2]], axis=1).astype(np.float32)


def load_records(paths: List[str]):
    out = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            n = int(z["node_mask"].sum())
            k = int(z["net_mask"].sum())
            if n == 0 or k == 0:
                continue
            out.append((node_features(z), net_features(z), z["G"][:n, :k].astype(np.bool_)))
    return out


def collate(recs):
    n = max(r[0].shape[0] for r in recs)
    k = max(r[1].shape[0] for r in recs)
    b = len(recs)
    xc = torch.zeros((b, n, 50), dtype=torch.float32)
    xn = torch.zeros((b, k, 3), dtype=torch.float32)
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


class BipartiteEncoder(nn.Module):
    def __init__(self, c_dim: int = 50, n_dim: int = 3, d: int = 32):
        super().__init__()
        self.d = d
        self.fc = nn.Sequential(nn.Linear(c_dim, 64), nn.ReLU(), nn.Linear(64, d))
        self.fn = nn.Sequential(nn.Linear(n_dim, 64), nn.ReLU(), nn.Linear(64, d))
        self.gc = nn.Linear(2 * d, d)
        self.gn = nn.Linear(2 * d, d)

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
        return hc, hn


class BipartiteAE(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.enc = BipartiteEncoder(d=d)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, xc, xn, a, mc, mn):
        zc, zn = self.enc(xc, xn, a, mc, mn)
        logits = torch.einsum("bnd,bkd->bnk", zc, zn) + self.bias
        return logits, zc, zn


def batch_edge_loss(logits, a, mask, pw):
    return F.binary_cross_entropy_with_logits(logits[mask], a[mask],
                                              pos_weight=torch.tensor([pw]))


def roc_auc_ap(y: np.ndarray, s: np.ndarray) -> Tuple[float, float]:
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan"), float("nan")
    auc = (ranks[y.astype(bool)].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    idx = np.argsort(-s)
    yy = y[idx]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    ap = float((prec * yy).sum() / max(npos, 1))
    return float(auc), ap


def eval_model(fn, recs, batch_size: int):
    ys, ss = [], []
    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            batch = recs[i:i + batch_size]
            xc, xn, a, mc, mn = collate(batch)
            logits = fn(xc, xn, a, mc, mn)
            mask = mc[:, :, None] & mn[:, None, :]
            ys.append(a[mask].cpu().numpy())
            ss.append(logits[mask].cpu().numpy())
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    auc, ap = roc_auc_ap(y, s)
    return auc, ap, int(y.sum()), int(len(y))


def train_ae(train, val, test, epochs=100, patience=10, batch_size=32, d=32):
    torch.manual_seed(SEED)
    m = BipartiteAE(d)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    pos = sum(int(g.sum()) for _, _, g in train)
    tot = sum(g.size for _, _, g in train)
    pw = float(min(10.0, (tot - pos) / max(pos, 1)))
    rng = np.random.default_rng(SEED)
    best_ap = -1.0
    best_ep = 0
    best_state = None
    wait = 0
    hist = []
    t0 = time.perf_counter()
    order = np.arange(len(train))
    for ep in range(1, epochs + 1):
        rng.shuffle(order)
        m.train()
        losses = []
        for i in range(0, len(train), batch_size):
            recs = [train[j] for j in order[i:i + batch_size]]
            xc, xn, a, mc, mn = collate(recs)
            logits, _, _ = m(xc, xn, a, mc, mn)
            mask = mc[:, :, None] & mn[:, None, :]
            loss = batch_edge_loss(logits, a, mask, pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        # val AP
        m.eval()
        _, val_ap, _, _ = eval_model(lambda xc, xn, a, mc, mn: m(xc, xn, a, mc, mn)[0],
                                     val, batch_size)
        val_loss = float(np.mean(losses))
        improved = val_ap > best_ap + 1e-3
        if improved:
            best_ap, best_ep = val_ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            wait = 0
        else:
            wait += 1
        hist.append({"epoch": ep, "train_loss": val_loss, "val_ap": val_ap, "best_val_ap": best_ap})
        print(f"AE ep {ep:3d}: loss={val_loss:.4f} val_ap={val_ap:.4f} best={best_ap:.4f} wait={wait}")
        if wait >= patience:
            print(f"AE early stop at {ep}, best {best_ep}")
            break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    test_auc, test_ap, test_e, test_p = eval_model(lambda xc, xn, a, mc, mn: m(xc, xn, a, mc, mn)[0],
                                                   test, batch_size)
    report = {"method": "deterministic bipartite AE", "d": d, "epochs_run": len(hist),
              "best_epoch": best_ep, "best_val_ap": best_ap, "stopped_early": wait >= patience,
              "test_auc": test_auc, "test_ap": test_ap, "test_edges": test_e, "test_pairs": test_p,
              "test_density": test_e / max(test_p, 1), "elapsed_s": round(time.perf_counter() - t0, 2)}
    return m, report, hist


def augment_view(xc: torch.Tensor, xn: torch.Tensor, a: torch.Tensor,
                 mc: torch.Tensor, mn: torch.Tensor, sigma: float,
                 edge_drop: float, feat_drop: float):
    """增强视图：位置小幅扰动 + feature dropout + edge dropout。"""
    out_xc = xc.clone()
    out_xn = xn.clone()
    out_a = a.clone()
    noise = torch.randn_like(out_xc[:, :, X_COL:Y_COL + 1]) * float(sigma)
    out_xc[:, :, X_COL:Y_COL + 1] = torch.clamp(out_xc[:, :, X_COL:Y_COL + 1] + noise, 0.0, 1.0)
    out_xc[:, :, X_COL:Y_COL + 1] *= mc[..., None].float()
    # component / net feature dropout
    out_xc *= (torch.rand_like(out_xc) > feat_drop).float()
    out_xn *= (torch.rand_like(out_xn) > feat_drop).float()
    # edge dropout：只影响真实边，padding 仍为 0
    out_a *= (torch.rand_like(out_a) > edge_drop).float()
    out_a *= (mc[:, :, None] & mn[:, None, :]).float()
    return out_xc, out_xn, out_a


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class MoCo(nn.Module):
    def __init__(self, d: int = 32, queue_size: int = 512, momentum: float = 0.999, temp: float = 0.2):
        super().__init__()
        self.q = BipartiteEncoder(d=d)
        self.k = BipartiteEncoder(d=d)
        self.k.load_state_dict(self.q.state_dict())
        for p in self.k.parameters():
            p.requires_grad = False
        self.q_proj = ProjectionHead(2 * d, out_dim=32)
        self.k_proj = ProjectionHead(2 * d, out_dim=32)
        self.k_proj.load_state_dict(self.q_proj.state_dict())
        for p in self.k_proj.parameters():
            p.requires_grad = False
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, 32), dim=1))
        self.queue_size = queue_size
        self.ptr = 0
        self.momentum = momentum
        self.temp = temp

    @staticmethod
    def graph_token(zc, zn, mc, mn):
        c = (zc * mc.float()[..., None]).sum(1) / mc.float().sum(1, keepdim=True).clamp(min=1)
        n = (zn * mn.float()[..., None]).sum(1) / mn.float().sum(1, keepdim=True).clamp(min=1)
        return torch.cat([c, n], dim=1)

    def forward_q(self, xc, xn, a, mc, mn):
        zc, zn = self.q(xc, xn, a, mc, mn)
        return zc, zn, self.q_proj(self.graph_token(zc, zn, mc, mn))

    @torch.no_grad()
    def forward_k(self, xc, xn, a, mc, mn):
        zc, zn = self.k(xc, xn, a, mc, mn)
        return self.k_proj(self.graph_token(zc, zn, mc, mn))

    @torch.no_grad()
    def update(self, k):
        b = k.shape[0]
        if self.ptr + b <= self.queue_size:
            self.queue[self.ptr:self.ptr + b] = k
        else:
            cut = self.queue_size - self.ptr
            self.queue[self.ptr:] = k[:cut]
            self.queue[:b - cut] = k[cut:]
        self.ptr = (self.ptr + b) % self.queue_size
        for pq, pk in zip(self.q.parameters(), self.k.parameters()):
            pk.data = self.momentum * pk.data + (1 - self.momentum) * pq.data
        for pq, pk in zip(self.q_proj.parameters(), self.k_proj.parameters()):
            pk.data = self.momentum * pk.data + (1 - self.momentum) * pq.data


def train_moco(train, test, epochs=100, batch_size=64, d=32, queue_size=512,
               temp=0.2, sigma=0.01, edge_drop=0.1, feat_drop=0.1,
               do_downstream=True):
    torch.manual_seed(SEED)
    m = MoCo(d=d, queue_size=queue_size, temp=temp)
    opt = torch.optim.Adam(list(m.q.parameters()) + list(m.q_proj.parameters()), lr=3e-3)
    rng = np.random.default_rng(SEED)
    hist = []
    t0 = time.perf_counter()
    order = np.arange(len(train))
    for ep in range(1, epochs + 1):
        rng.shuffle(order)
        m.q.train()
        m.q_proj.train()
        losses = []
        for i in range(0, len(train), batch_size):
            recs = [train[j] for j in order[i:i + batch_size]]
            xc, xn, a, mc, mn = collate(recs)
            xc1, xn1, a1 = augment_view(xc, xn, a, mc, mn, sigma, edge_drop, feat_drop)
            xc2, xn2, a2 = augment_view(xc, xn, a, mc, mn, sigma, edge_drop, feat_drop)
            zc, zn, q = m.forward_q(xc1, xn1, a1, mc, mn)
            with torch.no_grad():
                k = m.forward_k(xc2, xn2, a2, mc, mn)
            l_pos = (q * k).sum(1, keepdim=True)
            l_neg = q @ m.queue.T
            logits = torch.cat([l_pos, l_neg], dim=1) / m.temp
            labels = torch.zeros(len(q), dtype=torch.long)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            m.update(k)
            losses.append(float(loss.item()))
        hist.append({"epoch": ep, "loss": float(np.mean(losses))})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"MoCo ep {ep:3d}: loss={np.mean(losses):.4f}")

    dec = None
    report = {
        "method": "MoCo graph-level, enhanced augmentation",
        "d": d, "epochs": epochs, "batch_size": batch_size,
        "queue_size": queue_size, "temperature": temp,
        "shift_sigma_norm": sigma, "edge_drop": edge_drop, "feat_drop": feat_drop,
        "loss_first": hist[0]["loss"], "final_loss": hist[-1]["loss"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if do_downstream:
        m.q.eval()
        class Bilinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.W = nn.Parameter(torch.eye(d) * 0.1)
                self.b = nn.Parameter(torch.zeros(1))

            def forward(self, zc, zn):
                return torch.einsum("bnd,de,bke->bnk", zc, self.W, zn) + self.b

        dec = Bilinear()
        dopt = torch.optim.Adam(dec.parameters(), lr=1e-2)
        for ep in range(20):
            idx = np.arange(len(train))
            rng.shuffle(idx)
            for i in range(0, len(train), batch_size):
                recs = [train[j] for j in idx[i:i + batch_size]]
                xc, xn, a, mc, mn = collate(recs)
                with torch.no_grad():
                    zc, zn = m.q(xc, xn, a, mc, mn)
                logits = dec(zc, zn)
                mask = mc[:, :, None] & mn[:, None, :]
                loss = batch_edge_loss(logits, a, mask, 10.0)
                dopt.zero_grad()
                loss.backward()
                dopt.step()
        dec.eval()
        ys, ss = [], []
        with torch.no_grad():
            for i in range(0, len(test), batch_size):
                recs = test[i:i + batch_size]
                xc, xn, a, mc, mn = collate(recs)
                zc, zn = m.q(xc, xn, a, mc, mn)
                logits = dec(zc, zn)
                mask = mc[:, :, None] & mn[:, None, :]
                ys.append(a[mask].cpu().numpy())
                ss.append(logits[mask].cpu().numpy())
        y = np.concatenate(ys)
        s = np.concatenate(ss)
        auc, ap = roc_auc_ap(y, s)
        report.update({"frozen_encoder_edge_decoder_auc": auc,
                       "frozen_encoder_edge_decoder_ap": ap,
                       "test_edges": int(y.sum()), "test_pairs": int(len(y)),
                       "test_density": float(y.mean())})
    return m, dec, report, hist


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join("result", "x_b0_packed", "boards"))
    ap.add_argument("--features", default=os.path.join("result", "repr_quick", "features.npz"))
    ap.add_argument("--out-root", default=os.path.join("result"))
    ap.add_argument("--ae-epochs", type=int, default=100)
    ap.add_argument("--ae-patience", type=int, default=10)
    ap.add_argument("--moco-epochs", type=int, default=200)
    ap.add_argument("--moco-sigma", type=float, default=0.01)
    ap.add_argument("--edge-drop", type=float, default=0.10)
    ap.add_argument("--feat-drop", type=float, default=0.10)
    ap.add_argument("--moco-out", default=os.path.join("result", "moco_g"))
    ap.add_argument("--skip-ae", action="store_true")
    ap.add_argument("--skip-downstream", action="store_true")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".npz"))
    with np.load(args.features, allow_pickle=False) as z:
        tr_idx, te_idx = z["tr"], z["te"]
    rng = np.random.default_rng(SEED)
    tr_idx = rng.permutation(tr_idx)
    te_idx = rng.permutation(te_idx)
    all_train = load_records([files[i] for i in tr_idx])
    test = load_records([files[i] for i in te_idx])
    val_n = min(200, max(1, len(all_train) // 5))
    perm = rng.permutation(len(all_train))
    val = [all_train[i] for i in perm[:val_n]]
    train = [all_train[i] for i in perm[val_n:]]
    print(f"train {len(train)} val {len(val)} test {len(test)}")

    if not args.skip_ae:
        ae_dir = os.path.join(args.out_root, "ae_g")
        os.makedirs(ae_dir, exist_ok=True)
        ae, ae_rep, ae_hist = train_ae(train, val, test, epochs=args.ae_epochs,
                                       patience=args.ae_patience)
        with open(os.path.join(ae_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump(ae_rep, f, ensure_ascii=False, indent=2)
        with open(os.path.join(ae_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(ae_hist, f, ensure_ascii=False, indent=2)
        torch.save(ae.state_dict(), os.path.join(ae_dir, "model.pt"))
        print("AE report:", json.dumps(ae_rep, ensure_ascii=False, indent=2))

    moco_dir = os.path.abspath(args.moco_out)
    os.makedirs(moco_dir, exist_ok=True)
    moco, dec, mo_rep, mo_hist = train_moco(
        train, test, epochs=args.moco_epochs, sigma=args.moco_sigma,
        edge_drop=args.edge_drop, feat_drop=args.feat_drop,
        do_downstream=not args.skip_downstream)
    with open(os.path.join(moco_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(mo_rep, f, ensure_ascii=False, indent=2)
    with open(os.path.join(moco_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(mo_hist, f, ensure_ascii=False, indent=2)
    state = {"q_encoder": moco.q.state_dict(), "q_proj": moco.q_proj.state_dict()}
    if dec is not None:
        state["decoder"] = dec.state_dict()
    torch.save(state, os.path.join(moco_dir, "model.pt"))
    print("MoCo report:", json.dumps(mo_rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
