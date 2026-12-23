# -*- coding: utf-8 -*-
"""固定 128 维图级瓶颈的二分图 VGAE（2026-12-24 设计）。

结构：
  G(component×signal-net 二分图, 静态) + component 静态属性(48) + net 静态属性(2)
    → 2 轮二分图消息传递 encoder
    → masked mean + masked attention pooling（component 侧 + net 侧）
    → 变分头 μ_g, logσ_g² ∈ R^128 → 重参数化 z_g（eval 取 μ_g）
    → 条件化因子分解 decoder：
         u_i = MLP_c([z_g, Xc_i, slot_emb_c[i]]) ∈ R^32
         v_j = MLP_n([z_g, Xn_j, slot_emb_n[j]]) ∈ R^32
         logits_ij = u_iᵀ v_j / sqrt(32) + b
       以 BCE 重构 G；KL(q(z_g) || N(0,I_128))。
- 固定长度 z_g 直接作为下游统一字段接口中的 G 字段输出（128 维）；
- 不输入 `expert_net` 专家 bbox，避免泄漏；
- 不含动态 node_state（静态 G 字段编码版；state-aware 版本后续另开）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CFG: Dict[str, Any] = {
    "arch": "global_fixedz_v1",
    "c_dim": 48,
    "n_dim": 2,
    "hidden": 32,
    "z_dim": 128,
    "dec_dim": 32,
    "slot_dim": 16,
    "n_slots": 1024,
    "k_slots": 512,
}


class MaskedMeanAttention(nn.Module):
    """masked mean ⊕ masked additive attention pooling：输入 (B,L,D) → (B,2D)。"""

    def __init__(self, dim: int, attn_h: int = 32):
        super().__init__()
        self.W = nn.Linear(dim, attn_h)
        self.w = nn.Linear(attn_h, 1)
        self.U = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.to(h.dtype)
        denom = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (h * mf.unsqueeze(-1)).sum(dim=1) / denom
        score = self.w(torch.tanh(self.W(h))).squeeze(-1)              # (B,L)
        score = score.masked_fill(~mask, -1e9)
        a = torch.softmax(score, dim=1) * mf
        a = a / a.sum(dim=1, keepdim=True).clamp(min=1e-9)
        att = (a.unsqueeze(-1) * self.U(h)).sum(dim=1)
        has = mask.any(dim=1, keepdim=True).to(h.dtype)
        return torch.cat([mean, att * has], dim=1)


class GlobalBipartiteVGAE(nn.Module):
    def __init__(self, c_dim: int = 48, n_dim: int = 2, hidden: int = 32,
                 z_dim: int = 128, dec_dim: int = 32, slot_dim: int = 16,
                 n_slots: int = 1024, k_slots: int = 512, **_: Any):
        super().__init__()
        self.cfg: Dict[str, Any] = {
            "arch": "global_fixedz_v1", "c_dim": int(c_dim), "n_dim": int(n_dim),
            "hidden": int(hidden), "z_dim": int(z_dim), "dec_dim": int(dec_dim),
            "slot_dim": int(slot_dim), "n_slots": int(n_slots), "k_slots": int(k_slots),
        }
        self.c_dim, self.n_dim = int(c_dim), int(n_dim)
        self.d = int(hidden)
        self.z_dim = int(z_dim)
        self.dec_dim = int(dec_dim)
        self.n_slots, self.k_slots = int(n_slots), int(k_slots)

        self.fc = nn.Sequential(nn.Linear(self.c_dim, 64), nn.ReLU(), nn.Linear(64, self.d))
        self.fn = nn.Sequential(nn.Linear(self.n_dim, 64), nn.ReLU(), nn.Linear(64, self.d))
        self.gc = nn.Linear(2 * self.d, self.d)
        self.gn = nn.Linear(2 * self.d, self.d)
        self.pool_c = MaskedMeanAttention(self.d)
        self.pool_n = MaskedMeanAttention(self.d)
        self.mu_g = nn.Linear(4 * self.d, self.z_dim)
        self.lv_g = nn.Linear(4 * self.d, self.z_dim)

        self.slot_c = nn.Embedding(self.n_slots, int(slot_dim))
        self.slot_n = nn.Embedding(self.k_slots, int(slot_dim))
        self.dec_c = nn.Sequential(
            nn.Linear(self.z_dim + self.c_dim + int(slot_dim), 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, self.dec_dim))
        self.dec_n = nn.Sequential(
            nn.Linear(self.z_dim + self.n_dim + int(slot_dim), 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, self.dec_dim))
        self.bias = nn.Parameter(torch.zeros(1))

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "GlobalBipartiteVGAE":
        return cls(**{k: cfg[k] for k in DEFAULT_CFG if k in cfg})

    def _encode_pool(self, xc: torch.Tensor, xn: torch.Tensor, adj: torch.Tensor,
                     node_mask: torch.Tensor, net_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = adj.to(torch.float32)
        nm = node_mask.to(torch.float32)
        km = net_mask.to(torch.float32)
        hc = F.relu(self.fc(xc)) * nm.unsqueeze(-1)
        hn = F.relu(self.fn(xn)) * km.unsqueeze(-1)
        for _ in range(2):
            dc = a.sum(dim=2, keepdim=True).clamp(min=1.0)             # (B,N,1)
            aggc = torch.bmm(a, hn) / dc
            hc = F.relu(self.gc(torch.cat([hc, aggc], dim=-1))) * nm.unsqueeze(-1)
            dn = a.transpose(1, 2).sum(dim=2, keepdim=True).clamp(min=1.0)  # (B,K,1)
            aggn = torch.bmm(a.transpose(1, 2), hc) / dn
            hn = F.relu(self.gn(torch.cat([hn, aggn], dim=-1))) * km.unsqueeze(-1)
        pc = self.pool_c(hc, node_mask)       # (B,2d)
        pn = self.pool_n(hn, net_mask)        # (B,2d)
        return pc, pn

    def _params(self, xc, xn, adj, node_mask, net_mask):
        pc, pn = self._encode_pool(xc, xn, adj, node_mask, net_mask)
        pooled = torch.cat([pc, pn], dim=1)   # 4d = 128 when d=32
        mu = self.mu_g(pooled)
        lv = self.lv_g(pooled).clamp(-8.0, 8.0)
        return mu, lv

    def encode_z(self, xc: torch.Tensor, xn: torch.Tensor, adj: torch.Tensor,
                 node_mask: torch.Tensor, net_mask: torch.Tensor) -> torch.Tensor:
        """确定性 eval 编码：返回固定 z_dim 的 μ_g。"""
        mu, _lv = self._params(xc, xn, adj, node_mask, net_mask)
        return mu

    def _decode(self, zg: torch.Tensor, xc: torch.Tensor, xn: torch.Tensor,
                node_mask: torch.Tensor, net_mask: torch.Tensor):
        B, N, _ = xc.shape
        K = xn.shape[1]
        if N == 0 or K == 0:
            logits = torch.zeros((B, N, K), dtype=xc.dtype, device=xc.device)
            return logits, node_mask[:, :, None] & net_mask[:, None, :]
        zrep_c = zg.unsqueeze(1).expand(-1, N, -1)
        zrep_n = zg.unsqueeze(1).expand(-1, K, -1)
        sc = self.slot_c.weight[:N].unsqueeze(0).expand(B, -1, -1)
        sn = self.slot_n.weight[:K].unsqueeze(0).expand(B, -1, -1)
        u = self.dec_c(torch.cat([zrep_c, xc, sc], dim=-1))
        v = self.dec_n(torch.cat([zrep_n, xn, sn], dim=-1))
        logits = torch.einsum("bnd,bkd->bnk", u, v) / math.sqrt(self.dec_dim) + self.bias
        return logits, node_mask[:, :, None] & net_mask[:, None, :]

    def forward(self, xc: torch.Tensor, xn: torch.Tensor, adj: torch.Tensor,
                node_mask: torch.Tensor, net_mask: torch.Tensor,
                sample: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        mu, lv = self._params(xc, xn, adj, node_mask, net_mask)
        do_sample = self.training if sample is None else bool(sample)
        if do_sample:
            zg = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            zg = mu
        logits, edge_mask = self._decode(zg, xc, xn, node_mask, net_mask)
        return {"logits": logits, "edge_mask": edge_mask, "mu": mu,
                "lv": lv, "z": zg}


def kl_gaussian(mu: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
    """每样本 KL(N(mu,diag(exp(lv))) || N(0,I))，返回 (B,)。"""
    return -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).sum(dim=-1)
