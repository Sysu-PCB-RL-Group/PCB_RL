# -*- coding: utf-8 -*-
"""固定 128 维图级瓶颈的二分图 VGAE（2026-12-24 v2：离散 type embedding + slot 编码输入）。

输入（x schema v2 静态字段；不使用 one-hot45）：
  - component:
      node_type_id (N,) int 类别 → learnable embedding(type_n=45, type_dim=8)
      node_attr (N,3) = [w_mm/L, h_mm/H, is_movable]
      encoder slot embedding: N_slots×slot_enc_dim（独立于 decoder slot；按节点顺序 i）
  - net:
      net_feat (K,2) = [log1p(net_total), log1p(net_deg)]
      encoder slot embedding: K_slots×slot_enc_dim（按 net 顺序 j）
  - G (N×K binary bipartite adjacency)
  - node_mask (N), net_mask (K)

结构：
  2 轮二分图消息传递 encoder
    → masked mean + masked attention pooling（component/net 两侧）
    → 变分头 μ_g, logσ_g² ∈ R^128 → 重采样 z_g（eval 取 μ_g）
    → 条件化因子分解 decoder：
         component 特征: [type_emb(8), w/h/movable(3)] + decoder slot emb(16)
         u_i = MLP_c([z_g, type_emb_i, node_attr_i, slot_c[i]]) ∈ R^32
         v_j = MLP_n([z_g, net_feat_j, slot_n[j]]) ∈ R^32
         logits_ij = u_iᵀ v_j / sqrt(32) + b
    BCE(有效边) + β KL(q(z_g)||N(0,I_128))。
- Decoder 使用静态属性 + slot identity，不读 encoder hidden / G 本身；
- 不输入 expert_net 专家 bbox，避免泄漏；
- 不含动态 node_state / 当前 net_array / spatial（静态 G 字段编码版；state-aware 版本另开）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CFG: Dict[str, Any] = {
    "arch": "global_fixedz_v2",
    "type_n": 45,
    "type_dim": 8,
    "attr_dim": 3,
    "n_dim": 2,
    "slot_enc_dim": 8,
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
    def __init__(self, type_n: int = 45, type_dim: int = 8, attr_dim: int = 3,
                 n_dim: int = 2, slot_enc_dim: int = 8, hidden: int = 32,
                 z_dim: int = 128, dec_dim: int = 32, slot_dim: int = 16,
                 n_slots: int = 1024, k_slots: int = 512, **_: Any):
        super().__init__()
        self.cfg = {
            "arch": "global_fixedz_v2", "type_n": int(type_n),
            "type_dim": int(type_dim), "attr_dim": int(attr_dim),
            "n_dim": int(n_dim), "slot_enc_dim": int(slot_enc_dim),
            "hidden": int(hidden), "z_dim": int(z_dim), "dec_dim": int(dec_dim),
            "slot_dim": int(slot_dim), "n_slots": int(n_slots),
            "k_slots": int(k_slots),
        }
        self.type_n, self.type_dim = int(type_n), int(type_dim)
        self.attr_dim, self.n_dim = int(attr_dim), int(n_dim)
        self.slot_enc_dim = int(slot_enc_dim)
        self.d, self.z_dim, self.dec_dim = int(hidden), int(z_dim), int(dec_dim)
        self.slot_dim = int(slot_dim)
        self.n_slots, self.k_slots = int(n_slots), int(k_slots)

        # ---- 离散 int → learnable embedding（替代 one-hot45）----
        self.type_emb = nn.Embedding(self.type_n, self.type_dim)
        nn.init.normal_(self.type_emb.weight, mean=0.0, std=0.02)

        # ---- encoder 侧 slot/instance embeddings（独立于 decoder slot）----
        self.enc_slot_c = nn.Embedding(self.n_slots, self.slot_enc_dim)
        self.enc_slot_n = nn.Embedding(self.k_slots, self.slot_enc_dim)
        nn.init.normal_(self.enc_slot_c.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.enc_slot_n.weight, mean=0.0, std=0.02)

        c_in = self.type_dim + self.slot_enc_dim + self.attr_dim       # 8+8+3=19
        n_in = self.n_dim + self.slot_enc_dim                          # 2+8=10
        self.fc = nn.Sequential(nn.Linear(c_in, 64), nn.ReLU(), nn.Linear(64, self.d))
        self.fn = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, self.d))
        self.gc = nn.Linear(2 * self.d, self.d)
        self.gn = nn.Linear(2 * self.d, self.d)
        self.pool_c = MaskedMeanAttention(self.d)
        self.pool_n = MaskedMeanAttention(self.d)
        self.mu_g = nn.Linear(4 * self.d, self.z_dim)
        self.lv_g = nn.Linear(4 * self.d, self.z_dim)

        # ---- decoder slot embeddings ----
        self.slot_c = nn.Embedding(self.n_slots, self.slot_dim)
        self.slot_n = nn.Embedding(self.k_slots, self.slot_dim)
        nn.init.normal_(self.slot_c.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_n.weight, mean=0.0, std=0.02)
        self.dec_c = nn.Sequential(
            nn.Linear(self.z_dim + self.type_dim + self.attr_dim + self.slot_dim, 128),
            nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, self.dec_dim))
        self.dec_n = nn.Sequential(
            nn.Linear(self.z_dim + self.n_dim + self.slot_dim, 128),
            nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, self.dec_dim))
        self.bias = nn.Parameter(torch.zeros(1))

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "GlobalBipartiteVGAE":
        return cls(**{k: cfg[k] for k in DEFAULT_CFG if k in cfg})

    def _check_slots(self, n_max: int, k_max: int) -> None:
        if n_max > self.n_slots or k_max > self.k_slots:
            raise ValueError(f"slot 表不足：N={n_max}/{self.n_slots} K={k_max}/{self.k_slots}")

    def _build_static(self, node_type_id: torch.Tensor, node_attr: torch.Tensor,
                      xnet: torch.Tensor):
        """返回 (type_emb, xc_enc, xn_enc)。"""
        B, N = node_type_id.shape
        K = xnet.shape[1]
        self._check_slots(N, K)
        t = node_type_id.long().clamp(0, self.type_n - 1)
        te = self.type_emb(t)                                   # (B,N,type_dim)
        enc_sc = self.enc_slot_c.weight[:N].unsqueeze(0).expand(B, -1, -1)
        enc_sn = self.enc_slot_n.weight[:K].unsqueeze(0).expand(B, -1, -1)
        xc_enc = torch.cat([te, enc_sc, node_attr], dim=-1)     # 19
        xn_enc = torch.cat([xnet, enc_sn], dim=-1)              # 10
        return te, xc_enc, xn_enc

    def _encode_pool(self, xc_enc: torch.Tensor, xn_enc: torch.Tensor, adj: torch.Tensor,
                     node_mask: torch.Tensor, net_mask: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
        a = adj.to(torch.float32)
        nm = node_mask.to(torch.float32)
        km = net_mask.to(torch.float32)
        hc = F.relu(self.fc(xc_enc)) * nm.unsqueeze(-1)
        hn = F.relu(self.fn(xn_enc)) * km.unsqueeze(-1)
        for _ in range(2):
            dc = a.sum(dim=2, keepdim=True).clamp(min=1.0)             # (B,N,1) per component
            aggc = torch.bmm(a, hn) / dc
            hc = F.relu(self.gc(torch.cat([hc, aggc], dim=-1))) * nm.unsqueeze(-1)
            dn = a.transpose(1, 2).sum(dim=2, keepdim=True).clamp(min=1.0)  # (B,K,1) per net
            aggn = torch.bmm(a.transpose(1, 2), hc) / dn
            hn = F.relu(self.gn(torch.cat([hn, aggn], dim=-1))) * km.unsqueeze(-1)
        pc = self.pool_c(hc, node_mask)
        pn = self.pool_n(hn, net_mask)
        return pc, pn

    def _params(self, node_type_id: torch.Tensor, node_attr: torch.Tensor,
                xnet: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor,
                net_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _te, xc_enc, xn_enc = self._build_static(node_type_id, node_attr, xnet)
        pc, pn = self._encode_pool(xc_enc, xn_enc, adj, node_mask, net_mask)
        pooled = torch.cat([pc, pn], dim=1)   # 4d = 128 when d=32
        mu = self.mu_g(pooled)
        lv = self.lv_g(pooled).clamp(-8.0, 8.0)
        return mu, lv

    def encode_z(self, node_type_id: torch.Tensor, node_attr: torch.Tensor,
                 xnet: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor,
                 net_mask: torch.Tensor) -> torch.Tensor:
        """确定性 eval 编码：返回固定 z_dim 的 μ_g。"""
        mu, _lv = self._params(node_type_id, node_attr, xnet, adj, node_mask, net_mask)
        return mu

    def _decode(self, zg: torch.Tensor, te: torch.Tensor, node_attr: torch.Tensor,
                xnet: torch.Tensor, node_mask: torch.Tensor, net_mask: torch.Tensor):
        B, N, _ = te.shape
        K = xnet.shape[1]
        if N == 0 or K == 0:
            logits = torch.zeros((B, N, K), dtype=te.dtype, device=te.device)
            return logits, node_mask[:, :, None] & net_mask[:, None, :]
        zrep_c = zg.unsqueeze(1).expand(-1, N, -1)
        zrep_n = zg.unsqueeze(1).expand(-1, K, -1)
        sc = self.slot_c.weight[:N].unsqueeze(0).expand(B, -1, -1)
        sn = self.slot_n.weight[:K].unsqueeze(0).expand(B, -1, -1)
        u = self.dec_c(torch.cat([zrep_c, te, node_attr, sc], dim=-1))
        v = self.dec_n(torch.cat([zrep_n, xnet, sn], dim=-1))
        logits = torch.einsum("bnd,bkd->bnk", u, v) / math.sqrt(self.dec_dim) + self.bias
        return logits, node_mask[:, :, None] & net_mask[:, None, :]

    def forward(self, node_type_id: torch.Tensor, node_attr: torch.Tensor,
                xnet: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor,
                net_mask: torch.Tensor,
                sample: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        te, xc_enc, xn_enc = self._build_static(node_type_id, node_attr, xnet)
        pc, pn = self._encode_pool(xc_enc, xn_enc, adj, node_mask, net_mask)
        pooled = torch.cat([pc, pn], dim=1)
        mu = self.mu_g(pooled)
        lv = self.lv_g(pooled).clamp(-8.0, 8.0)
        do_sample = self.training if sample is None else bool(sample)
        if do_sample:
            zg = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            zg = mu
        logits, edge_mask = self._decode(zg, te, node_attr, xnet, node_mask, net_mask)
        return {"logits": logits, "edge_mask": edge_mask, "mu": mu,
                "lv": lv, "z": zg}


def kl_gaussian(mu: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
    """每样本 KL(N(mu,diag(exp(lv))) || N(0,I))，返回 (B,)。"""
    return -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).sum(dim=-1)
