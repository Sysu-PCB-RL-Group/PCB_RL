# -*- coding: utf-8 -*-
"""基线下游分类器（raw-x 字段编码版）与统一字段接口。

设计（2026-12-24 Owner 定案）：
- 基线 = 只用当前状态 raw x（不用任何预训练 encoder）+ 标准预处理；
- 每个变长/高维字段用神经 encoder 编码为固定 128 维；原始维度 <10 的定长字段
  （如 board [L,H] 2 维）直接归一化后接入，不训练小网络；
- 所有字段编码输出 concat → 同一个简单二分类 MLP（输出 1 个 logit + BCEWithLogits）；
- 消融：把对应字段的编码输出整段置零（占位保留，分类器输入维度不变）；
- G 字段：baseline 用 masked 行/列 MLP + pooling → 128；后续 VGAE/AE/... 直接
  替换为同维 128 的 G 字段输出（`g_encoder="vgae"` 时模型消费外部 g_vgae）。
- node 字段：离散 node_type_id 用 embedding(8)，节点实例槽位用独立 slot_emb(8)，
  二者均并入 node encoder 内部输入（28 维/node），不单独做字段。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TYPE_N = 45
FIELD_DIM = 128
GRID = 200
COARSE = 20

FIELD_NAMES = ("node", "pad", "net", "g", "sp_occ", "sp_cov", "sp_center", "sp_coarse", "board")


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """h: (B,L,D), mask: (B,L) bool → cat(masked mean, masked max) : (B,2D)。"""
    if h.shape[1] == 0:
        return h.new_zeros((h.shape[0], 2 * h.shape[2]))
    mf = mask.to(h.dtype)
    denom = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (h * mf.unsqueeze(-1)).sum(dim=1) / denom
    hm = h.masked_fill(~mask.unsqueeze(-1), -1e9)
    mx = hm.max(dim=1).values
    mx = torch.where(mask.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


class NodeFieldEncoder(nn.Module):
    """component 字段：type embedding(8) + 独立 slot 身份 embedding(8)
    + w/h/movable(3) + node_state(9) = 28 维/node → 共享 MLP(64→64) → masked mean+max → 128。

    - 离散 int `node_type_id` 用可学习 embedding（45×8），不把类别编号当连续数；
    - 节点实例/槽位身份用**独立**的 `slot_emb` 表（N_slots×8，按 x 内 canonical 顺序 0..N-1），
      在 node encoder 内部与属性/状态拼接，而不是另做一个板级字段（这样能表达“哪个
      slot 处于什么状态”，同类元件互换状态时输出会变化）；
    - padding 槽位靠 node_mask 屏蔽。
    """

    def __init__(self, out_dim: int = FIELD_DIM, n_slots: int = 1024,
                 type_dim: int = 8, slot_dim: int = 8):
        super().__init__()
        self.n_slots = int(n_slots)
        self.type_dim = int(type_dim)
        self.slot_dim = int(slot_dim)
        self.input_dim = self.type_dim + self.slot_dim + 3 + 9   # 28
        self.type_emb = nn.Embedding(TYPE_N, self.type_dim)
        nn.init.normal_(self.type_emb.weight, mean=0.0, std=0.02)
        self.slot_emb = nn.Embedding(self.n_slots, self.slot_dim)
        nn.init.normal_(self.slot_emb.weight, mean=0.0, std=0.02)
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 64), nn.ReLU(), nn.Linear(64, 64))
        # mean(64)+max(64) = 128；若 out_dim != 128 再投影
        self.proj = nn.Identity() if out_dim == 128 else nn.Linear(128, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        nt = b["node_type_id"].long()
        B, N = nt.shape
        if N > self.n_slots:
            raise ValueError(f"node 数 {N} 超出 slot_emb 槽位 {self.n_slots}")
        t = nt.clamp(0, TYPE_N - 1)
        te = self.type_emb(t)                                  # (B,N,type_dim)
        slot_idx = torch.arange(N, device=nt.device, dtype=torch.long)
        se = self.slot_emb(slot_idx).unsqueeze(0).expand(B, -1, -1)  # (B,N,slot_dim)
        x = torch.cat([
            te,
            se,
            b["node_w"].unsqueeze(-1),
            b["node_h"].unsqueeze(-1),
            b["node_movable"].unsqueeze(-1),
            b["node_state"],
        ], dim=-1)
        h = self.mlp(x)
        return self.proj(_masked_mean_max(h, b["node_mask"]))


class PadFieldEncoder(nn.Module):
    """pad 字段（10 维/ pad）：归一化局部 x/y/w/h + layer one-hot + placed + 全局 x/y → 128。"""

    def __init__(self, out_dim: int = FIELD_DIM):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64))
        self.proj = nn.Identity() if out_dim == 128 else nn.Linear(128, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        h = self.mlp(b["pad_feat"])
        return self.proj(_masked_mean_max(h, b["pad_mask"]))


class NetFieldEncoder(nn.Module):
    """net 字段（7 维/ net）：动态 5 + 静态 net_total/net_deg 2 → 128。"""

    def __init__(self, out_dim: int = FIELD_DIM):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(7, 64), nn.ReLU(), nn.Linear(64, 64))
        self.proj = nn.Identity() if out_dim == 128 else nn.Linear(128, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        h = self.mlp(b["net_feat"])
        return self.proj(_masked_mean_max(h, b["net_mask"]))


class GFieldBaselineEncoder(nn.Module):
    """G 字段 baseline 编码器：0/1 二值关联矩阵 G(N×K) → per-row/col MLP + masked pool → 128。

    - 不把 524k 维 G 全展平进一个巨大 Linear；用按行/列槽位共享的线性映射
      （row: K_slots→32，col: N_slots→32）+ masked mean/max pooling；
    - G 本身 0/1，不做数值归一化；padding 位置靠 node_mask/net_mask 屏蔽；
    - 输出固定 128 维，与后续 VGAE 等 G encoder 输出接口一致。
    """

    def __init__(self, n_slots: int = 1024, k_slots: int = 512,
                 out_dim: int = FIELD_DIM, hidden: int = 32):
        super().__init__()
        self.n_slots = int(n_slots)
        self.k_slots = int(k_slots)
        self.hidden = int(hidden)
        self.row_w = nn.Parameter(torch.empty(self.k_slots, hidden))
        self.col_w = nn.Parameter(torch.empty(self.n_slots, hidden))
        nn.init.xavier_uniform_(self.row_w)
        nn.init.xavier_uniform_(self.col_w)
        self.proj = nn.Identity() if out_dim == 4 * hidden else nn.Linear(4 * hidden, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        g = b["g"].to(torch.float32)             # (B,Nmax,Kmax) 0/1
        node_mask = b["node_mask"]
        net_mask = b["net_mask"]
        B, N, K = g.shape
        if K == 0:
            return torch.zeros((B, self.proj.out_features if isinstance(self.proj, nn.Linear) else 4 * self.hidden),
                               dtype=g.dtype, device=g.device)
        hr = F.relu(torch.einsum("bnk,kh->bnh", g, self.row_w[:K]))
        hc = F.relu(torch.einsum("bnk,nh->bkh", g, self.col_w[:N]))
        pr = _masked_mean_max(hr, node_mask)      # (B,2H)
        pc = _masked_mean_max(hc, net_mask)       # (B,2H)
        return self.proj(torch.cat([pr, pc], dim=1))


class FineSpatialFieldEncoder(nn.Module):
    """单个 200×200 fine 通道（1×200×200）→ 128-d 字段编码器（baseline CNN）。"""

    def __init__(self, channel: int, out_dim: int = FIELD_DIM):
        super().__init__()
        self.channel = int(channel)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),          # 64*2*2 = 256
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4, 128), nn.ReLU())
        self.proj = nn.Identity() if out_dim == 128 else nn.Linear(128, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        x = b["spatial_fine"][:, self.channel:self.channel + 1].float()
        return self.proj(self.head(self.conv(x)))


class CoarseSpatialFieldEncoder(nn.Module):
    """spatial_coarse (1×20×20=400) → 128-d 字段编码器。"""

    def __init__(self, out_dim: int = FIELD_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(COARSE * COARSE, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU())
        self.proj = nn.Identity() if out_dim == 128 else nn.Linear(128, out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        return self.proj(self.net(b["spatial_coarse"].float()))


class CoveragePCAEncoder(nn.Module):
    """net_coverage 的全局 SVD/PCA 编码器（固定基，输出 128-d scores）。

    输入：spatial_fine[:, 1] (B,1,200,200) 展平为 40000-d；
    投影：z = ((x - pca_mean) @ components.T) / score_scale（全局标量，避免逐主成分白化放大尾部噪声）；
    PCA 基从 checkpoint 载入（冻结，不参与训练），与 VGAE 的 G 字段替换方式类似。
    """

    def __init__(self, ckpt_path: str, out_dim: int = FIELD_DIM):
        super().__init__()
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"cov_encoder=pca 需要有效的 --cov-ckpt：{ckpt_path}")
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or "mean" not in blob or "components" not in blob:
            raise ValueError(f"coverage PCA checkpoint 格式不符（需 mean+components）：{ckpt_path}")
        mean = torch.as_tensor(blob["mean"], dtype=torch.float32).reshape(-1)
        comps = torch.as_tensor(blob["components"], dtype=torch.float32)
        if comps.ndim != 2 or comps.shape[1] != GRID * GRID or mean.numel() != GRID * GRID:
            raise ValueError(f"coverage PCA 形状不符：mean={tuple(mean.shape)} comps={tuple(comps.shape)}")
        if comps.shape[0] != int(out_dim):
            raise ValueError(f"coverage PCA 输出维 {comps.shape[0]} ≠ field_dim {out_dim}")
        if "score_scale" in blob:
            scale_s = blob["score_scale"]
        elif "whiten_scale" in blob:   # 旧格式兼容（per-component）
            scale_s = blob["whiten_scale"]
        else:
            scale_s = 1.0
        scale = torch.as_tensor(scale_s, dtype=torch.float32).reshape(-1)
        if scale.numel() == 1:
            scale = scale.expand(comps.shape[0]).clone()
        if scale.numel() != comps.shape[0]:
            raise ValueError("score_scale / whiten_scale 与 components 不符")
        # 固定基：不进 state_dict（best.pt 保持小），加载模型时由 config 里的 cov_ckpt 提供
        self.register_buffer("pca_mean", mean, persistent=False)
        self.register_buffer("pca_components", comps, persistent=False)
        self.register_buffer("score_scale", scale.clamp(min=1e-8), persistent=False)
        self.ckpt_path = ckpt_path
        self.out_dim = int(out_dim)

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        x = b["spatial_fine"][:, 1].reshape(b["spatial_fine"].shape[0], -1).to(torch.float32)
        z = (x - self.pca_mean) @ self.pca_components.T
        return z / self.score_scale


class FieldBaselineModel(nn.Module):
    """统一字段接口 + 同一个简单 MLP 二分类头。

    config keys:
      g_encoder: "baseline" | "vgae"（"vgae" 时消费 batch["g_vgae"] (B,128)，G encoder 参数不建）
      field_mode: "all" | "g_only"（g_only 时非 G 字段输出整段置零，占位保留）
      zero_fields: 额外整段置零的字段名（node/pad/net/g/spatial/board）
      n_slots/m_slots/k_slots: G baseline row/col 槽位上限
      field_dim: 统一字段输出维（默认 128）；board 2 维直连
      hidden: 分类 MLP 隐藏宽度
    """

    def __init__(self, g_encoder: str = "baseline", cov_encoder: str = "baseline",
                 cov_ckpt: Optional[str] = None, field_mode: str = "all",
                 zero_fields: Optional[Sequence[str]] = None,
                 n_slots: int = 1024, m_slots: int = 4096, k_slots: int = 512,
                 field_dim: int = FIELD_DIM, hidden: Tuple[int, int] = (128, 64)):
        super().__init__()
        self.g_encoder = str(g_encoder)
        self.cov_encoder = str(cov_encoder)
        self.cov_ckpt = cov_ckpt
        self.field_mode = str(field_mode)
        self.zero_fields = set(str(x) for x in (zero_fields or []))
        bad = self.zero_fields - set(FIELD_NAMES)
        if bad:
            raise ValueError(f"未知 zero_fields: {sorted(bad)}")
        if self.g_encoder not in ("baseline", "vgae"):
            raise ValueError(f"未知 g_encoder: {self.g_encoder}")
        if self.cov_encoder not in ("baseline", "pca"):
            raise ValueError(f"未知 cov_encoder: {self.cov_encoder}")
        if self.field_mode not in ("all", "g_only"):
            raise ValueError(f"未知 field_mode: {self.field_mode}")
        self.field_dim = int(field_dim)
        self.n_slots = int(n_slots)
        self.m_slots = int(m_slots)
        self.k_slots = int(k_slots)
        self.enc_node = NodeFieldEncoder(self.field_dim, n_slots=self.n_slots)
        self.enc_pad = PadFieldEncoder(self.field_dim)
        self.enc_net = NetFieldEncoder(self.field_dim)
        self.enc_g = (GFieldBaselineEncoder(self.n_slots, self.k_slots, self.field_dim)
                      if self.g_encoder == "baseline" else None)
        self.enc_occ = FineSpatialFieldEncoder(0, self.field_dim)
        self.enc_center = FineSpatialFieldEncoder(2, self.field_dim)
        self.enc_cov = (CoveragePCAEncoder(cov_ckpt, self.field_dim)
                        if self.cov_encoder == "pca" else FineSpatialFieldEncoder(1, self.field_dim))
        self.enc_coarse = CoarseSpatialFieldEncoder(self.field_dim)
        # node/pad/net/G + 4 个 spatial 子字段 各 field_dim + board 2 直接接入
        self.input_dim = 8 * self.field_dim + 2
        h1, h2 = int(hidden[0]), int(hidden[1])
        self.head = nn.Sequential(
            nn.Linear(self.input_dim, h1), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def field_outputs(self, b: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if self.g_encoder == "baseline":
            g = self.enc_g(b)
        else:
            if "g_vgae" not in b:
                raise KeyError("g_encoder=vgae 但 batch 缺少 g_vgae")
            g = b["g_vgae"]
            if g.shape[1] != self.field_dim:
                raise ValueError(f"g_vgae 维度 {g.shape[1]} ≠ field_dim {self.field_dim}")
        outs = {
            "node": self.enc_node(b),
            "pad": self.enc_pad(b),
            "net": self.enc_net(b),
            "g": g,
            "sp_occ": self.enc_occ(b),
            "sp_cov": self.enc_cov(b),
            "sp_center": self.enc_center(b),
            "sp_coarse": self.enc_coarse(b),
            "board": b["board"],                   # 定长 2 维，<10 直接接入
        }
        zero = set(self.zero_fields)
        if self.field_mode == "g_only":
            zero |= (set(FIELD_NAMES) - {"g"})
        for name in zero:
            t = outs[name]
            outs[name] = torch.zeros_like(t)
        return outs

    def forward(self, b: Dict[str, Any]) -> torch.Tensor:
        o = self.field_outputs(b)
        x = torch.cat([o[n] for n in FIELD_NAMES], dim=1)
        return self.head(x).squeeze(-1)
