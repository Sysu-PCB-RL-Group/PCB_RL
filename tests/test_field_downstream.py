# -*- coding: utf-8 -*-
"""新标准：field 基线分类器 + 固定 128 维图级瓶颈 VGAE 的纯函数/模型单测（不训练）。"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.field_downstream_model import (  # noqa: E402
    FIELD_DIM, FIELD_NAMES, FieldBaselineModel, NodeFieldEncoder)
from utils.vgae_global_model import (  # noqa: E402
    GlobalBipartiteVGAE, kl_gaussian)
import vgae_g_global as vg  # noqa: E402
import fit_coverage_pca as fp  # noqa: E402


def _field_batch(B=2, N=3, M=4, K=2, seed=0):
    rng = np.random.default_rng(seed)
    b: Dict[str, torch.Tensor] = {
        "node_type_id": torch.from_numpy(rng.integers(0, 45, size=(B, N)).astype(np.int64)),
        "node_w": torch.from_numpy(rng.random((B, N)).astype(np.float32)),
        "node_h": torch.from_numpy(rng.random((B, N)).astype(np.float32)),
        "node_movable": torch.from_numpy(rng.integers(0, 2, size=(B, N)).astype(np.float32)),
        "node_state": torch.from_numpy(rng.random((B, N, 9)).astype(np.float32)),
        "node_mask": torch.ones((B, N), dtype=torch.bool),
        "pad_feat": torch.from_numpy(rng.random((B, M, 10)).astype(np.float32)),
        "pad_mask": torch.ones((B, M), dtype=torch.bool),
        "net_feat": torch.from_numpy(rng.random((B, K, 7)).astype(np.float32)),
        "net_mask": torch.ones((B, K), dtype=torch.bool),
        "g": torch.from_numpy(rng.integers(0, 2, size=(B, N, K)).astype(np.bool_)),
        "spatial_fine": torch.from_numpy(rng.random((B, 3, 200, 200)).astype(np.float32)),
        "spatial_coarse": torch.from_numpy(rng.random((B, 1, 20, 20)).astype(np.float32)),
        "board": torch.from_numpy(rng.random((B, 2)).astype(np.float32) + 0.5),
    }
    return b


def test_field_encoders_and_classifier_shapes():
    m = FieldBaselineModel(g_encoder="baseline", field_mode="all")
    outs = m.field_outputs(_field_batch())
    assert set(outs) == set(FIELD_NAMES)
    for n in ("node", "pad", "net", "g", "sp_occ", "sp_cov", "sp_center", "sp_coarse"):
        assert outs[n].shape == (2, FIELD_DIM)
    assert outs["board"].shape == (2, 2)          # <10 维直接接入
    assert m.input_dim == 8 * FIELD_DIM + 2 == 1026
    logits = m(_field_batch())
    assert logits.shape == (2,) and torch.isfinite(logits).all()


def test_field_g_only_is_pure_g_and_zero_fields_keep_dim():
    b1 = _field_batch(seed=1)
    b2 = {k: v.clone() for k, v in b1.items()}
    # 改掉除 G 外所有字段
    for k in ("node_state", "pad_feat", "net_feat", "spatial_fine",
              "spatial_coarse", "board"):
        if k == "board":
            b2[k] = b2[k] + 0.25
        else:
            b2[k] = torch.randn_like(b2[k])
    m_only = FieldBaselineModel(g_encoder="baseline", field_mode="g_only")
    m_only.eval()
    o1 = m_only.field_outputs(b1)
    o2 = m_only.field_outputs(b2)
    for k in FIELD_NAMES:
        if k != "g":
            assert torch.count_nonzero(o1[k]) == 0 and torch.count_nonzero(o2[k]) == 0
    assert torch.allclose(o1["g"], o2["g"])
    with torch.no_grad():
        assert torch.allclose(m_only(b1), m_only(b2), atol=1e-6)

    m_zero = FieldBaselineModel(g_encoder="baseline", field_mode="all",
                                zero_fields=["node", "pad", "g"])
    m_zero.eval()
    oz = m_zero.field_outputs(b1)
    for k in ("node", "pad", "g"):
        assert torch.count_nonzero(oz[k]) == 0
    assert m_zero.input_dim == 1026
    with torch.no_grad():
        assert torch.isfinite(m_zero(b1)).all()


def test_field_padding_invariance():
    b_small = _field_batch(B=1, N=3, M=4, K=2, seed=3)
    b_big = {k: v.clone() for k, v in b_small.items()}
    # 追加 2 个无效 node / 1 个无效 pad / 1 个无效 net
    b_big["node_type_id"] = torch.cat(
        [b_small["node_type_id"], torch.zeros((1, 2), dtype=torch.int64)], dim=1)
    for k in ("node_w", "node_h", "node_movable"):
        b_big[k] = torch.cat([b_small[k], torch.randn((1, 2))], dim=1)
    b_big["node_state"] = torch.cat([b_small["node_state"], torch.randn((1, 2, 9))], dim=1)
    b_big["node_mask"] = torch.cat([b_small["node_mask"], torch.zeros((1, 2), dtype=torch.bool)], dim=1)
    b_big["pad_feat"] = torch.cat([b_small["pad_feat"], torch.randn((1, 1, 10))], dim=1)
    b_big["pad_mask"] = torch.cat([b_small["pad_mask"], torch.zeros((1, 1), dtype=torch.bool)], dim=1)
    b_big["net_feat"] = torch.cat([b_small["net_feat"], torch.randn((1, 1, 7))], dim=1)
    b_big["net_mask"] = torch.cat([b_small["net_mask"], torch.zeros((1, 1), dtype=torch.bool)], dim=1)
    # G 追加行/列；有效子块仍是原 G
    g = torch.zeros((1, 5, 3), dtype=torch.bool)
    g[:, :3, :2] = b_small["g"]
    b_big["g"] = g
    m = FieldBaselineModel(g_encoder="baseline", field_mode="all")
    m.eval()
    with torch.no_grad():
        o_s = m(b_small)
        o_b = m(b_big)
    assert torch.allclose(o_s, o_b, atol=1e-5)


def test_field_vgae_g_encoder_interface():
    b = _field_batch(B=2, N=3, M=4, K=2, seed=4)
    b.pop("g")
    b["g_vgae"] = torch.zeros((2, 128))
    m = FieldBaselineModel(g_encoder="vgae", field_mode="g_only")
    m.eval()
    assert m.enc_g is None
    with torch.no_grad():
        out0 = m(b)
        b2 = dict(b)
        b2["g_vgae"] = torch.randn((2, 128))
        out1 = m(b2)
        assert not torch.allclose(out0, out1)
        bad = {k: v for k, v in b.items() if k != "g_vgae"}
        with pytest.raises(KeyError):
            m(bad)


def test_node_type_embedding_and_slot_identity():
    """离散 node_type_id 用 embedding；节点实例用独立 slot embedding + 内部拼接。"""
    torch.manual_seed(0)
    enc = NodeFieldEncoder(out_dim=128, n_slots=16, type_dim=8, slot_dim=8)
    enc.eval()
    assert enc.input_dim == 28
    assert tuple(enc.type_emb.weight.shape) == (45, 8)
    assert tuple(enc.slot_emb.weight.shape) == (16, 8)

    def base():
        b = _field_batch(B=1, N=2, M=2, K=1, seed=9)
        b["node_type_id"] = torch.tensor([[5, 5]], dtype=torch.long)
        b["node_w"] = torch.full((1, 2), 0.02)
        b["node_h"] = torch.full((1, 2), 0.04)
        b["node_movable"] = torch.ones((1, 2))
        ns = torch.zeros((1, 2, 9))
        ns[0, 0, 0], ns[0, 0, 1], ns[0, 0, 2] = 1.0, 0.1, 0.2
        ns[0, 1, 0], ns[0, 1, 1], ns[0, 1, 2] = 1.0, 0.7, 0.8
        b["node_state"] = ns
        return b

    b = base()
    with torch.no_grad():
        o = enc(b)
        # 类型 embedding 生效：相同属性/状态，只改离散 type id → 输出变化
        bt = base()
        bt["node_type_id"] = torch.tensor([[17, 5]], dtype=torch.long)
        ot = enc(bt)
        assert not torch.allclose(o, ot)
        # slot/实例身份生效：两个同类型同尺寸元件互换状态 → 输出变化（旧 one-hot+pooling 会不变）
        bs = base()
        bs["node_state"] = b["node_state"][:, [1, 0], :]
        os_ = enc(bs)
        assert not torch.allclose(o, os_)
        # slot table 真参与计算（置零后互换不再改变输出）
        enc.slot_emb.weight.data.zero_()
        assert torch.allclose(enc(base()), enc(bs), atol=1e-6)


def test_coverage_pca_encoder_interface(tmp_path):
    """sp_cov 可切换为冻结的全局 PCA 编码器：输出 128-d，投影公式与训练一致。"""
    torch.manual_seed(1)
    mean = torch.zeros(40000, dtype=torch.float32)
    comps = (torch.randn(128, 40000) * 0.01).to(torch.float32)
    scale = torch.tensor(2.5, dtype=torch.float32)
    ckpt = tmp_path / "coverage_pca.pt"
    torch.save({"mean": mean, "components": comps, "score_scale": scale,
                "config": {"arch": "coverage_pca_v1"}}, ckpt)
    b = _field_batch(B=1, N=2, M=2, K=1, seed=5)
    m = FieldBaselineModel(g_encoder="baseline", cov_encoder="pca", cov_ckpt=str(ckpt))
    m.eval()
    with torch.no_grad():
        outs = m.field_outputs(b)
        assert outs["sp_cov"].shape == (1, FIELD_DIM)
        x = b["spatial_fine"][:, 1].reshape(1, -1)
        exp = ((x - mean) @ comps.T) / scale
        assert torch.allclose(outs["sp_cov"], exp, atol=1e-5)
        # 冻结 PCA 无可训练参数
        assert sum(p.numel() for p in m.enc_cov.parameters()) == 0
        # 只改 net_coverage 通道，sp_cov 变化；改其它通道不影响 sp_cov
        b2 = {k: v.clone() for k, v in b.items()}
        b2["spatial_fine"][:, 0] += 0.5
        assert torch.allclose(m.enc_cov(b2), outs["sp_cov"], atol=1e-6)
        b3 = {k: v.clone() for k, v in b.items()}
        b3["spatial_fine"][:, 1] += 0.2
        assert not torch.allclose(m.enc_cov(b3), outs["sp_cov"])
    # 缺少 ckpt 时报错
    with pytest.raises(FileNotFoundError):
        FieldBaselineModel(cov_encoder="pca", cov_ckpt=str(tmp_path / "missing.pt"))


def test_coverage_pca_streaming_fit_synthetic(tmp_path):
    """fit_coverage_pca 的流式中心化随机 SVD 核心（不训练，仅验证 PCA 数学）。"""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((32, 3)).astype(np.float32)
    B = rng.standard_normal((3, 12)).astype(np.float32)
    X = (A @ B + 0.5).astype(np.float16)
    p = tmp_path / "x.raw"
    X.tofile(p)
    mm = np.memmap(p, dtype=np.float16, mode="r", shape=X.shape)
    mean, comps, svals, total_energy, score_scale = fp._fit_streaming(
        mm, 3, oversample=3, power_iters=1, seed=0, chunk_size=7, log=lambda s: None)
    assert mean.shape == (12,) and comps.shape == (3, 12)
    assert svals.shape == (3,) and total_energy > 0 and score_scale > 0
    assert np.allclose(comps @ comps.T, np.eye(3), atol=1e-4)
    # synthetic 数据 rank≈3 + float16 量化噪声：前 3 主成分应解释绝大部分中心化能量
    assert float(np.sum(svals.astype(np.float64) ** 2) / total_energy) > 0.9


def test_field_g_encoder_k0_and_masked_empty():
    b = _field_batch(B=1, N=3, M=4, K=0, seed=5)
    m = FieldBaselineModel(g_encoder="baseline", field_mode="g_only")
    outs = m.field_outputs(b)
    assert outs["g"].shape == (1, 128)
    assert torch.count_nonzero(outs["g"]) == 0
    assert torch.isfinite(m(b)).all()


# ---------------------- 固定 128 维 VGAE ----------------------


def _vgae_batch(B=2, N=4, K=3, seed=0, node_mask=None, net_mask=None):
    """新 VGAE 输入口：node_type_id int + node_attr 3 + xnet 2 + G + masks（无 one-hot45）。"""
    rng = np.random.default_rng(seed)
    nt = torch.from_numpy(rng.integers(0, 45, size=(B, N)).astype(np.int64))
    attr = torch.from_numpy(rng.random((B, N, 3)).astype(np.float32))
    xnet = torch.from_numpy(rng.random((B, K, 2)).astype(np.float32))
    adj = torch.from_numpy((rng.random((B, N, K)) > 0.7).astype(np.float32))
    nm = torch.ones((B, N), dtype=torch.bool) if node_mask is None else node_mask
    km = torch.ones((B, K), dtype=torch.bool) if net_mask is None else net_mask
    return nt, attr, xnet, adj, nm, km


def _vgae_small(**kw):
    cfg = dict(type_dim=8, slot_enc_dim=8, attr_dim=3, n_dim=2, hidden=8,
               z_dim=128, dec_dim=8, slot_dim=8, n_slots=16, k_slots=16)
    cfg.update(kw)
    return GlobalBipartiteVGAE(**cfg)


def test_global_vgae_fixed_z_and_shapes():
    m = _vgae_small()
    m.eval()
    nt, attr, xnet, adj, nm, km = _vgae_batch(B=2, N=4, K=3)
    out = m(nt, attr, xnet, adj, nm, km, sample=False)
    assert out["z"].shape == (2, 128)
    assert out["mu"].shape == (2, 128) and out["lv"].shape == (2, 128)
    assert out["logits"].shape == (2, 4, 3)
    assert out["edge_mask"].shape == (2, 4, 3)
    assert torch.isfinite(out["logits"]).all()
    assert torch.allclose(out["z"], out["mu"])
    z = m.encode_z(nt, attr, xnet, adj, nm, km)
    assert z.shape == (2, 128) and torch.allclose(z, out["mu"])
    kl = kl_gaussian(out["mu"], out["lv"])
    assert kl.shape == (2,) and torch.isfinite(kl).all()
    assert torch.allclose(kl_gaussian(torch.zeros_like(out["mu"]),
                                      torch.zeros_like(out["lv"])), torch.zeros(2), atol=1e-6)
    m.train()
    out_t = m(nt, attr, xnet, adj, nm, km)
    assert out_t["z"].shape == (2, 128)


def test_global_vgae_type_embedding_and_slot_inputs():
    """VGAE 输入不再 one-hot45：离散 type 走 embedding8；encoder/decoder 各自 slot 表。"""
    m = _vgae_small()
    m.eval()
    nt, attr, xnet, adj, nm, km = _vgae_batch(B=1, N=3, K=2, seed=4)
    assert tuple(m.type_emb.weight.shape) == (45, 8)
    assert tuple(m.enc_slot_c.weight.shape) == (16, 8)
    assert tuple(m.enc_slot_n.weight.shape) == (16, 8)
    assert tuple(m.slot_c.weight.shape) == (16, 8)
    assert tuple(m.slot_n.weight.shape) == (16, 8)
    with torch.no_grad():
        z0 = m.encode_z(nt, attr, xnet, adj, nm, km)
        nt2 = nt.clone(); nt2[0, 0] = (int(nt[0, 0]) + 1) % 45
        z_type = m.encode_z(nt2, attr, xnet, adj, nm, km)
        attr2 = attr.clone(); attr2[0, 0, 0] += 0.1
        z_attr = m.encode_z(nt, attr2, xnet, adj, nm, km)
        # encoder slot identity：同一板节点置换（连同 adj/attr/type）会改变 z_g
        perm = torch.tensor([2, 0, 1])
        z_perm = m.encode_z(nt[:, perm], attr[:, perm], xnet, adj[:, perm], nm, km)
    assert not torch.allclose(z0, z_type)
    assert not torch.allclose(z0, z_attr)
    assert not torch.allclose(z0, z_perm)
    # 配置记录新的 arch/type_dim/slot_enc_dim
    assert m.cfg["arch"] == "global_fixedz_v2"
    assert m.cfg["type_dim"] == 8 and m.cfg["slot_enc_dim"] == 8


def test_global_vgae_fixed_z_independent_of_node_count_and_padding():
    m = _vgae_small()
    m.eval()
    nt = torch.tensor([[3, 8]], dtype=torch.long)
    attr = torch.randn((1, 2, 3))
    xnet = torch.randn((1, 2, 2))
    adj = torch.tensor([[[1., 0.], [0., 1.]]])
    nm = torch.ones((1, 2), dtype=torch.bool)
    km = torch.ones((1, 2), dtype=torch.bool)
    with torch.no_grad():
        o_small = m(nt, attr, xnet, adj, nm, km, sample=False)
        nt_b = torch.zeros((1, 4), dtype=torch.long); nt_b[:, :2] = nt
        attr_b = torch.zeros((1, 4, 3)); attr_b[:, :2] = attr
        xnet_b = torch.zeros((1, 3, 2)); xnet_b[:, :2] = xnet
        adj_b = torch.zeros((1, 4, 3)); adj_b[:, :2, :2] = adj
        nm_b = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
        km_b = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        o_big = m(nt_b, attr_b, xnet_b, adj_b, nm_b, km_b, sample=False)
    assert o_big["z"].shape == o_small["z"].shape == (1, 128)
    assert torch.allclose(o_small["z"], o_big["z"], atol=1e-5)
    assert torch.allclose(o_small["logits"], o_big["logits"][:, :2, :2], atol=1e-5)
    nt2, attr2, xnet2, adj2, nm2, km2 = _vgae_batch(B=2, N=5, K=4)
    assert m(nt2, attr2, xnet2, adj2, nm2, km2, sample=False)["z"].shape == (2, 128)


def test_global_vgae_mask_and_k0_cases():
    m = _vgae_small()
    m.eval()
    nt = torch.tensor([[1, 2]], dtype=torch.long)
    attr = torch.randn((1, 2, 3))
    xnet = torch.zeros((1, 0, 2))
    adj = torch.zeros((1, 2, 0))
    nm = torch.ones((1, 2), dtype=torch.bool)
    km = torch.zeros((1, 0), dtype=torch.bool)
    out = m(nt, attr, xnet, adj, nm, km, sample=False)
    assert out["z"].shape == (1, 128) and torch.isfinite(out["z"]).all()
    assert out["logits"].shape == (1, 2, 0)
    nt2, attr2, xnet2, adj2, nm2, km2 = _vgae_batch(B=1, N=2, K=2)
    nm2[:] = False
    out2 = m(nt2, attr2, xnet2, adj2, nm2, km2, sample=False)
    assert torch.isfinite(out2["z"]).all()


def test_vgae_global_load_record_ignores_expert_net(tmp_path):
    """泄漏回归：`expert_net`（原始 x 的 net_array 专家 bbox）不得进入 VGAE 静态特征。"""
    def make(path, net_bbox_scale):
        n, k, M = 3, 2, 4
        node_type = np.asarray([0, 10, 20], dtype=np.int16)
        comp_id = np.arange(n, dtype=np.int32)
        node_w = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)   # mm（固有几何）
        node_h = np.asarray([2.0, 3.0, 4.0], dtype=np.float32)   # mm
        movable = np.ones((n,), dtype=np.bool_)
        node_mask = np.ones((n,), dtype=np.bool_)
        net_mask = np.ones((k,), dtype=np.bool_)
        G = np.asarray([[1, 0], [1, 1], [0, 1]], dtype=np.bool_)
        # G 里为 n×k，但 packed x 的 G 是固定槽；_load_record 用前 n,k
        G_full = np.zeros((4, 3), dtype=np.bool_)
        G_full[:n, :k] = G
        pad_net = np.asarray([0, 1, -1, 0], dtype=np.int32)
        pad_mask = np.ones((M,), dtype=np.bool_)
        net_array = np.zeros((k, 3), dtype=np.float32)
        net_array[:, 1] = 0.99 * net_bbox_scale
        net_array[:, 2] = 0.98 * net_bbox_scale
        np.savez_compressed(
            path, board=np.asarray([100.0, 50.0], dtype=np.float32),
            component_id=comp_id, node_type_id=node_type,
            node_w_mm=node_w, node_h_mm=node_h,
            node_is_movable=movable, node_mask=node_mask, net_mask=net_mask,
            G=G_full, pad_net_id=pad_net, pad_mask=pad_mask, net_array=net_array)
    p1, p2 = tmp_path / "a.npz", tmp_path / "b.npz"
    make(p1, 1.0)
    make(p2, 99.0)
    r1 = vg._load_record(str(p1))
    r2 = vg._load_record(str(p2))
    assert r1 is not None and r2 is not None
    for a, b in zip(r1, r2):
        assert np.array_equal(a, b)
    nt, attr, xn, G = r1
    assert nt.shape == (3,) and nt.dtype == np.int64 and nt.tolist() == [0, 10, 20]
    assert attr.shape == (3, 3)
    assert np.allclose(attr[:, 0], np.asarray([1.0, 2.0, 3.0]) / 100.0)
    assert np.allclose(attr[:, 1], np.asarray([2.0, 3.0, 4.0]) / 50.0)
    assert np.allclose(attr[:, 2], 1.0)
    assert xn.shape == (2, 2) and G.shape == (3, 2)
    # 静态 net 特征只由 pad 数/G 度决定
    assert np.allclose(xn[:, 0], np.log1p(np.asarray([2, 1], dtype=np.float32)))
    assert np.allclose(xn[:, 1], np.log1p(np.asarray([2, 2], dtype=np.float32)))
