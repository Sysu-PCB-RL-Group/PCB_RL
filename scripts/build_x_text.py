# -*- coding: utf-8 -*-
"""纯文本解析 `.kicad_pcb`（KiCad 10 S-expression）生成 raw x —— 无 KiCad 服务器路线。

产物与 `scripts/build_x.py` 同 schema、同目录结构：
    <out>/boards/<board>.npz
    <out>/index.json
    <out>/errors.jsonl
    <out>/check.log（用 --check 时打印到 stdout）

与 build_x.py 的差异（仅数据来源）：
- 不需要 pcbnew；解析 `.kicad_pcb` 文本构造等价的 `PcbModel` 后调用 `build_x.build_x()`，
  因此 node/pad/net/G/spatial 的生成口径完全复用同一实现。
- 板框 bbox 为**确定性口径**：KiCad `GetBoardPolygonOutlines()` 部分板跨进程不稳定
  （strict 成功 = 顶层轮廓中心线并集；失败回退 infer = 全部 Edge.Cuts 按各自 stroke/2 外扩并集）。
  文本版用几何拓扑做确定性判定：顶层端点闭合且无重复边、封装内嵌 Edge.Cuts 闭合 → 取顶层中心线 bbox；
  否则取全部 Edge.Cuts 按 stroke/2 外扩并集。2614 块 b0 对拍约 98% 与 KiCad 版 bbox 一致
  （<0.02mm），剩余为 KiCad 轮廓推断自身的差异（多在 0.127mm 级）。
- 数字转义/位号换行、数字 net 名（如 "01"）、roundrect/oval/custom/负环宽(drill>pad) pad bbox
  均按本地 KiCad 10 实测口径实现；对拍脚本：`scripts/compare_x.py`。
- 不支持 pcbnew 的“字体/3D/铜皮”等其它字段（x 也不需要）；只解析 x 用到的几何。
- 支持 footprint 内嵌 Edge.Cuts 随 footprint 的 raw 角度变换（与 KiCad 板框一致）。
- 源目录兼容板名映射：超长板名（归档目录为 前48字符 + "_" + md5(原名)[:8]），
  同目录多份 .kicad_pcb 时优先 `_fixed.kicad_pcb`，避免选到缺板框的 `-unrou.kicad_pcb`。
- custom pad 用 `(primitives ...)` 点集按 pad 相对角度旋转后求 bbox；非填充图元 width=0 按默认
  0.1mm 线宽外扩 0.05。

用法：
    python scripts/build_x_text.py --src ~/work/pcbdata/boards_flat --out result/x_all --workers 32
    python scripts/build_x_text.py --src ~/work/pcbdata/boards_flat --out result/x_all \
        --split-file result/splits_full.json --workers 32
    python scripts/build_x_text.py --src ... --out result/x_all --check --limit 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.kicad_board_scan import polyline_bezier  # noqa: E402
from utils.kicad_utils import pcb_model as pm  # noqa: E402
from utils.kicad_utils import model_cache as mc  # noqa: E402
import build_x as bx  # noqa: E402

ARCH_STEP_MM = 0.05
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "'": "'"}


def _sexp_tokens_pcb(text: str):
    """KiCad S-expression 词法：字符串按 KiCad 转义（如位号 "R\\n1\\n5" → 真换行）。"""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c in "()":
            yield c
            i += 1
        elif c == '"':
            j = i + 1
            buf = []
            while j < n:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    nxt = text[j + 1]
                    buf.append(_ESCAPES.get(nxt, nxt))
                    j += 2
                    continue
                if ch == '"':
                    j += 1
                    break
                buf.append(ch)
                j += 1
            yield "".join(buf)
            i = j
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            yield text[i:j]
            i = j


def _sexp_parse_pcb(text: str):
    stack: List[List[Any]] = [[]]
    for tok in _sexp_tokens_pcb(text):
        if tok == "(":
            new: List[Any] = []
            stack[-1].append(new)
            stack.append(new)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0][0] if stack[0] else []
_EDGE_TAGS = {"gr_line", "gr_arc", "gr_circle", "gr_rect", "gr_poly",
              "gr_bezier", "gr_curve", "fp_line", "fp_arc", "fp_circle",
              "fp_rect", "fp_poly", "fp_bezier", "fp_curve"}
_FP_EDGE_TAGS = {"fp_line", "fp_arc", "fp_circle", "fp_rect", "fp_poly",
                 "fp_bezier", "fp_curve", "gr_line", "gr_arc", "gr_circle",
                 "gr_rect", "gr_poly", "gr_bezier", "gr_curve"}
_SHAPE_TO_INT = {"circle": 0, "rect": 1, "oval": 2, "trapezoid": 3,
                 "roundrect": 4, "chamfered_rect": 5, "custom": 6}


# ===================== 文本几何小工具 =====================


def _child(node: Sequence[Any], name: str) -> Optional[List[Any]]:
    for sub in node[1:]:
        if isinstance(sub, list) and sub and sub[0] == name:
            return sub
    return None


def _children(node: Sequence[Any], name: str) -> List[List[Any]]:
    return [s for s in node[1:] if isinstance(s, list) and s and s[0] == name]


def _f(s: Any, default: float = 0.0) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def _pair(node: Optional[Sequence[Any]]) -> Optional[Tuple[float, float]]:
    if not node or len(node) < 3:
        return None
    return _f(node[1]), _f(node[2])


def _arc_points(s: Tuple[float, float], m: Tuple[float, float],
                e: Tuple[float, float]) -> List[Tuple[float, float]]:
    """三点圆弧（start/mid/end）的 bbox 极值点：端点 + mid + 落在弧上的 0/90/180/270° 点。"""
    p, q, r = s, m, e
    ax, ay = q[0] - p[0], q[1] - p[1]
    bx, by = r[0] - q[0], r[1] - q[1]
    denom = 2.0 * (ax * by - ay * bx)
    if abs(denom) < 1e-12:
        return [p, q, r]
    px, py = (p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0
    qx, qy = (q[0] + r[0]) / 2.0, (q[1] + r[1]) / 2.0
    ux, uy = -ay, ax
    vx, vy = -by, bx
    t = ((qx - px) * vy - (qy - py) * vx) / (ux * vy - uy * vx)
    cx, cy = px + t * ux, py + t * uy
    rad = math.hypot(s[0] - cx, s[1] - cy)
    if rad < 1e-12:
        return [p, q, r]
    a_s = math.atan2(s[1] - cy, s[0] - cx)
    a_m = math.atan2(m[1] - cy, m[0] - cx)
    a_e = math.atan2(e[1] - cy, e[0] - cx)
    two_pi = 2.0 * math.pi
    ccw_se = (a_e - a_s) % two_pi
    d_sm = (a_m - a_s) % two_pi
    total = ccw_se if d_sm <= ccw_se + 1e-9 else ccw_se - two_pi
    out: List[Tuple[float, float]] = [p, q, r]
    for ang in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0):
        if total >= 0:
            inside = ((ang - a_s) % two_pi) <= total + 1e-9
        else:
            inside = ((a_s - ang) % two_pi) <= (-total) + 1e-9
        if inside:
            out.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return out


def _pts_of_poly(node: Sequence[Any]) -> List[Tuple[float, float]]:
    pts = _child(node, "pts")
    out: List[Tuple[float, float]] = []
    if not pts:
        return out
    for item in pts[1:]:
        if isinstance(item, list) and item and item[0] == "xy":
            p = _pair(item)
            if p is not None:
                out.append(p)
        elif isinstance(item, list) and item and item[0] == "arc":
            # poly/curve 里的 arc 子项（KiCad 10 可能用 (arc (start..)(mid..)(end..))）
            arc = _child(item, "start")
            mid = _child(item, "mid")
            end = _child(item, "end")
            s, m, e = _pair(arc), _pair(mid), _pair(end)
            if s and m and e:
                out.extend(_arc_points(s, m, e))
        elif isinstance(item, list) and item and item[0] == "pts":
            out.extend(_pts_of_poly(item))
    return out


def _item_points(node: Sequence[Any], tag: Optional[str] = None) -> List[Tuple[float, float]]:
    """Edge.Cuts / primitive 图形 → 中心线折线点列（单位 mm，局部或板坐标依调用方）。"""
    tag = tag or (node[0] if node else "")
    base = tag[3:] if tag.startswith(("gr_", "fp_")) else tag
    if base == "line":
        s = _pair(_child(node, "start"))
        e = _pair(_child(node, "end"))
        return [s, e] if s and e else []
    if base == "rect":
        s = _pair(_child(node, "start"))
        e = _pair(_child(node, "end"))
        if s and e:
            return [(s[0], s[1]), (e[0], s[1]), (e[0], e[1]), (s[0], e[1])]
        return []
    if base == "arc":
        s = _pair(_child(node, "start"))
        m = _pair(_child(node, "mid"))
        e = _pair(_child(node, "end"))
        if s and m and e:
            return _arc_points(s, m, e)
        c = _pair(_child(node, "center"))
        if c and s and e:
            # 兜底：只有 center/start/end 的旧写法按圆近似
            r = math.hypot(s[0] - c[0], s[1] - c[1])
            return [(c[0] + r, c[1]), (c[0] - r, c[1]), (c[0], c[1] + r), (c[0], c[1] - r), s, e]
        return []
    if base == "circle":
        c = _pair(_child(node, "center"))
        e = _pair(_child(node, "end"))
        if c and e:
            r = math.hypot(e[0] - c[0], e[1] - c[1])
            return [(c[0] + r, c[1]), (c[0] - r, c[1]), (c[0], c[1] + r), (c[0], c[1] - r)]
        return []
    if base == "poly":
        return _pts_of_poly(node)
    if base in ("bezier", "curve"):
        pts = _pts_of_poly(node)
        if len(pts) >= 4:
            return polyline_bezier(pts[0], pts[1], pts[2], pts[3])
        return pts
    return []


def _edge_layer(node: Sequence[Any]) -> Optional[str]:
    lay = _child(node, "layer")
    return str(lay[1]) if lay and len(lay) > 1 else None


def _stroke_width(node: Sequence[Any]) -> float:
    st = _child(node, "stroke")
    if st:
        for s in st[1:]:
            if isinstance(s, list) and s and s[0] == "width":
                try:
                    return float(s[1])
                except (TypeError, ValueError, IndexError):
                    return 0.0
    return 0.0


def _nm_pt(x: float, y: float) -> Tuple[int, int]:
    # 轮廓拼接容差按 1µm（0.001mm）量化端点，与 KiCad 轮廓拼接的容差量级一致
    return int(round(float(x) * 1e3)), int(round(float(y) * 1e3))


def _bbox_pts(pts: Sequence[Tuple[float, float]], expand: float = 0.0
              ) -> Optional[Tuple[float, float, float, float]]:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs) - expand, min(ys) - expand, max(xs) + expand, max(ys) + expand)


def _union_bbox(boxes: Sequence[Tuple[float, float, float, float]]
                ) -> Optional[Tuple[float, float, float, float]]:
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _xf_pts(pts: Sequence[Tuple[float, float]], ax: float, ay: float, rot_deg: float,
            mirror_x: bool = False) -> List[Tuple[float, float]]:
    """footprint 局部点 → 板坐标（KiCad 文件里 footprint graphics 的变换）。"""
    th = math.radians(rot_deg)
    c, s = math.cos(th), math.sin(th)
    out = []
    for lx, ly in pts:
        if mirror_x:
            lx = -lx
        out.append((ax + lx * c + ly * s, ay - lx * s + ly * c))
    return out


# ===================== footprint / pad 解析 =====================


def _capsule_halves(w: float, h: float, co: float, si: float) -> Tuple[float, float]:
    """椭圆/胶囊（Oval）形 bbox 半宽高；w,h 为外廓总尺寸，圆时角度无关。"""
    if abs(w - h) <= 1e-12:
        return w / 2.0, h / 2.0
    if w > h:
        d = (w - h) / 2.0
        return d * abs(co) + h / 2.0, d * abs(si) + h / 2.0
    d = (h - w) / 2.0
    return d * abs(si) + w / 2.0, d * abs(co) + w / 2.0


def _rot_rect_halves(w: float, h: float, co: float, si: float) -> Tuple[float, float]:
    return (abs(co) * w + abs(si) * h) / 2.0, (abs(si) * w + abs(co) * h) / 2.0


def _roundrect_halves(w: float, h: float, r: float, co: float, si: float) -> Tuple[float, float]:
    r = max(0.0, min(float(r), min(w, h) / 2.0))
    iw, ih = max(0.0, w - 2.0 * r), max(0.0, h - 2.0 * r)
    hx = (abs(co) * iw + abs(si) * ih) / 2.0 + r
    hy = (abs(si) * iw + abs(co) * ih) / 2.0 + r
    return hx, hy


def _parse_pad(sub: Sequence[Any], ref: str, fp_raw_deg: float, fp_rot_idx: int,
               fp_anchor: Tuple[float, float], fp_layer: int) -> Optional[pm.Pad]:
    number = str(sub[1]) if len(sub) > 1 else ""
    ptype = str(sub[2]) if len(sub) > 2 else ""
    shape_s = str(sub[3]) if len(sub) > 3 else ""
    at = _child(sub, "at")
    if at is None:
        return None
    dx, dy = _f(at[1]), _f(at[2])
    pat_deg = _f(at[3]) if len(at) > 3 else 0.0
    size = _child(sub, "size")
    w, h = (_f(size[1]), _f(size[2])) if size and len(size) > 2 else (0.0, 0.0)
    lay_node = _child(sub, "layers")
    toks = [str(x) for x in lay_node[1:]] if lay_node else []
    ls = set(toks)
    if "*.Cu" in ls or "F&B.Cu" in ls or ("F.Cu" in ls and "B.Cu" in ls):
        layers: Tuple[int, ...] = (0, 1)
    else:
        layers = tuple(x for x, ok in ((0, "F.Cu" in ls), (1, "B.Cu" in ls)) if ok)
    net_node = _child(sub, "net")
    net_id: Optional[str] = None
    netcode = 0
    if net_node:
        nm = ""
        if len(net_node) >= 3:
            nm = str(net_node[2])
            try:
                netcode = int(str(net_node[1]))
            except Exception:
                netcode = 1 if nm else 0
        elif len(net_node) == 2:
            # EasyEDA 导出：(net "GND") / (net "01")；net 名可能纯数字，不能按数字丢弃
            nm = str(net_node[1])
        if nm:
            net_id = nm
            netcode = netcode or 1
    # drill：孔比盘大时 KiCad GetBoundingBox 会把孔纳入 pad bbox（负环宽 pad）
    drill_node = _child(sub, "drill")
    dw = dh = 0.0
    drill_oblong = False
    if drill_node:
        vals = []
        for tok in drill_node[1:]:
            if not isinstance(tok, str):
                continue
            if tok.lower() == "oval":
                drill_oblong = True
                continue
            if tok.lower() == "circle":
                continue
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        if vals:
            dw = vals[0]
            dh = vals[1] if len(vals) > 1 else vals[0]

    # 局部几何：θ=0（footprint 朝向 0°）时，pad 相对角度 = pad at 角 − footprint raw 角
    rel_deg = (pat_deg - fp_raw_deg) % 360.0
    th = math.radians(rel_deg)
    co, si = math.cos(th), math.sin(th)

    if shape_s == "custom":
        prims = _child(sub, "primitives")
        boxes: List[Tuple[float, float, float, float]] = []
        if prims:
            for pr in prims[1:]:
                if not (isinstance(pr, list) and pr and isinstance(pr[0], str)):
                    continue
                pts = _item_points(pr, pr[0])
                if not pts:
                    continue
                kind = str(pr[0]).split("_", 1)[-1]
                wn = _child(pr, "width")
                wp = _f(wn[1]) if wn and len(wn) > 1 else 0.0
                # custom 非填充图元 width=0 时 KiCad 按默认 0.1mm 线宽画（bbox 外扩 0.05）
                if wp > 0.0:
                    exp = wp / 2.0
                elif kind == "poly":
                    exp = 0.0
                else:
                    exp = 0.05
                rx = [x * co + y * si + dx for x, y in pts]
                ry = [-x * si + y * co + dy for x, y in pts]
                boxes.append((min(rx) - exp, min(ry) - exp, max(rx) + exp, max(ry) + exp))
        if boxes:
            local_aabb = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                          max(b[2] for b in boxes), max(b[3] for b in boxes))
        else:
            local_aabb = (dx - w / 2, dy - h / 2, dx + w / 2, dy + h / 2)
        if dw > 0 or dh > 0:
            if drill_oblong:
                dhx, dhy = _capsule_halves(dw, dh, co, si)
            else:
                dd = max(dw, dh) / 2.0
                dhx = dhy = dd
            db = (dx - dhx, dy - dhy, dx + dhx, dy + dhy)
            local_aabb = (min(local_aabb[0], db[0]), min(local_aabb[1], db[1]),
                          max(local_aabb[2], db[2]), max(local_aabb[3], db[3]))
    else:
        if shape_s == "circle":
            d = max(w, h) / 2.0
            hx = hy = d
        elif shape_s == "oval":
            hx, hy = _capsule_halves(w, h, co, si)
        elif shape_s == "roundrect":
            rn = _child(sub, "roundrect_rratio")
            rr = _f(rn[1]) if rn and len(rn) > 1 else 0.25
            hx, hy = _roundrect_halves(w, h, rr * min(w, h), co, si)
        else:
            hx, hy = _rot_rect_halves(w, h, co, si)
        if dw > 0 or dh > 0:
            if drill_oblong:
                dhx, dhy = _capsule_halves(dw, dh, co, si)
            else:
                dd = max(dw, dh) / 2.0
                dhx = dhy = dd
            hx, hy = max(hx, dhx), max(hy, dhy)
        local_aabb = (dx - hx, dy - hy, dx + hx, dy + hy)

    # 板坐标（用转换后的 rotation_index × 90°）
    thb = math.radians(fp_rot_idx * 90.0)
    cb, sb = math.cos(thb), math.sin(thb)
    ax, ay = fp_anchor
    center = (ax + dx * cb + dy * sb, ay - dx * sb + dy * cb)
    aabb = pm.rotate_aabb(local_aabb, fp_rot_idx * 90.0, fp_anchor)
    # KiCad 内部 1nm 整数坐标：对 board-space 坐标取整到 nm，避免 float 末位造成栅格边界像素翻转
    center = (round(center[0], 6), round(center[1], 6))
    aabb = tuple(round(float(v), 6) for v in aabb)
    return pm.Pad(
        ref=ref, number=number, netcode=int(netcode), net_id=net_id,
        layers=layers, aabb=aabb, center=center, rel_offset=(dx, dy),
        size=(w, h), shape=_SHAPE_TO_INT.get(shape_s, 0),
        angle_deg=pat_deg, drill=(0.0, 0.0), attribute=0,
        prop=0, local_aabb=local_aabb)


def parse_model_text(src_path: str, board: str) -> Tuple[pm.PcbModel, List[bool]]:
    """解析 .kicad_pcb 文本 → (PcbModel, fixed_flags[按 model.footprints 顺序])。"""
    with open(src_path, "r", encoding="utf-8", errors="replace") as fh:
        root = _sexp_parse_pcb(fh.read())
    if not isinstance(root, list) or not root or root[0] != "kicad_pcb":
        raise ValueError("不是有效的 .kicad_pcb（根节点异常）")

    top_edges: List[Tuple[List[Any], str, List[Tuple[float, float]]]] = []
    fp_edge_boxes: List[Tuple[float, float, float, float]] = []
    fp_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    fps: List[pm.Footprint] = []
    fixed_flags: List[bool] = []
    zero_pad: List[str] = []
    fp_index = 0

    def _ep_pts(pts: Sequence[Tuple[float, float]], ax: float, ay: float, rot_deg: float,
                mirror: bool) -> List[Tuple[int, int]]:
        return [_nm_pt(*q) for q in _xf_pts(pts, ax, ay, rot_deg, mirror_x=mirror)]

    def add_fp_edge_points(node: Sequence[Any], ax: float, ay: float, rot_deg: float,
                           mirror: bool = False) -> None:
        for sub in node[2:]:
            if not (isinstance(sub, list) and sub and sub[0] in _FP_EDGE_TAGS):
                continue
            if _edge_layer(sub) != "Edge.Cuts":
                continue
            pts = _item_points(sub, sub[0])
            if not pts:
                continue
            pts_w = _xf_pts(pts, ax, ay, rot_deg, mirror_x=mirror)
            bb = _bbox_pts(pts_w, expand=_stroke_width(sub) / 2.0)
            if bb:
                fp_edge_boxes.append(bb)
            kind = str(sub[0]).split("_", 1)[-1]
            if kind in ("line", "arc"):
                s = _pair(_child(sub, "start"))
                e = _pair(_child(sub, "end"))
                if s and e:
                    a, b = _ep_pts([s, e], ax, ay, rot_deg, mirror)
                    if a != b:
                        fp_edges.append((a, b))
            elif kind == "rect":
                s = _pair(_child(sub, "start"))
                e = _pair(_child(sub, "end"))
                if s and e:
                    c = _ep_pts([(s[0], s[1]), (e[0], s[1]), (e[0], e[1]), (s[0], e[1])],
                                ax, ay, rot_deg, mirror)
                    for i in range(4):
                        if c[i] != c[(i + 1) % 4]:
                            fp_edges.append((c[i], c[(i + 1) % 4]))
            elif kind == "poly":
                pp = _pts_of_poly(sub)
                if len(pp) > 1:
                    kk = _ep_pts(pp, ax, ay, rot_deg, mirror)
                    if kk[0] != kk[-1]:
                        kk.append(kk[0])
                    for i in range(len(kk) - 1):
                        if kk[i] != kk[i + 1]:
                            fp_edges.append((kk[i], kk[i + 1]))

    for node in root[1:]:
        if not (isinstance(node, list) and node):
            continue
        tag = node[0] if isinstance(node[0], str) else ""
        if tag in _EDGE_TAGS and tag.startswith("gr_"):
            if _edge_layer(node) == "Edge.Cuts":
                pts = _item_points(node, tag)
                if pts:
                    top_edges.append((node, tag, pts))
            continue
        if tag != "footprint":
            continue

        this_idx = fp_index
        fp_index += 1
        name = str(node[1]) if len(node) > 1 else ""
        libname = name.split(":", 1)[1] if ":" in name else name
        libname = libname or "fp"
        layer_s = "F.Cu"
        ax = ay = raw_deg = 0.0
        locked = False
        ref = ""
        pad_nodes: List[List[Any]] = []
        for sub in node[2:]:
            if not (isinstance(sub, list) and sub):
                continue
            t = sub[0]
            if t == "layer":
                layer_s = str(sub[1]) if len(sub) > 1 else layer_s
            elif t == "at":
                ax, ay = _f(sub[1]), _f(sub[2])
                raw_deg = _f(sub[3]) if len(sub) > 3 else 0.0
            elif t == "locked":
                locked = (len(sub) == 1) or (str(sub[1]).lower() in ("yes", "true", "1"))
            elif t == "property" and len(sub) >= 3 and str(sub[1]) == "Reference":
                ref = str(sub[2])
            elif t == "fp_text" and len(sub) >= 3 and str(sub[1]) == "reference":
                ref = str(sub[2])
            elif t == "pad":
                pad_nodes.append(sub)
        if not ref:
            ref = f"@{libname}#{this_idx}"
        fp_layer = 0 if layer_s == "F.Cu" else (1 if layer_s == "B.Cu" else 0)
        rot_idx = pm.convert_rotation_index(raw_deg)

        add_fp_edge_points(node, ax, ay, raw_deg, mirror=False)

        pads: List[pm.Pad] = []
        for pn in pad_nodes:
            pad = _parse_pad(pn, ref, raw_deg, rot_idx, (ax, ay), fp_layer)
            if pad is not None:
                pads.append(pad)
        if not pads:
            zero_pad.append(ref)
            continue
        is_fixed = bool(locked) or any(k in libname.upper() for k in bx._MECH_HINTS) \
            or (not any(p.net_id for p in pads))
        fixed_flags.append(is_fixed)
        # DQN/PcbEnv/order_plan 需要 footprint 的 hull AABB（θ=0 局部 + 当前转换角全局）；
        # 由 pad 的 local_aabb 并集计算（与 pcb_model.Footprint 口径一致）。
        lx0 = min(p.local_aabb[0] for p in pads)
        ly0 = min(p.local_aabb[1] for p in pads)
        lx1 = max(p.local_aabb[2] for p in pads)
        ly1 = max(p.local_aabb[3] for p in pads)
        local_hull = (float(lx0), float(ly0), float(lx1), float(ly1))
        hull_aabb = pm.rotate_aabb(local_hull, rot_idx * 90.0, (ax, ay))
        fps.append(pm.Footprint(
            ref=ref, fpid=libname, anchor=(ax, ay),
            rotation_deg_raw=raw_deg, rotation_index=rot_idx,
            layer=fp_layer, flipped=(fp_layer == 1),
            hull_aabb=tuple(float(v) for v in hull_aabb), pads=tuple(pads),
            local_hull_aabb=local_hull))

    if not top_edges:
        raise ValueError("找不到 Edge.Cuts 板框几何")
    # 确定性板框 bbox：
    # KiCad 10 的 GetBoardPolygonOutlines 对部分板存在跨进程不稳定：
    #   strict 成功（闭合顶层轮廓）→ 顶层中心线并集 top_c；
    #   失败/推断（开放边、重复边、封装内嵌开放轮廓）→ 全部 Edge.Cuts 按 stroke/2 外扩并集 all_e。
    # 这里用几何拓扑做确定性判定（端点按 0.001mm 归并；层内/封装内嵌轮廓都参与判定）。
    from collections import Counter as _Counter
    deg: Dict[Tuple[int, int], int] = _Counter()
    edge_norm: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    top_boxes_c: List[Tuple[float, float, float, float]] = []
    all_boxes_e: List[Tuple[float, float, float, float]] = []

    def _add_top_edge(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        if a == b:
            return
        deg[a] += 1
        deg[b] += 1
        edge_norm.append(tuple(sorted((a, b))))

    for node, tag, pts in top_edges:
        bb = _bbox_pts(pts)
        if bb:
            top_boxes_c.append(bb)
        be = _bbox_pts(pts, expand=_stroke_width(node) / 2.0)
        if be:
            all_boxes_e.append(be)
        base = tag[3:]
        if base in ("line", "arc"):
            s = _pair(_child(node, "start"))
            e = _pair(_child(node, "end"))
            if s and e:
                _add_top_edge(_nm_pt(*s), _nm_pt(*e))
        elif base == "rect":
            s = _pair(_child(node, "start"))
            e = _pair(_child(node, "end"))
            if s and e:
                c = [_nm_pt(s[0], s[1]), _nm_pt(e[0], s[1]),
                     _nm_pt(e[0], e[1]), _nm_pt(s[0], e[1])]
                for i in range(4):
                    _add_top_edge(c[i], c[(i + 1) % 4])
        # gr_poly / gr_circle 是闭合轮廓，不产生开放端点；也不参与 deg1 判定
    all_boxes_e.extend(fp_edge_boxes)

    top_deg1 = any(d == 1 for d in deg.values())
    top_dup = sum(c - 1 for c in _Counter(edge_norm).values() if c > 1)
    fdeg: Dict[Tuple[int, int], int] = _Counter()
    for a, b in fp_edges:
        fdeg[a] += 1
        fdeg[b] += 1
    fp_deg1 = any(d == 1 for d in fdeg.values())
    failish = bool(top_deg1 or top_dup > 0 or fp_deg1)
    bbox = _union_bbox(all_boxes_e if failish else top_boxes_c)
    if bbox is None:
        raise ValueError("找不到 Edge.Cuts 板框几何")
    bbox = tuple(round(float(v), 6) for v in bbox)
    if bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
        raise ValueError(f"板框 bbox 非法：{bbox}")

    net_pads: Dict[str, List[pm.Pad]] = {}
    for fp in fps:
        for pad in fp.pads:
            if pad.net_id is not None:
                net_pads.setdefault(pad.net_id, []).append(pad)
    nets = {
        name: pm.Net(net_id=name, pads=tuple(sorted(lst, key=lambda p: (p.ref, p.number))),
                     is_power=pm.is_power_net(name))
        for name, lst in net_pads.items()
    }
    model = pm.PcbModel(
        path=src_path, footprints=tuple(fps), vias=(),
        nets=nets,
        board_outline=pm.BoardOutline(bbox=bbox, outline_count=1, slots=(), inferred=False),
        keepouts=(), zero_pad_footprints=tuple(zero_pad), standalone_pads=0)
    return model, fixed_flags


# ===================== 单板 / 目录 =====================


def _archive_dir_name(name: str) -> str:
    """实际数据归档对超长板名的改名规则：前 48 字符 + "_" + md5(原名)[:8]。"""
    if len(name) <= 48:
        return name
    return name[:48] + "_" + hashlib.md5(name.encode("utf-8")).hexdigest()[:8]


def _pick_pcb_in_dir(d: str) -> Optional[str]:
    names = [n for n in sorted(os.listdir(d))
             if n.endswith(".kicad_pcb") and not n.endswith("best_layout.kicad_pcb")]
    if not names:
        return None
    base = os.path.basename(d)
    # 同目录存在多份 .kicad_pcb 时：优先 _fixed.kicad_pcb（修复版，含顶层板框），
    # 其次 <dir>.kicad_pcb，再退而求其次排除 -unrou。
    fixed = [n for n in names if n.endswith("_fixed.kicad_pcb")]
    if fixed:
        exact = base + "_fixed.kicad_pcb"
        return os.path.join(d, exact if exact in fixed else fixed[0])
    exact = base + ".kicad_pcb"
    if exact in names:
        return os.path.join(d, exact)
    good = [n for n in names if "-unrou" not in n.lower()]
    return os.path.join(d, good[0] if good else names[0])


def _source_of_board(board: str, src: str) -> Optional[str]:
    """按 split/输出板名找源 .kicad_pcb；兼容归档目录名截断+md5 后缀。"""
    seen = set()
    for dn in (board, _archive_dir_name(board)):
        if dn in seen:
            continue
        seen.add(dn)
        d = os.path.join(src, dn)
        if os.path.isdir(d):
            p = _pick_pcb_in_dir(d)
            if p:
                return p
    return None


def _boards_of(src: str) -> List[str]:
    return sorted(
        d for d in os.listdir(src)
        if os.path.isdir(os.path.join(src, d)) and _pick_pcb_in_dir(os.path.join(src, d))
    )


def _entry_of(path: str, board: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    return {"board": board, "ok": True, "skipped": False, "path": path,
            "bytes": os.path.getsize(path), "meta": meta}


def _process_one(src: str, board: str, out: str, overwrite: bool,
                 density_max: Optional[float]) -> Dict[str, Any]:
    src_path = _source_of_board(board, src)
    if not src_path:
        raise FileNotFoundError(f"找不到板 {board} 的 .kicad_pcb")
    dst = os.path.join(out, "boards", f"{board}.npz")
    if os.path.isfile(dst) and not overwrite:
        return {"board": board, "ok": True, "skipped": True, "path": dst,
                "bytes": os.path.getsize(dst)}
    t0 = time.perf_counter()
    model, fixed_flags = parse_model_text(src_path, board)
    arrays = bx.build_x(model, src_path, board, density_max=density_max,
                        fixed_flags=fixed_flags)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, **arrays)
    return {
        "board": board, "ok": True, "skipped": False, "path": dst,
        "seconds": round(time.perf_counter() - t0, 3),
        "bytes": os.path.getsize(dst),
        "meta": json.loads(str(arrays["meta"])),
    }


def _split_board_names(split_file: str) -> set:
    with open(split_file, encoding="utf-8") as fh:
        d = json.load(fh)
    names = set()
    if "groups" in d:
        for g in ("train", "val", "test"):
            names.update(str(x) for x in d["groups"].get(g, []))
        return names
    for e in d.get("boards", []):
        if isinstance(e, str):
            rel = e
        else:
            rel = e.get("rel") or e.get("path") or e.get("board") or e.get("name") or ""
        p = Path(str(rel).replace("\\", "/"))
        names.add(p.parent.name if p.suffix else p.name)
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description="纯文本解析 .kicad_pcb 生成 raw x（无需 KiCad）")
    ap.add_argument("--src", required=False, default=None, help="板根目录（每个子目录一块板）")
    ap.add_argument("--out", default=os.path.join("result", "x_all"))
    ap.add_argument("--boards", nargs="*", default=None, help="只处理这些板")
    ap.add_argument("--split-file", default=None,
                    help="只转换该清单里的板（result/splits_full.json 或官方 splits.json）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--density-max", type=float, default=None)
    ap.add_argument("--check", action="store_true", help="只校验已有 npz")
    ap.add_argument("--preflight", action="store_true", help="只打印解析器诊断")
    args = ap.parse_args()

    if args.preflight:
        print(json.dumps({"parser": "build_x_text", "python": sys.version.split()[0],
                          "platform": sys.platform, "ok": True}, ensure_ascii=False))
        return 0
    if not args.src:
        print("缺少 --src")
        return 2
    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    if not os.path.isdir(src):
        print(f"源目录不存在：{src}")
        return 2
    os.makedirs(os.path.join(out, "boards"), exist_ok=True)

    if args.check:
        files = sorted(os.path.join(out, "boards", f)
                       for f in os.listdir(os.path.join(out, "boards")) if f.endswith(".npz"))
        if args.limit:
            files = files[:args.limit]
        if not files:
            print("没有 npz 可检查")
            return 2
        bad = 0
        for p in files:
            try:
                r = bx._validate_npz(p)
                print(f"OK  {os.path.basename(p):50s} N={r['N']:3d} M={r['M']:4d} K={r['K']:3d} {r['bytes']/1024:.1f} KiB")
            except Exception as e:
                bad += 1
                print(f"BAD {os.path.basename(p)}: {e}")
        print(f"\n检查 {len(files)}，失败 {bad}")
        return 1 if bad else 0

    if args.boards:
        boards = list(args.boards)
    elif args.split_file:
        want = sorted(_split_board_names(args.split_file))
        boards = [b for b in want if _source_of_board(b, src)]
        missing = [b for b in want if not _source_of_board(b, src)]
        print(f"split 过滤：清单 {len(want)} 块｜源里匹配 {len(boards)} 块｜缺失 {len(missing)} 块"
              + (f"（例：{missing[:3]}）" if missing else ""))
    else:
        boards = _boards_of(src)
    if args.limit:
        boards = boards[:args.limit]
    if not boards:
        print(f"{src} 下没有可处理的板")
        return 2

    print(f"文本解析源 {src}｜输出 {out}｜板数 {len(boards)}｜workers {args.workers}")
    errors_path = os.path.join(out, "errors.jsonl")
    entries: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    if args.workers <= 1:
        for i, b in enumerate(boards, 1):
            try:
                r = _process_one(src, b, out, args.overwrite, args.density_max)
                entries.append(r)
                print(f"[{i}/{len(boards)}] {b[:56]:56s} "
                      f"{'skip' if r.get('skipped') else str(r.get('seconds')) + 's'}")
            except Exception:
                err = {"board": b, "error": traceback.format_exc()}
                with open(errors_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(err, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(boards)}] {b}: ERROR")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_process_one, src, b, out, args.overwrite,
                              args.density_max): b for b in boards}
            for i, fut in enumerate(as_completed(futs), 1):
                b = futs[fut]
                try:
                    r = fut.result()
                    entries.append(r)
                    print(f"[{i}/{len(boards)}] {b[:56]:56s} "
                          f"{'skip' if r.get('skipped') else str(r.get('seconds')) + 's'}")
                except Exception:
                    err = {"board": b, "error": traceback.format_exc()}
                    with open(errors_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(err, ensure_ascii=False) + "\n")
                    print(f"[{i}/{len(boards)}] {b}: ERROR")

    entries = sorted(entries, key=lambda r: r["board"])
    index = {
        "schema_version": bx.SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": "text",
        "src": src,
        "out": out,
        "grid": bx.GRID,
        "coarse": bx.COARSE,
        "sigma_cells": bx.SIGMA_CELLS,
        "type_names": bx.TYPE_NAMES,
        "n_boards": len(entries),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "boards": entries,
    }
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    print(f"\n完成 {len(entries)} 块，耗时 {index['elapsed_s']}s；索引 {os.path.join(out, 'index.json')}")
    return 0 if len(entries) == len(boards) else 1


if __name__ == "__main__":
    raise SystemExit(main())
