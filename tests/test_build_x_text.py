# -*- coding: utf-8 -*-
"""build_x_text 纯文本解析 / 几何公式的离线单元测试（不需要 KiCad/pcbnew）。"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_x as bx  # noqa: E402
import build_x_text as bxt  # noqa: E402

SYNTH = r"""
(kicad_pcb
  (version 20260206)
  (generator_version "10.0")
  (footprint "Fpkg:R_0805"
    (layer "F.Cu")
    (at 10 20 90)
    (property "Reference" "R1")
    (pad "1" smd roundrect
      (at -1 0 0)
      (size 1.2 0.8)
      (layers "F.Cu" "F.Mask" "F.Paste")
      (roundrect_rratio 0.5)
      (net "01"))
    (pad "2" smd custom
      (at 1 0 0)
      (size 0.000001 0.000001)
      (layers "F.Cu" "F.Mask")
      (net "GND")
      (primitives
        (gr_poly
          (pts (xy -0.1 -0.2) (xy 0.1 -0.2) (xy 0.1 0.2))
          (width 0)
          (fill yes))
        (gr_arc (start 0.1 0.2) (mid 0 0.3) (end -0.1 0.2) (width 0)))))
  (footprint "Fpkg:C_0603"
    (layer "F.Cu")
    (at 30 20 0)
    (property "Reference" "C1")
    (pad "1" smd oval
      (at 0 0 45)
      (size 2 1)
      (layers "F.Cu" "F.Mask")
      (net "01"))
    (pad "2" thru_hole circle
      (at 1 0 0)
      (size 1 1)
      (drill oval 1.2 1.0)
      (layers "*.Cu" "*.Mask")
      (net "GND")))
  (gr_rect
    (start 0 0)
    (end 50 40)
    (stroke (width 0.254) (type default))
    (fill no)
    (layer "Edge.Cuts"))
)
"""


def _write(tmp_path, text):
    d = tmp_path / "b1"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "b1.kicad_pcb"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_escape_unescape_preserves_newline_and_numeric_net():
    root = bxt._sexp_parse_pcb(r'(kicad_pcb (property "Reference" "R\n1\n5") (net "01"))')
    assert root[1][2] == "R\n1\n5"          # \n 反转义为换行
    assert root[2][1] == "01"               # 纯数字 net 名保留


def test_arc_points_major_arc_includes_mid_and_cardinal():
    pts = bxt._arc_points((117.493, 94.293), (115.37168, 89.17168), (120.493, 91.293))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert min(xs) <= 115.37168 + 1e-6
    assert min(ys) <= 89.17168 + 1e-6
    # 端点/中点都在
    assert any(abs(x - 115.37168) < 1e-6 and abs(y - 89.17168) < 1e-6 for x, y in pts)


def test_parse_model_text_and_build_x_arrays(tmp_path):
    src = _write(tmp_path, SYNTH)
    model, flags = bxt.parse_model_text(src, "synthetic")
    assert flags == [False, False]
    assert [fp.ref for fp in model.footprints] == ["R1", "C1"] or \
        {fp.ref for fp in model.footprints} == {"R1", "C1"}
    fpmap = {fp.ref: fp for fp in model.footprints}
    r1 = fpmap["R1"]
    assert r1.fpid == "R_0805" and r1.layer == 0 and r1.rotation_index == 1
    assert np.allclose(model.board_outline.bbox, (0.0, 0.0, 50.0, 40.0))

    # roundrect 圆角在 45° 相对角下：hx=hy? r=0.4, iw=0.4, ih=0 -> 局部相对角 270°
    p1 = [p for p in r1.pads if p.number == "1"][0]
    assert p1.layers == (0,)
    assert np.allclose(p1.local_aabb, (-1.4, -0.6, -0.6, 0.6), atol=1e-6)
    assert p1.net_id == "01"

    # custom：gr_arc width=0 按默认 0.1mm 外扩 0.05；poly 不外扩；pad 相对角 270°（fp 90°、pad 0°）
    p2 = [p for p in r1.pads if p.number == "2"][0]
    assert np.allclose(p2.local_aabb, (0.65, -0.15, 1.2, 0.15), atol=1e-4)

    c1 = fpmap["C1"]
    pc1 = [p for p in c1.pads if p.number == "1"][0]
    h = 0.5 * math.sqrt(0.5) + 0.5
    assert np.allclose(pc1.local_aabb, (-h, -h, h, h), atol=1e-6)
    # circle pad + oval drill(1.2,1.0) 取并集：x 半宽 0.6，y 半宽 0.5
    pc2 = [p for p in c1.pads if p.number == "2"][0]
    assert pc2.layers == (0, 1)
    assert np.allclose(pc2.local_aabb, (0.4, -0.5, 1.6, 0.5), atol=1e-6)

    arrays = bx.build_x(model, src, "synthetic", fixed_flags=flags)
    assert arrays["component_id"].tolist() == [0, 1]
    assert arrays["node_type_id"].shape == (2,)
    assert set(arrays["node_type_id"].tolist()) >= {0, 1}  # R / C
    # schema v2：固有几何 mm（不除板 L/H），由 pad 局部 bbox 并集得出
    assert "node_w_norm" not in arrays and "node_h_norm" not in arrays
    assert arrays["node_w_mm"].dtype == np.float32 and arrays["node_h_mm"].shape == (2,)
    for i in range(2):
        ids = np.arange(arrays["component_pad_ptr"][i],
                        arrays["component_pad_ptr"][i + 1])
        px, py, pw, ph = arrays["pad_x"][ids], arrays["pad_y"][ids], arrays["pad_w"][ids], arrays["pad_h"][ids]
        w_exp = float((px + pw / 2).max() - (px - pw / 2).min())
        h_exp = float((py + ph / 2).max() - (py - ph / 2).min())
        assert arrays["node_w_mm"][i] == pytest.approx(w_exp, abs=1e-5)
        assert arrays["node_h_mm"][i] == pytest.approx(h_exp, abs=1e-5)
    assert arrays["G_net_ptr"].tolist() == [0, 2]
    assert arrays["G_component_ids"].tolist() == [0, 1]
    assert arrays["net_array"].shape == (1, 3)
    assert float(arrays["net_array"][0, 0]) == 2.0
    assert arrays["pad_com_id"].tolist() == [0, 0, 1, 1]
    # GND 是电源网被过滤：pad_net_id 为 -1；"01" 映射到索引 0
    assert arrays["pad_net_id"].tolist() == [0, -1, 0, -1]
    assert arrays["pad_layer_relation"].tolist() == [0, 2, 0, 0]
    assert arrays["spatial_fine"].shape == (3, 200, 200)


def test_archive_dir_hash_and_fixed_preference(tmp_path):
    full = "041215yzz-dan-pian-ji-ji-yu-gd32-de-jian-yi-shu-zi-shi-bo-qi-xiang-mu-6281630d"
    dn = bxt._archive_dir_name(full)
    assert dn == "041215yzz-dan-pian-ji-ji-yu-gd32-de-jian-yi-shu-_b0da8ad7"
    src = tmp_path / "src"
    d = src / dn
    d.mkdir(parents=True)
    # 同目录两份 pcb：fixed 有顶层 Edge.Cuts，unrou 没有 -> 必须优先 fixed
    (d / f"{dn}_fixed.kicad_pcb").write_text(SYNTH, encoding="utf-8")
    no_outline = "\n".join(l for l in SYNTH.splitlines() if "gr_rect" not in l
                           and "start 0 0" not in l and "end 50 40" not in l)
    # 用合法但无顶层 Edge.Cuts 的最小文件
    (d / f"{dn}-unrou.kicad_pcb").write_text("(kicad_pcb (version 20260206))", encoding="utf-8")
    picked = bxt._source_of_board(full, str(src))
    assert picked is not None and picked.endswith("_fixed.kicad_pcb")
    assert bxt._source_of_board("不存在的板", str(src)) is None


def test_compare_script_roundtrip(tmp_path):
    # 冒烟：build_x_text -> npz -> compare_x 自身应完全一致
    src = _write(tmp_path, SYNTH)
    out = tmp_path / "xout"
    import build_x_text as bxt
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_x_text.py"),
                        "--src", str(tmp_path), "--out", str(out), "--workers", "1"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "boards" / "b1.npz").is_file()
    rep = tmp_path / "report.json"
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_x.py"),
                         "--a", str(out), "--b", str(out), "--report", str(rep)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "struct_bad_boards" in r2.stdout
