"""补全选板阶段缺失的训练必需字段（pad 数 / 铜层数 / net→pad 对数 / 布线规模）。

为什么需要这一步：
`scripts/kicad_board_scan.py scan` 产出的 `scan_all.json` 只统计到「元件数 / net 数 / 板框」，
但训练管线还硬依赖另外三项，缺任何一项都无法判断一块板能否进训练：
  - `pad_total`        → `env/obs_spec.py` 的 `PAD_MAX=80` 是按 pad 总数定的；
  - `net_pad_pairs`    → HPWL 奖励需要 net→pad 归属，没有归属就算不出 HPWL；
  - `copper_layer_count` → 层数决定观测通道与布线空间。

做法：**零侵入**。不改 `utils/kicad_board_scan.py`（1304 行、被测试引用），
只复用它的 S-expression 解析器 `_sexp_parse`，另存一份 `scan_extra.json`，
由 `analyze_distribution.py --extra` 按 `rel` 合并。

无需 KiCad DLL；纯文本解析，436 文件约 1-3 分钟。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.kicad_board_scan import _sexp_parse  # noqa: E402  复用现有解析器，避免第二份实现
from utils.kicad_board_scan import _FIXED_KEYWORDS  # noqa: E402  固定件判定口径与扫描阶段保持一致

DEF_SRC = os.path.join("E:\\PCB_AI\\环境重构\\kicad-native-batch_extracted", "kicad-native-batch")
DEF_OUT = os.path.join("result", "kicad_board_scan", "scan_extra.json")


def _pad_net_name(sub: List[Any]) -> str:
    """从 `(net ...)` 子节点取网络名；两种格式兼容（原生 / EasyEDA）。"""
    for p in sub[1:]:
        if not (isinstance(p, list) and p and p[0] == "net"):
            continue
        if len(p) >= 3:
            return str(p[2]) if p[2] else ""
        if len(p) == 2:
            return str(p[1]) if not str(p[1]).isdigit() else ""
    return ""


def extract_one(path: str, root=None) -> Dict[str, Any]:
    """解析单个板，返回补充字段 dict（失败抛异常，由调用方记录）。

    Args:
        root: 已解析好的 S-expression 树（可选）。给出时跳过文件读取与解析，
              供大规模扫描时与 `analyze_pcb_text` 共用同一次解析结果。
    """
    if root is None:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            root = _sexp_parse(fh.read())
    if not isinstance(root, list) or not root or root[0] != "kicad_pcb":
        raise RuntimeError("不是有效的 .kicad_pcb（根节点异常）")

    copper: List[str] = []
    pad_total = 0
    pads_with_net = 0
    pads_no_net = 0
    net_pad_pairs = 0
    net_names: set = set()
    tracks = 0
    vias = 0
    zones = 0
    fp_without_pad = 0
    # 单件粒度（obs 归一化口径：PAD_MAX/NET_MAX 都是**单个元件**的最大值，不是整板总和）
    all_max_pads = 0
    all_max_nets = 0
    mov_max_pads = 0        # 非固定件里的单件最大 pad 数
    mov_max_nets = 0        # 非固定件里的单件最大（去重）net 数

    for node in root[1:]:
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            continue
        tag = node[0]

        if tag == "layers":
            # (layers (0 "F.Cu" signal) (31 "B.Cu" signal) ...)
            for sub in node[1:]:
                if isinstance(sub, list) and len(sub) >= 2 and isinstance(sub[1], str):
                    nm = sub[1]
                    if nm.endswith(".Cu"):
                        copper.append(nm)
        elif tag == "footprint":
            fp_pads = 0
            fname = str(node[1]) if len(node) > 1 else ""
            locked = False
            fp_nets: set = set()
            for sub in node[2:]:
                if not isinstance(sub, list) or not sub:
                    continue
                if sub[0] == "locked":
                    locked = (len(sub) == 1) or (len(sub) > 1 and sub[1] == "yes")
                    continue
                if sub[0] != "pad":
                    continue
                fp_pads += 1
                pad_total += 1
                nm = _pad_net_name(sub)
                if nm:
                    pads_with_net += 1
                    net_pad_pairs += 1
                    net_names.add(nm)
                    fp_nets.add(nm)
                else:
                    pads_no_net += 1
            if fp_pads == 0:
                fp_without_pad += 1
            all_max_pads = max(all_max_pads, fp_pads)
            all_max_nets = max(all_max_nets, len(fp_nets))
            is_fixed = (locked or any(k in fname.upper() for k in _FIXED_KEYWORDS)
                        or not fp_nets)
            if not is_fixed:
                mov_max_pads = max(mov_max_pads, fp_pads)
                mov_max_nets = max(mov_max_nets, len(fp_nets))
        elif tag in ("segment", "arc"):
            tracks += 1
        elif tag == "via":
            vias += 1
        elif tag == "zone":
            zones += 1

    return {
        "pad_total": pad_total,
        "pads_with_net": pads_with_net,
        "pads_no_net": pads_no_net,
        "net_pad_pairs": net_pad_pairs,
        "net_with_pad": len(net_names),
        "copper_layer_count": len(copper),
        "copper_layers": copper,
        "tracks": tracks,
        "vias": vias,
        "zones": zones,
        "fp_without_pad": fp_without_pad,
        "mov_max_pads": mov_max_pads,
        "mov_max_nets": mov_max_nets,
        "all_max_pads": all_max_pads,
        "all_max_nets": all_max_nets,
    }


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="补充 pad 数 / 铜层数 / 布线规模等训练必需字段")
    ap.add_argument("--src", default=DEF_SRC, help="源数据集根目录（只读）")
    ap.add_argument("--out", default=DEF_OUT, help=f"输出 json（默认 {DEF_OUT}）")
    ap.add_argument("--progress-every", type=int, default=50)
    args = ap.parse_args(argv)

    if not os.path.isdir(args.src):
        print(f"[extract] 源目录不存在：{args.src}")
        return 2

    files: List[str] = []
    for root, _d, fns in os.walk(args.src):
        for f in fns:
            if f.lower().endswith(".kicad_pcb"):
                files.append(os.path.join(root, f))
    files.sort()
    total = len(files)
    print(f"[extract] 待解析 {total} 个文件｜源目录 {args.src}")

    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        rel = os.path.relpath(p, args.src)
        try:
            d = extract_one(p)
            d["rel"] = rel
            rows.append(d)
        except Exception as exc:  # 坏文件不中断整体
            errors.append({"rel": rel, "error": f"{type(exc).__name__}: {exc}"})
        if args.progress_every and i % args.progress_every == 0:
            print(f"[extract] {i}/{total}  ok={len(rows)} failed={len(errors)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    payload = {
        "meta": {
            "src_dir": os.path.abspath(args.src),
            "total": total,
            "ok": len(rows),
            "failed": len(errors),
            "engine": "sexp-text",
            "elapsed_s": round(time.time() - t0, 1),
        },
        "rows": rows,
        "errors": errors,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    print(f"[extract] done: total={total} ok={len(rows)} failed={len(errors)} "
          f"用时 {payload['meta']['elapsed_s']}s")
    print(f"[extract] 产物：{os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
