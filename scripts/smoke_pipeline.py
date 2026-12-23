# -*- coding: utf-8 -*-
"""正式跑全量前的一站式冒烟测试（文本解析 → 打包 → VGAE → 轨迹 → 下游 → 证据校验）。

只取少量板（默认 12 块：train/val/test = 6/3/3）跑通完整链路：
  1. 环境预检（Python/numpy/torch/可选 CUDA）
  2. build_x_text 文本转换 + --check（+ 可选 --ref-x 对拍 compare_x）
  3. x_slot_stats + pack_x + pack_x --check
  4. VGAE 1 epoch（生成 model.pt）
  5. build_downstream_trajectories（random 负轨迹）
  6. train_downstream 1 epoch（vaeg 图分支）并校验证据文件
  7. 汇总写 <work>/smoke_summary.json；全部通过退出码 0，否则 1

用法（服务器上，单行）：
  python scripts/smoke_pipeline.py --src ~/work/pcbdata/boards_flat --split-file result/splits_full.json --device cuda --workers 8
  python scripts/smoke_pipeline.py --src ~/work/pcbdata/boards_flat --split-file result/splits_full.json --device cpu --workers 4
本地对拍（可选）：
  python scripts/smoke_pipeline.py --src E:/PCB_AI/b0_fixed --ref-x result/x_b0 --boards <板名...> --device cpu --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import build_x_text as bxt


def _run(name: str, cmd: Sequence[str], *, timeout: float, log_path: str) -> subprocess.CompletedProcess:
    line = " ".join(str(c) for c in cmd)
    print(f"\n[smoke] >>> {name}\n         {line}", flush=True)
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           env=os.environ.copy())
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{name} 超时（{timeout:.0f}s）：{line}")
    dt = time.perf_counter() - t0
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {name} (rc={r.returncode}, {dt:.2f}s) =====\n{line}\n")
        fh.write(r.stdout[-20000:])
        if r.stderr:
            fh.write("\n--- stderr ---\n" + r.stderr[-8000:])
    if r.returncode != 0:
        print(f"[smoke] FAIL {name} rc={r.returncode} ({dt:.1f}s)")
        print((r.stdout or "")[-2500:])
        print((r.stderr or "")[-1500:])
        raise RuntimeError(f"{name} 失败 rc={r.returncode}")
    print(f"[smoke] ok   {name} ({dt:.1f}s)", flush=True)
    return r


def _load_split_groups(path: str) -> Dict[str, List[str]]:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    g = d.get("groups", d)
    return {k: sorted(str(x) for x in g.get(k, [])) for k in ("train", "val", "test")}


def _select_boards(src: str, args: argparse.Namespace) -> (List[str], Dict[str, List[str]], str):
    all_boards = bxt._boards_of(src)
    all_set = set(all_boards)
    if args.boards:
        chosen = [b for b in args.boards if b in all_set]
        missing = [b for b in args.boards if b not in all_set]
        if missing:
            raise ValueError(f"--boards 里有不存在的板：{missing[:3]}")
        if len(chosen) < 3:
            raise ValueError("至少需要 3 块板（train/val/test 各 >=1）")
        n = len(chosen)
        nv = max(1, n // 4)
        nt = max(1, n // 4)
        groups = {"train": chosen[:n - nv - nt], "val": chosen[n - nv - nt:n - nt],
                  "test": chosen[n - nt:]}
        return chosen, groups, "boards_arg"
    if args.split_file and os.path.isfile(args.split_file):
        sg = _load_split_groups(args.split_file)
        tr = [b for b in sg["train"] if b in all_set][:6]
        va = [b for b in sg["val"] if b in all_set][:3]
        te = [b for b in sg["test"] if b in all_set][:3]
        if len(tr) >= 1 and len(va) >= 1 and len(te) >= 1:
            groups = {"train": tr, "val": va, "test": te}
            chosen = tr + va + te
            return chosen, groups, f"official_split_subset({args.split_file})"
    n = max(3, int(args.n_boards))
    chosen = all_boards[:min(n, len(all_boards))]
    if len(chosen) < 3:
        raise ValueError(f"源目录可处理板不足 3 块：{len(chosen)}")
    n = len(chosen)
    nv = max(1, n // 4)
    nt = max(1, n // 4)
    groups = {"train": chosen[:n - nv - nt], "val": chosen[n - nv - nt:n - nt],
              "test": chosen[n - nt:]}
    return chosen, groups, "synthetic_smoke_split"


def _require_files(paths: Sequence[str], what: str) -> None:
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise RuntimeError(f"{what} 缺少产物：{missing[:8]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="全链路冒烟测试（少量板）")
    ap.add_argument("--src", required=True, help="板根目录（每个子目录一块板，如 ~/work/pcbdata/boards_flat）")
    ap.add_argument("--split-file", default=None, help="官方 split/manifest；用于抽取 smoke 子集（找不到则自动用合成 split）")
    ap.add_argument("--ref-x", default=None, help="可选：KiCad 版 raw x 目录，用于 compare_x 对拍（本地 b0 冒烟）")
    ap.add_argument("--out", default=os.path.join("result", "smoke_pipeline"))
    ap.add_argument("--boards", nargs="*", default=None, help="直接指定板名（否则自动抽）")
    ap.add_argument("--n-boards", type=int, default=12, help="无 split/boards 时抽取的板数")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu / cuda / cuda:0")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=1200.0, help="单个子进程超时秒")
    ap.add_argument("--keep", action="store_true", help="保留旧 smoke 目录（默认清空重建）")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    if not os.path.isdir(src):
        print(f"源目录不存在：{src}")
        return 2
    if out == os.path.abspath(ROOT):
        print("拒绝 --out 指向仓库根")
        return 2
    if os.path.isdir(out) and not args.keep:
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "smoke.log")
    if os.path.isfile(log_path):
        os.remove(log_path)

    py = sys.executable
    summary: Dict[str, Any] = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "python": py, "platform": platform.platform(),
                               "src": src, "out": out, "device": args.device}
    t_all = time.perf_counter()
    try:
        # ---- 0. 环境预检 ----
        print(f"[smoke] python={sys.version.split()[0]} torch={torch.__version__} "
              f"numpy={np.__version__} cuda_available={torch.cuda.is_available()}")
        if args.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("指定了 --device cuda 但 torch.cuda.is_available()=False")
            idx = torch.device(args.device).index or 0
            free_b, total_b = torch.cuda.mem_get_info(idx)
            print(f"[smoke] gpu={torch.cuda.get_device_name(idx)} "
                  f"free={free_b / 1024**3:.1f}GiB total={total_b / 1024**3:.1f}GiB")
            summary["gpu"] = {"name": torch.cuda.get_device_name(idx),
                              "free_gb": round(free_b / 1024**3, 2)}
        _run("build_x_text --preflight", [py, "scripts/build_x_text.py", "--preflight"],
             timeout=60, log_path=log_path)

        # ---- 1. 选板 ----
        chosen, groups, split_source = _select_boards(src, args)
        print(f"[smoke] 选中 {len(chosen)} 板（{split_source}）：train={len(groups['train'])} "
              f"val={len(groups['val'])} test={len(groups['test'])}")
        summary.update({"chosen_boards": chosen, "split_source": split_source,
                        "groups": {k: len(v) for k, v in groups.items()}})
        split_path = os.path.join(out, "tiny_split.json")
        with open(split_path, "w", encoding="utf-8") as fh:
            json.dump({"smoke": True, "source": split_source, "groups": groups}, fh,
                      ensure_ascii=False, indent=2)

        # ---- 2. 文本转换 + 校验（+ 可选对拍）----
        x_dir = os.path.join(out, "x")
        _run("build_x_text convert", [py, "scripts/build_x_text.py", "--src", src, "--out", x_dir,
                                      "--boards", *chosen, "--workers", str(args.workers),
                                      "--overwrite"], timeout=args.timeout, log_path=log_path)
        _run("build_x_text --check", [py, "scripts/build_x_text.py", "--src", src,
                                      "--out", x_dir, "--check"], timeout=300, log_path=log_path)
        _require_files([os.path.join(x_dir, "boards", f"{b}.npz") for b in chosen], "文本 x")
        if args.ref_x:
            ref_report = os.path.join(out, "compare_ref.json")
            r = _run("compare_x vs ref", [py, "scripts/compare_x.py", "--a", os.path.abspath(args.ref_x),
                                          "--b", x_dir, "--report", ref_report],
                     timeout=300, log_path=log_path)
            with open(ref_report, encoding="utf-8") as fh:
                cmp_rep = json.load(fh)
            print("[smoke] compare summary:",
                  json.dumps(cmp_rep["summary"]["bbox_diff_distribution"], ensure_ascii=False))
            summary["ref_compare"] = cmp_rep["summary"]

        # ---- 3. 槽位统计 + 打包 ----
        slot_path = os.path.join(out, "slot_stats.json")
        _run("x_slot_stats", [py, "scripts/x_slot_stats.py", "--src", x_dir, "--out", slot_path],
             timeout=120, log_path=log_path)
        with open(slot_path, encoding="utf-8") as fh:
            st = json.load(fh)
        slots = {k: int(st["fields"][k]["next_pow2_max"]) for k in ("N", "M", "K")}
        # 最小槽位下限
        slots["N"] = max(slots["N"], 8)
        slots["M"] = max(slots["M"], 8)
        slots["K"] = max(slots["K"], 4)
        print(f"[smoke] smoke 槽位：N={slots['N']} M={slots['M']} K={slots['K']}")
        summary["slots"] = slots
        packed = os.path.join(out, "x_packed")
        _run("pack_x", [py, "scripts/pack_x.py", "--src", x_dir, "--out", packed,
                        "--n-slots", str(slots["N"]), "--m-slots", str(slots["M"]),
                        "--k-slots", str(slots["K"]), "--workers", str(args.workers),
                        "--overwrite"], timeout=args.timeout, log_path=log_path)
        _run("pack_x --check", [py, "scripts/pack_x.py", "--src", x_dir, "--out", packed,
                                "--n-slots", str(slots["N"]), "--m-slots", str(slots["M"]),
                                "--k-slots", str(slots["K"]), "--check"],
             timeout=300, log_path=log_path)

        # ---- 4. VGAE 1 epoch ----
        vgae_out = os.path.join(out, "vgae")
        vgae_cmd = [py, "scripts/vgae_g.py", "--src", os.path.join(packed, "boards"),
                    "--split-file", split_path, "--out", vgae_out, "--device", args.device,
                    "--epochs", "1", "--batch-size", "4", "--d", "16", "--patience", "1",
                    "--threads", str(args.threads), "--seed", "1"]
        _run("vgae_g 1 epoch", vgae_cmd, timeout=args.timeout, log_path=log_path)
        _require_files([os.path.join(vgae_out, "report.json"), os.path.join(vgae_out, "model.pt"),
                        os.path.join(vgae_out, "test_predictions.npz")], "VGAE")
        with open(os.path.join(vgae_out, "report.json"), encoding="utf-8") as fh:
            vrep = json.load(fh)
        if not (np.isfinite(vrep["test_auc"]) and np.isfinite(vrep["test_ap"])):
            raise RuntimeError(f"VGAE smoke test 指标非有限：{vrep}")
        print(f"[smoke] vgae test auc={vrep['test_auc']:.4f} ap={vrep['test_ap']:.4f}")
        summary["vgae"] = {"test_auc": vrep["test_auc"], "test_ap": vrep["test_ap"]}

        # ---- 5. 轨迹 ----
        traj_out = os.path.join(out, "trajectories")
        _run("build_downstream_trajectories", [py, "scripts/build_downstream_trajectories.py",
                                               "--x-dir", x_dir, "--split-file", split_path,
                                               "--out", traj_out, "--mode", "random",
                                               "--workers", str(min(args.workers, 4))],
             timeout=args.timeout, log_path=log_path)
        _require_files([os.path.join(traj_out, "index.json"),
                        os.path.join(traj_out, "expert_orders.npz"),
                        os.path.join(traj_out, "dqn_actions.npz"),
                        os.path.join(traj_out, "dqn_fingerprint.json")], "trajectories")

        # ---- 6. 下游 1 epoch + 证据 ----
        ds_out = os.path.join(out, "downstream")
        _run("train_downstream 1 epoch (vaeg)", [py, "scripts/train_downstream.py",
                                                 "--x-dir", x_dir, "--traj-dir", traj_out,
                                                 "--split-file", split_path, "--out", ds_out,
                                                 "--graph-branch", "vaeg",
                                                 "--graph-ckpt", os.path.join(vgae_out, "model.pt"),
                                                 "--device", args.device, "--workers", "0",
                                                 "--epochs", "1", "--patience", "1",
                                                 "--batch-size", "4", "--eval-batch-size", "4",
                                                 "--threads", str(args.threads)],
             timeout=args.timeout, log_path=log_path)
        need = [
            "config.json", "code_version.json", "data_manifest.json", "README.md",
            "splits/train_boards.json", "splits/val_boards.json", "splits/test_boards.json",
            "trajectories/expert_orders.npz", "trajectories/dqn_actions.npz",
            "eval/val_manifest.json", "eval/test_manifest.json",
            "eval/val_predictions.csv", "eval/test_predictions.csv",
            "eval/metrics.json", "eval/per_progress.csv",
            "train/history.csv", "train/best.pt", "train/stdout.log",
            "audit/progress_balance.csv", "audit/board_leakage_check.json",
            "audit/label_conflicts.json", "audit/sample_states.npz",
        ]
        _require_files([os.path.join(ds_out, p) for p in need], "downstream 证据")
        with open(os.path.join(ds_out, "audit", "board_leakage_check.json"), encoding="utf-8") as fh:
            leak = json.load(fh)
        with open(os.path.join(ds_out, "audit", "label_conflicts.json"), encoding="utf-8") as fh:
            conf = json.load(fh)
        with open(os.path.join(ds_out, "eval", "metrics.json"), encoding="utf-8") as fh:
            met = json.load(fh)
        if not leak.get("pass"):
            raise RuntimeError(f"board_leakage_check 未通过：{leak}")
        if conf.get("val", {}).get("n_conflicts", -1) != 0 or conf.get("test", {}).get("n_conflicts", -1) != 0:
            raise RuntimeError(f"label_conflicts 未通过：{conf}")
        if not (met["test"]["n"] > 0 and met["val"]["n"] > 0):
            raise RuntimeError(f"评测 state 数为 0：{met}")
        print(f"[smoke] downstream test n={met['test']['n']} auc={met['test']['auc']:.4f} "
              f"ap={met['test']['ap']:.4f} progress_only_auc={met['test']['progress_only_auc']:.4f}")
        summary["downstream"] = {"val": met["val"], "test": met["test"],
                                 "best_epoch": met.get("best_epoch")}
        summary["status"] = "PASS"
    except Exception as e:
        summary["status"] = "FAIL"
        summary["error"] = f"{type(e).__name__}: {e}"
        print(f"\n[smoke] FAILED: {e}")
    summary["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    with open(os.path.join(out, "smoke_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\n[smoke] {summary['status']} elapsed={summary['elapsed_s']}s "
          f"summary={os.path.join(out, 'smoke_summary.json')} log={log_path}")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
