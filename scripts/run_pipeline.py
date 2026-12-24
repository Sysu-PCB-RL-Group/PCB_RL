# -*- coding: utf-8 -*-
"""总启动脚本：一键串起 VGAE / coverage-PCA 编码器与 field 下游。

默认（总启动开关）：
  * VGAE G 字段编码器 **开启**
  * net_coverage 全局 PCA 编码器 **开启**
  * 先跑/复用各 encoder，再跑 downstream（field backbone，两个 encoder 都接入）

单独消融关闭：
  --disable-vgae      关闭 VGAE，G 字段回退 baseline encoder（g_encoder=baseline）
  --disable-cov-pca   关闭 coverage PCA，sp_cov 回退 baseline CNN（cov_encoder=baseline）
  （两个都关 = full baseline）

分步执行：--only vgae,cov_pca,downstream 或只跑其中某几步；--skip-existing 跳过已存在产物；
--dry-run 只打印命令不执行。

示例（服务器完整跑）：
  python scripts/run_pipeline.py --device cuda --workers 16
只跑 cov_pca + downstream：
  python scripts/run_pipeline.py --device cuda --workers 16 --only cov_pca,downstream
单独消融 VGAE：
  python scripts/run_pipeline.py --device cuda --workers 16 --disable-vgae
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")


def _abs(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def main() -> int:
    ap = argparse.ArgumentParser(description="总启动脚本（VGAE + coverage PCA + downstream）")
    ap.add_argument("--only", default="all",
                    help="all 或逗号分隔的子集：vgae,cov_pca,downstream")
    ap.add_argument("--disable-vgae", action="store_true", help="消融：关闭 VGAE G 编码器")
    ap.add_argument("--disable-cov-pca", action="store_true", help="消融：关闭 coverage PCA 编码器")
    ap.add_argument("--x-dir", default=os.path.join("result", "x_all"))
    ap.add_argument("--packed-dir", default=os.path.join("result", "x_all_packed", "boards"))
    ap.add_argument("--traj-dir", default=os.path.join("result", "trajectories_all"))
    ap.add_argument("--split-file", default=os.path.join("result", "splits_full.json"))
    ap.add_argument("--out-root", default=os.path.join("runs", "pipeline"))
    ap.add_argument("--vgae-out", default=None)
    ap.add_argument("--cov-out", default=None)
    ap.add_argument("--downstream-out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    # VGAE pretrain
    ap.add_argument("--vgae-epochs", type=int, default=100)
    ap.add_argument("--vgae-patience", type=int, default=10)
    ap.add_argument("--vgae-batch-size", type=int, default=64)
    ap.add_argument("--vgae-eval-batch-size", type=int, default=128)
    ap.add_argument("--vgae-lr", type=float, default=1e-3)
    ap.add_argument("--vgae-kl-beta", type=float, default=1e-3)
    # coverage PCA fit
    ap.add_argument("--cov-components", type=int, default=128)
    ap.add_argument("--cov-pairs-per-board", type=int, default=1)
    ap.add_argument("--cov-oversample", type=int, default=32)
    ap.add_argument("--cov-power-iters", type=int, default=1)
    ap.add_argument("--cov-chunk-size", type=int, default=1024)
    # downstream
    ap.add_argument("--downstream-epochs", type=int, default=12)
    ap.add_argument("--downstream-patience", type=int, default=5)
    ap.add_argument("--downstream-batch-size", type=int, default=64)
    ap.add_argument("--downstream-eval-batch-size", type=int, default=128)
    ap.add_argument("--downstream-lr", type=float, default=1e-3)
    ap.add_argument("--downstream-neg-source", choices=["traj", "q_dynamic"], default="traj",
                    help="traj=旧固定轨迹；q_dynamic=动态困难负样本")
    ap.add_argument("--q-dqn-ckpt", default=os.path.join("output", "best.pt"))
    ap.add_argument("--q-lambda", type=float, default=1e6)
    ap.add_argument("--q-topk", type=int, default=20)
    ap.add_argument("--q-block-boards", type=int, default=128)
    ap.add_argument("--q-cache-dir", default=os.path.join("data", "model_cache_text"))
    ap.add_argument("--q-workers", type=int, default=1)
    ap.add_argument("--q-device", default="cpu")
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--eval-traj-dir", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.only.strip() == "all":
        stages = {"vgae", "cov_pca", "downstream"}
    else:
        stages = {s.strip() for s in args.only.split(",") if s.strip()}
    valid = {"vgae", "cov_pca", "downstream"}
    bad = stages - valid
    if bad:
        print(f"未知 stage: {sorted(bad)}；可选 {sorted(valid)}")
        return 2

    use_vgae = not args.disable_vgae
    use_cov = not args.disable_cov_pca
    out_root = _abs(args.out_root)
    x_dir = _abs(args.x_dir)
    packed_dir = _abs(args.packed_dir)
    traj_dir = _abs(args.traj_dir)
    split_file = _abs(args.split_file)
    vgae_out = _abs(args.vgae_out) if args.vgae_out else os.path.join(out_root, "encoders", "vgae_g_global")
    cov_out = _abs(args.cov_out) if args.cov_out else os.path.join(out_root, "encoders", "coverage_pca")
    ds_tag = ("vgae" if use_vgae else "novgae") + ("_covpca" if use_cov else "_nocovpca")
    downstream_out = (_abs(args.downstream_out) if args.downstream_out
                      else os.path.join(out_root, f"downstream_{ds_tag}"))
    vgae_model = os.path.join(vgae_out, "model.pt")
    cov_model = os.path.join(cov_out, "model.pt")
    py = sys.executable
    os.makedirs(out_root, exist_ok=True)

    cmds = []  # (stage, name, cmd, marker)
    if "vgae" in stages and use_vgae:
        cmd = [py, "-u", os.path.join(SCRIPTS, "vgae_g_global.py"),
               "--src", packed_dir, "--split-file", split_file, "--out", vgae_out,
               "--device", args.device, "--epochs", str(args.vgae_epochs),
               "--patience", str(args.vgae_patience),
               "--batch-size", str(args.vgae_batch_size),
               "--eval-batch-size", str(args.vgae_eval_batch_size),
               "--lr", str(args.vgae_lr), "--kl-beta", str(args.vgae_kl_beta),
               "--seed", str(args.seed), "--threads", str(args.threads),
               "--min-free-gb", str(args.min_free_gb)]
        cmds.append(("vgae", "vgae_g_global", cmd, vgae_model))
    elif "vgae" in stages and not use_vgae:
        print("[skip] stage vgae 已被 --disable-vgae 关闭")

    if "cov_pca" in stages and use_cov:
        cmd = [py, "-u", os.path.join(SCRIPTS, "fit_coverage_pca.py"),
               "--x-dir", x_dir, "--traj-dir", traj_dir, "--split-file", split_file,
               "--out", cov_out, "--components", str(args.cov_components),
               "--pairs-per-board", str(args.cov_pairs_per_board),
               "--seed", str(args.seed), "--workers", str(args.workers),
               "--oversample", str(args.cov_oversample),
               "--power-iters", str(args.cov_power_iters),
               "--chunk-size", str(args.cov_chunk_size)]
        cmds.append(("cov_pca", "fit_coverage_pca", cmd, cov_model))
    elif "cov_pca" in stages and not use_cov:
        print("[skip] stage cov_pca 已被 --disable-cov-pca 关闭")

    if "downstream" in stages:
        cmd = [py, "-u", os.path.join(SCRIPTS, "train_downstream.py"),
               "--backbone", "field", "--field-mode", "all",
               "--g-encoder", "vgae" if use_vgae else "baseline",
               "--cov-encoder", "pca" if use_cov else "baseline",
               "--x-dir", x_dir, "--traj-dir", traj_dir, "--split-file", split_file,
               "--out", downstream_out, "--device", args.device,
               "--workers", str(args.workers), "--epochs", str(args.downstream_epochs),
               "--patience", str(args.downstream_patience),
               "--batch-size", str(args.downstream_batch_size),
               "--eval-batch-size", str(args.downstream_eval_batch_size),
               "--lr", str(args.downstream_lr), "--seed", str(args.seed),
               "--threads", str(args.threads), "--min-free-gb", str(args.min_free_gb),
               "--sampling", "matched_progress"]
        if use_vgae:
            cmd += ["--graph-ckpt", vgae_model]
        if use_cov:
            cmd += ["--cov-ckpt", cov_model]
        if args.downstream_neg_source == "q_dynamic":
            cmd += [
                "--neg-source", "q_dynamic",
                "--q-dqn-ckpt", _abs(args.q_dqn_ckpt),
                "--q-lambda", str(args.q_lambda),
                "--q-topk", str(args.q_topk),
                "--q-block-boards", str(args.q_block_boards),
                "--q-cache-dir", _abs(args.q_cache_dir),
                "--q-workers", str(args.q_workers),
                "--q-device", str(args.q_device),
            ]
            if args.init_ckpt:
                cmd += ["--init-ckpt", _abs(args.init_ckpt)]
            if args.eval_traj_dir:
                cmd += ["--eval-traj-dir", _abs(args.eval_traj_dir)]
        cmds.append(("downstream", "downstream", cmd,
                     os.path.join(downstream_out, "train", "best.pt")))

    # Preconditions for downstream when its encoder stage is not in selected stages
    for stage, name, cmd, marker in cmds:
        if stage == "downstream" and not args.dry_run:
            if use_vgae and not os.path.isfile(vgae_model):
                print(f"[error] 需要 VGAE checkpoint 不存在：{vgae_model}（先跑 --only vgae 或关闭 --disable-vgae）")
                return 2
            if use_cov and not os.path.isfile(cov_model):
                print(f"[error] 需要 coverage PCA checkpoint 不存在：{cov_model}（先跑 --only cov_pca 或关闭 --disable-cov-pca）")
                return 2

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "encoders": {"vgae": use_vgae, "coverage_pca": use_cov},
        "stages": sorted(stages),
        "paths": {"x_dir": x_dir, "packed_dir": packed_dir, "traj_dir": traj_dir,
                  "split_file": split_file, "vgae_out": vgae_out, "cov_out": cov_out,
                  "downstream_out": downstream_out},
        "commands": [{"stage": s, "name": n, "cmd": c} for s, n, c, _ in cmds],
    }
    with open(os.path.join(out_root, "pipeline.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    for stage, name, cmd, marker in cmds:
        print(f"[stage:{stage}] {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        if args.skip_existing and os.path.isfile(marker):
            print(f"[skip] {name} 已有产物：{marker}", flush=True)
            continue
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"[fail] stage={stage} ret={rc}")
            return rc
    print("[pipeline done]" if not args.dry_run else "[dry-run done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
