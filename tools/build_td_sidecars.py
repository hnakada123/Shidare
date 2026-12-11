#!/usr/bin/env python3
"""Build Retrace(lambda) mid-horizon TD(lambda) int16 sidecars aligned 1:1 with .sdata files.

Within each game_id (sorted chronologically by ply), propagates future search evaluations
backwards across up to K=18 recorded plies using a smooth off-policy Retrace gate that cuts
off across large single-step jumps (random exploration moves / sudden tactical cliffs) and
ply gaps. Output is an int16 array (side-to-move perspective cp) aligned 1:1 with the input
.sdata records, consumable via `tools/train_nnue_gpu.py --td-sidecars`.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from shidare_tools.files import atomic_write, digest_file, write_json
from shidare_tools.sdata import SDATA_DTYPE


def compute_td_sidecar(
    sdata_path: Path,
    out_path: Path,
    lam: float = 0.86,
    gate_sigma: float = 320.0,
    max_jump: float = 600.0,
    max_gap: int = 4,
    horizon_steps: int = 18,
    score_clip: int = 3500,
) -> dict:
    """Compute a Retrace(lambda) int16 sidecar aligned 1:1 with `sdata_path`."""
    t0 = time.perf_counter()
    size = sdata_path.stat().st_size
    if size == 0 or size % SDATA_DTYPE.itemsize != 0:
        raise ValueError(f"{sdata_path}: byte size {size} is not a positive multiple of {SDATA_DTYPE.itemsize}")
    arr = np.memmap(sdata_path, dtype=SDATA_DTYPE, mode="r")
    n = len(arr)
    gids = np.array(arr["game_id"], copy=True)
    plies = np.array(arr["ply"], copy=True)
    stms = np.array(arr["stm"], copy=True)
    scores = np.array(arr["score_cp"], dtype=np.float32, copy=True)
    buckets = np.array(arr["bucket"], copy=True)

    order = np.lexsort((plies, gids))
    s_gids = gids[order]
    s_plies = plies[order]
    s_stms = stms[order]
    s_scores = scores[order]

    # Convert to common Black perspective (+score if Black to move, -score if White to move).
    black_scores = np.where(s_stms == 0, s_scores, -s_scores)

    same_game = np.empty(n, dtype=np.bool_)
    same_game[-1] = False
    same_game[:-1] = s_gids[:-1] == s_gids[1:]

    dp = np.empty(n, dtype=np.int32)
    dp[-1] = max_gap + 1
    dp[:-1] = s_plies[1:].astype(np.int32) - s_plies[:-1].astype(np.int32)

    diff = np.empty(n, dtype=np.float32)
    diff[-1] = max_jump + 1.0
    diff[:-1] = np.abs(black_scores[1:] - black_scores[:-1])

    valid = same_game & (dp >= 1) & (dp <= max_gap) & (diff <= max_jump)
    alpha = np.zeros(n, dtype=np.float32)
    if np.any(valid):
        v_dp = dp[valid].astype(np.float32)
        v_diff = diff[valid]
        gate = np.exp(-((v_diff / float(gate_sigma)) ** 2))
        alpha[valid] = (float(lam) ** v_dp) * gate

    g_black = black_scores.copy()
    one_minus_a = 1.0 - alpha
    for _ in range(horizon_steps):
        nxt = np.empty_like(g_black)
        nxt[:-1] = g_black[1:]
        nxt[-1] = black_scores[-1]
        g_black = one_minus_a * black_scores + alpha * nxt

    td_stm = np.where(s_stms == 0, g_black, -g_black)
    td_stm = np.clip(np.rint(td_stm), -score_clip, score_clip).astype(np.int16)

    out = np.empty(n, dtype=np.int16)
    out[order] = td_stm
    atomic_write(out_path, out.tobytes())

    delta = np.abs(out.astype(np.float32) - scores)
    mid_mask = (plies >= 25) & (plies <= 75) & (buckets <= 4)
    return {
        "input": str(sdata_path),
        "input_sha256": digest_file(sdata_path),
        "output": str(out_path),
        "output_sha256": digest_file(out_path),
        "records": int(n),
        "lam": lam,
        "gate_sigma": gate_sigma,
        "max_jump": max_jump,
        "max_gap": max_gap,
        "valid_step_frac": round(float(valid.mean()), 4),
        "mean_abs_shift_all_cp": round(float(delta.mean()), 2),
        "mean_abs_shift_mid_cp": round(float(delta[mid_mask].mean()), 2) if np.any(mid_mask) else 0.0,
        "p90_abs_shift_mid_cp": round(float(np.percentile(delta[mid_mask], 90)), 2) if np.any(mid_mask) else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Build Retrace(lambda) TD(lambda) .td.i16 sidecars for .sdata files")
    ap.add_argument("--input", nargs="+", required=True, type=Path, help="Input .sdata file(s)")
    ap.add_argument("--output", type=Path, help="Output .td.i16 path (for single input)")
    ap.add_argument("--out-dir", type=Path, help="Output directory (writes <name>.td.i16 for each input)")
    ap.add_argument("--manifest", type=Path, help="Optional JSON manifest path recording sidecar provenance")
    ap.add_argument("--lam", type=float, default=0.86, help="Per-ply discount lambda (default 0.86)")
    ap.add_argument("--gate-sigma", type=float, default=320.0, help="Gaussian Retrace gate sigma in cp (default 320)")
    ap.add_argument("--max-jump", type=float, default=600.0, help="Hard Retrace jump cutoff in cp (default 600)")
    ap.add_argument("--max-gap", type=int, default=4, help="Max ply gap to propagate across (default 4)")
    args = ap.parse_args()

    if len(args.input) == 1 and args.output:
        pairs = [(args.input[0], args.output)]
    elif args.out_dir:
        pairs = [(p, args.out_dir / (p.name + ".td.i16")) for p in args.input]
    else:
        raise SystemExit("Provide --output (for a single input) or --out-dir")

    records = []
    for src, dst in pairs:
        stats = compute_td_sidecar(src, dst, args.lam, args.gate_sigma, args.max_jump, args.max_gap)
        records.append(stats)
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    if args.manifest:
        write_json(args.manifest, {"schema_version": 1, "sidecars": records})


if __name__ == "__main__":
    main()
