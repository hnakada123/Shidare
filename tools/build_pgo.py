#!/usr/bin/env python3
"""2 段階 PGO（Profile-Guided Optimization）+ LTO ビルドを実行する補助スクリプト。"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str], *, input_text: str | None = None) -> None:
    subprocess.run(
        cmd,
        input=input_text,
        text=True if input_text is not None else False,
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build-pgo-avx2",
                    help="CMake build directory (default: build-pgo-avx2)")
    ap.add_argument("--arch", choices=("portable", "avx2", "native"), default="avx2",
                    help="SHIDARE_ARCH optimization profile (default: avx2)")
    ap.add_argument("--eval-file", type=Path, default=None,
                    help="Optional NNUE file used during PGO profiling workload")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel build jobs (default: 8)")
    ap.add_argument("--static", action="store_true", help="Enable SHIDARE_STATIC=ON")
    ap.add_argument("--targets", nargs="+", default=["shidare", "shidare_datagen"],
                    help="CMake targets to build (default: shidare shidare_datagen)")
    args = ap.parse_args()

    build_dir = args.build_dir.resolve()
    pgo_dir = build_dir / "pgo-profiles"
    if pgo_dir.exists():
        shutil.rmtree(pgo_dir)

    common = [
        "cmake", "-S", str(ROOT), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DSHIDARE_ARCH={args.arch}",
        "-DSHIDARE_LTO=ON",
        f"-DSHIDARE_STATIC={'ON' if args.static else 'OFF'}",
        f"-DSHIDARE_PGO_DIR={pgo_dir}",
        "-DSHIDARE_BUILD_TESTS=OFF",
        "-DSHIDARE_BUILD_BOOK_TOOLS=ON",
    ]

    print(f"[build_pgo] Stage 1/3: building instrumented binary in {build_dir}", flush=True)
    run_cmd([*common, "-DSHIDARE_PGO=GENERATE"])
    run_cmd(["cmake", "--build", str(build_dir), "--target", *args.targets, "--parallel", str(args.jobs)])

    exe = build_dir / ("shidare.exe" if sys.platform.startswith("win") else "shidare")
    eval_path = args.eval_file
    if eval_path is None:
        default_eval = ROOT / "work/models/shidare_v3_attack_512.nnue"
        if default_eval.is_file():
            eval_path = default_eval

    usi_lines = ["usi", "setoption name Hash value 128"]
    if eval_path is not None and eval_path.is_file():
        usi_lines.extend([
            f"setoption name EvalFile value {eval_path.resolve()}",
            "setoption name Threads value 1",
            "isready",
            "bench depth 14",
            "setoption name Threads value 4",
            "isready",
            "bench depth 14",
        ])
    usi_lines.extend([
        "setoption name EvalFile value <empty>",
        "setoption name Threads value 1",
        "isready",
        "bench depth 13",
        "bench tsume movetime 200",
        "quit",
    ])
    print("[build_pgo] Stage 2/3: collecting execution profiles", flush=True)
    run_cmd([str(exe)], input_text="\n".join(usi_lines) + "\n")

    if shutil.which("llvm-profdata") and any(pgo_dir.glob("*.profraw")):
        profraws = [str(p) for p in sorted(pgo_dir.glob("*.profraw"))]
        run_cmd(["llvm-profdata", "merge", "-output", str(pgo_dir / "shidare.profdata"), *profraws])

    print("[build_pgo] Stage 3/3: rebuilding with profile-guided optimization", flush=True)
    run_cmd([*common, "-DSHIDARE_PGO=USE"])
    run_cmd(["cmake", "--build", str(build_dir), "--target", *args.targets, "--parallel", str(args.jobs)])
    print(f"[build_pgo] DONE: {exe}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
