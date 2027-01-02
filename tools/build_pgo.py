#!/usr/bin/env python3
"""全 OS（Linux / macOS / Windows）対応の 3 段階 PGO + LTO 標準ビルドスクリプト。

Stage 1: SHIDARE_PGO=GENERATE で計測用 shidare バイナリをビルド
Stage 2: NNUE 通常探索・HCE 探索・df-pn 詰み探索を対話実行してプロファイルを収集
Stage 3: 収集済みプロファイル（.gcda / .profdata / .pgd+.pgc）を用いて SHIDARE_PGO=USE で最終ビルド
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# df-pn 詰み探索のプロファイル収集用（31〜59手詰・合駒多発・実戦形。ベンチマーク用超長手数問題は含めない）
DFPN_PROFILE_SUITE: list[tuple[str, str, int]] = [
    ("mate31", "6+L2/7g1/5G3/3G2kN+b/4L2P+P/6+N+P1/7L1/9/9 b S2rbg3s2nl15p 1", 6000),
    ("mate31_inter", "9/8S/4+P4/4P4/9/6P2/7gk/R4+B3/2+B1L2L1 b r3g3s4n2l15p 1", 6000),
    ("mate31_hard", "8k/6+P2/8p/5P1+Pr/9/7g1/6N2/5L+BL+R/9 b Nb3g4s2n2l14p 1", 6000),
    ("mate33", "6+N1B/4L1L2/5GSk1/3GnS1N1/4L2P1/6G2/9/7L1/9 b 2rbg2sn17p 1", 6000),
    ("mate51", "6+L1B/5SL1+n/5GS1S/3+Pp2Nk/2L2+B1P1/4G1G2/5R2+s/7Lg/9 b r2n15p 1", 6000),
    ("mate59", "6G+RB/5SL1n/2L2GS1S/3+P1p1N1/7P1/4+N1S1+P/4B1rLg/8k/6G2 b nl14p 1", 6000),
    ("real11", "l2K3+R1/6g1p/4G2p1/pN1+B4L/2P2+r1L1/1p2p4/PP2P1+pk1/8L/7S1 b B2G2S3N4Ps4p 175", 6000),
]


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, env=env, check=True)


def read_cmake_cache(build_dir: Path) -> dict[str, str]:
    cache = build_dir / "CMakeCache.txt"
    values: dict[str, str] = {}
    if not cache.is_file():
        return values
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_part, val = line.split("=", 1)
        key = key_part.split(":", 1)[0]
        values[key] = val.strip()
    return values


def is_multi_config(cache: dict[str, str]) -> bool:
    return bool(cache.get("CMAKE_CONFIGURATION_TYPES", "").strip())


def find_executable(build_dir: Path, multi_config: bool) -> Path:
    name = "shidare.exe" if sys.platform.startswith("win") else "shidare"
    candidates = [build_dir / "Release" / name, build_dir / name] if multi_config else [
        build_dir / name,
        build_dir / "Release" / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Built executable not found under {build_dir} (checked: {candidates})")


def resolve_default_eval_file(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    models_json = ROOT / "tools" / "nnue_models.json"
    if models_json.is_file():
        try:
            meta = json.loads(models_json.read_text(encoding="utf-8"))
            adopted = meta.get("adopted")
            if adopted:
                candidate = ROOT / "work" / "models" / f"{adopted}.nnue"
                if candidate.is_file():
                    return candidate
        except (OSError, json.JSONDecodeError):
            pass
    for fallback in (
        ROOT / "eval" / "shidare.nnue",
        ROOT / "work" / "models" / "shidare_v3_contrastive_512.nnue",
        ROOT / "work" / "models" / "shidare_v3_attack_512.nnue",
    ):
        if fallback.is_file():
            return fallback
    return None


def find_llvm_profdata() -> list[str] | None:
    direct = shutil.which("llvm-profdata")
    if direct:
        return [direct]
    if sys.platform == "darwin":
        xcrun = shutil.which("xcrun")
        if xcrun:
            probe = subprocess.run([xcrun, "-f", "llvm-profdata"], capture_output=True, text=True)
            if probe.returncode == 0 and probe.stdout.strip():
                return [probe.stdout.strip()]
            return [xcrun, "llvm-profdata"]
    return None


def prepare_profile_run_env(cache: dict[str, str], pgo_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["VCPROFILE_PATH"] = str(pgo_dir)
    if sys.platform.startswith("win"):
        # MSVC の /GENPROFILE バイナリ実行には pgort140.dll が必要。
        # 通常 PowerShell からでも起動できるよう cl.exe と同じディレクトリを PATH に補う。
        cxx = cache.get("CMAKE_CXX_COMPILER", "")
        if cxx:
            cxx_dir = Path(cxx).resolve().parent
            if (cxx_dir / "pgort140.dll").is_file():
                env["PATH"] = str(cxx_dir) + os.pathsep + env.get("PATH", "")
    return env


def collect_profiles_interactive(exe: Path, eval_file: Path | None, env: dict[str, str]) -> None:
    cpus = max(1, os.cpu_count() or 4)
    t4 = min(4, cpus)
    t8 = min(8, cpus)

    proc = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(cmd: str) -> None:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def wait_for(prefix: str) -> str:
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"EOF waiting for '{prefix}' (stderr: {err.strip()})")
            stripped = line.strip()
            if stripped.startswith(prefix):
                return stripped

    try:
        send("usi")
        wait_for("usiok")

        # 1) NNUE 通常探索プロファイル（モデルがある場合）
        send("setoption name Hash value 128")
        if eval_file is not None and eval_file.is_file():
            print(f"[build_pgo]   profiling NNUE search ({eval_file.name})", flush=True)
            send(f"setoption name EvalFile value {eval_file.resolve()}")
            send("setoption name Threads value 1")
            send("isready")
            wait_for("readyok")
            send("bench depth 12")
            wait_for("info string bench total ")
            if t4 > 1:
                send(f"setoption name Threads value {t4}")
                send("isready")
                wait_for("readyok")
                send("bench depth 12")
                wait_for("info string bench total ")

        # 2) HCE 通常探索 + 反復深化詰み探索
        print("[build_pgo]   profiling HCE search and iterative tsume", flush=True)
        send("setoption name EvalFile value <empty>")
        send("setoption name Threads value 1")
        send("isready")
        wait_for("readyok")
        send("bench depth 12")
        wait_for("info string bench total ")
        send("bench tsume movetime 200")
        send("isready")
        wait_for("readyok")

        # 3) df-pn 詰み探索プロファイル（単スレッド・並列・MinLength / None）
        print("[build_pgo]   profiling df-pn tsume search", flush=True)
        send("setoption name Hash value 256")
        send("setoption name PvInterval value 0")
        runs: list[tuple[int, str, list[tuple[str, str, int]]]] = [
            (1, "MinLength", DFPN_PROFILE_SUITE[:4]),
        ]
        if t4 > 1:
            runs.append((t4, "MinLength", DFPN_PROFILE_SUITE))
        if t8 > t4:
            runs.append((t8, "MinLength", DFPN_PROFILE_SUITE[1:3]))
            runs.append((t8, "None", DFPN_PROFILE_SUITE[1:3]))
        else:
            runs.append((t4, "None", DFPN_PROFILE_SUITE[1:3]))

        for threads, post_level, suite in runs:
            send(f"setoption name Threads value {threads}")
            send(f"setoption name PostSearchLevel value {post_level}")
            send("isready")
            wait_for("readyok")
            for _name, sfen, budget_ms in suite:
                send("usinewgame")
                send(f"position sfen {sfen}")
                send(f"go mate {budget_ms}")
                wait_for("checkmate ")

        send("quit")
        proc.wait(timeout=60)
        if proc.returncode != 0:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Profile run failed with exit code {proc.returncode}: {err.strip()}")
    except Exception:
        proc.kill()
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arch",
        choices=("portable", "avx2", "native"),
        default="portable",
        help="SHIDARE_ARCH optimization profile (default: portable)",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="CMake build directory (default: build for portable, build-<arch> otherwise)",
    )
    ap.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Optional NNUE file used during PGO profiling workload (auto-detected if omitted)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=max(1, os.cpu_count() or 4),
        help="Parallel build jobs (default: CPU count)",
    )
    ap.add_argument("--static", action="store_true", help="Enable SHIDARE_STATIC=ON (Linux / Windows)")
    ap.add_argument("--compiler", default=None, help="Explicit C++ compiler (e.g., g++, clang++)")
    ap.add_argument("-G", "--generator", default=None, help="CMake generator (e.g., 'Visual Studio 18 2026', Ninja)")
    ap.add_argument("-A", "--platform", default=None, help="CMake generator platform (e.g., x64 for Visual Studio)")
    ap.add_argument(
        "--osx-deployment-target",
        default=None,
        help="macOS deployment target (e.g., 11.0)",
    )
    ap.add_argument(
        "--osx-architectures",
        default=None,
        help="macOS target architecture (e.g., x86_64 or arm64)",
    )
    ap.add_argument(
        "--no-tests",
        action="store_true",
        help="Disable SHIDARE_BUILD_TESTS (enabled by default)",
    )
    ap.add_argument(
        "--no-book-tools",
        action="store_true",
        help="Disable SHIDARE_BUILD_BOOK_TOOLS (enabled by default)",
    )
    ap.add_argument(
        "--run-tests",
        action="store_true",
        help="Run ctest --output-on-failure after Stage 3 completes",
    )
    ap.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Specific CMake targets to build in Stage 3 (default: all configured targets)",
    )
    ap.add_argument(
        "--cmake-arg",
        action="append",
        default=[],
        help="Extra argument forwarded directly to cmake configure (repeatable)",
    )
    args = ap.parse_args()

    if args.static and sys.platform == "darwin":
        ap.error("macOS does not support --static (SHIDARE_STATIC=ON); use --osx-deployment-target instead")

    build_dir = args.build_dir
    if build_dir is None:
        build_dir = ROOT / ("build" if args.arch == "portable" else f"build-{args.arch}")
    build_dir = build_dir.resolve()
    pgo_dir = build_dir / "pgo-profiles"
    if pgo_dir.exists():
        shutil.rmtree(pgo_dir)

    common = ["cmake", "-S", str(ROOT), "-B", str(build_dir)]
    if args.generator:
        common.extend(["-G", args.generator])
    if args.platform:
        common.extend(["-A", args.platform])
    if args.compiler:
        common.append(f"-DCMAKE_CXX_COMPILER={args.compiler}")
        if (
            sys.platform.startswith("linux")
            and "clang" in Path(args.compiler).name.lower()
            and shutil.which("ld.lld")
            and not any("CMAKE_EXE_LINKER_FLAGS" in a for a in args.cmake_arg)
        ):
            common.append("-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld")
    if args.osx_deployment_target:
        common.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={args.osx_deployment_target}")
    if args.osx_architectures:
        common.append(f"-DCMAKE_OSX_ARCHITECTURES={args.osx_architectures}")

    common.extend([
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DSHIDARE_ARCH={args.arch}",
        "-DSHIDARE_LTO=ON",
        f"-DSHIDARE_STATIC={'ON' if args.static else 'OFF'}",
        f"-DSHIDARE_PGO_DIR={pgo_dir}",
        f"-DSHIDARE_BUILD_TESTS={'OFF' if args.no_tests else 'ON'}",
        f"-DSHIDARE_BUILD_BOOK_TOOLS={'OFF' if args.no_book_tools else 'ON'}",
        *args.cmake_arg,
    ])

    print(f"[build_pgo] Stage 1/3: building instrumented shidare in {build_dir}", flush=True)
    run_cmd([*common, "-DSHIDARE_PGO=GENERATE"])
    cache = read_cmake_cache(build_dir)
    multi_cfg = is_multi_config(cache)

    build_stage1 = ["cmake", "--build", str(build_dir), "--target", "shidare", "--parallel", str(args.jobs)]
    if multi_cfg:
        build_stage1.extend(["--config", "Release"])
    run_cmd(build_stage1)

    exe = find_executable(build_dir, multi_cfg)
    eval_path = resolve_default_eval_file(args.eval_file)
    run_env = prepare_profile_run_env(cache, pgo_dir)

    print(f"[build_pgo] Stage 2/3: collecting execution profiles with {exe}", flush=True)
    collect_profiles_interactive(exe, eval_path, run_env)

    # Clang / AppleClang の .profraw マージ（macOS では xcrun llvm-profdata を自動使用）
    profraws = sorted(pgo_dir.glob("*.profraw"))
    if profraws:
        profdata_cmd = find_llvm_profdata()
        if not profdata_cmd:
            raise RuntimeError(
                "Clang PGO generated .profraw files, but llvm-profdata was not found in PATH or via xcrun"
            )
        run_cmd([*profdata_cmd, "merge", "-output", str(pgo_dir / "shidare.profdata"), *[str(p) for p in profraws]])

    has_profiles = (
        (pgo_dir / "shidare.profdata").is_file()
        or any(pgo_dir.rglob("*.gcda"))
        or any(pgo_dir.glob("*.pgc"))
    )
    if not has_profiles:
        raise RuntimeError(f"No PGO profile data (.gcda / .profdata / .pgc) was produced in {pgo_dir}")

    print("[build_pgo] Stage 3/3: rebuilding final optimized binaries with PGO", flush=True)
    run_cmd([*common, "-DSHIDARE_PGO=USE"])
    build_stage3 = ["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)]
    if args.targets:
        build_stage3.extend(["--target", *args.targets])
    if multi_cfg:
        build_stage3.extend(["--config", "Release"])
    run_cmd(build_stage3)

    final_exe = find_executable(build_dir, multi_cfg)
    print(f"[build_pgo] DONE: {final_exe}", flush=True)

    if args.run_tests and not args.no_tests:
        ctest_cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure"]
        if multi_cfg:
            ctest_cmd.extend(["-C", "Release"])
        print("[build_pgo] Running CTest suite...", flush=True)
        run_cmd(ctest_cmd)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
