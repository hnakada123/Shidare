#!/usr/bin/env bash
set -euo pipefail

# Sets up an isolated Python 3.12 + PyTorch CUDA 12.4 virtualenv in .venv-gpu
# for Pascal/Turing/Ampere+ GPUs (including GTX 1060 sm_61, which requires <= cu124).
#
# Every package is installed from tools/requirements-gpu.txt with --require-hashes, so
# each wheel must match a pinned SHA-256 whichever index serves it. uv itself comes
# from PyPI with pinned hashes (tools/requirements-uv.txt) when it is not installed;
# no remote installer script is executed.
#
#   tools/setup_gpu_venv.sh          create or update .venv-gpu from the pinned files
#   tools/setup_gpu_venv.sh --lock   re-resolve tools/requirements-*.in and rewrite the pinned
#                                    files (review the diff, then run without --lock)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${ROOT_DIR}/work/tools"
UV_VENV="${TOOLS_DIR}/uv-venv"
VENV_DIR="${ROOT_DIR}/.venv-gpu"
GPU_IN="${ROOT_DIR}/tools/requirements-gpu.in"
GPU_LOCK="${ROOT_DIR}/tools/requirements-gpu.txt"
UV_IN="${ROOT_DIR}/tools/requirements-uv.in"
UV_LOCK="${ROOT_DIR}/tools/requirements-uv.txt"
# torch==X+cu124 exists only on the PyTorch index and the rest may come from PyPI.
# Mixing the indexes is safe only because the pinned hashes decide which files are accepted.
INDEX_ARGS=(--index-url https://pypi.org/simple
            --extra-index-url https://download.pytorch.org/whl/cu124
            --index-strategy unsafe-best-match)

mode=install
case "${1:-}" in
    "") ;;
    --lock) mode=lock ;;
    *) echo "Usage: $0 [--lock]" >&2; exit 2 ;;
esac

if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
elif [[ -x "${TOOLS_DIR}/uv" ]]; then
    UV="${TOOLS_DIR}/uv"  # installed by an earlier version of this script
else
    if [[ ! -x "${UV_VENV}/bin/uv" ]]; then
        echo "Installing pinned uv from PyPI into ${UV_VENV}..."
        mkdir -p "${TOOLS_DIR}"
        python3 -m venv "${UV_VENV}"
        "${UV_VENV}/bin/python" -m pip install --disable-pip-version-check --no-input \
            --require-hashes --only-binary :all: -r "${UV_LOCK}"
    fi
    UV="${UV_VENV}/bin/uv"
fi

echo "Using uv: $("${UV}" --version)"

if [[ "${mode}" == lock ]]; then
    # Linux x86_64 is the platform this environment targets (CUDA wheels).
    "${UV}" pip compile "${GPU_IN}" --python-version 3.12 --python-platform x86_64-unknown-linux-gnu \
        --generate-hashes "${INDEX_ARGS[@]}" --custom-compile-command "tools/setup_gpu_venv.sh --lock" \
        -o "${GPU_LOCK}"
    "${UV}" pip compile "${UV_IN}" --universal --generate-hashes --index-url https://pypi.org/simple \
        --custom-compile-command "tools/setup_gpu_venv.sh --lock" -o "${UV_LOCK}"
    echo "Rewrote ${GPU_LOCK} and ${UV_LOCK}; review the diff before installing."
    exit 0
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating Python 3.12 virtual environment at ${VENV_DIR}..."
    "${UV}" venv --python 3.12 "${VENV_DIR}"
fi

echo "Installing pinned PyTorch (cu124) and NumPy into ${VENV_DIR}..."
"${UV}" pip install --python "${VENV_DIR}/bin/python" --require-hashes "${INDEX_ARGS[@]}" -r "${GPU_LOCK}"

echo "Verifying CUDA availability..."
"${VENV_DIR}/bin/python" -c '
import torch, numpy as np
print("Python / PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(512, 512, device="cuda")
    y = (x @ x.T).sum().item()
    print("CUDA matmul sanity check OK:", round(y, 2))
'
