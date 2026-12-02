#!/usr/bin/env bash
set -euo pipefail

# Sets up an isolated Python 3.12 + PyTorch CUDA 12.4 virtualenv in build/gpu-venv
# for Pascal/Turing/Ampere+ GPUs (including GTX 1060 sm_61, which requires <= cu124).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="${ROOT_DIR}/build/tools"
UV_BIN="${TOOLS_DIR}/uv"
VENV_DIR="${ROOT_DIR}/build/gpu-venv"

mkdir -p "${TOOLS_DIR}"

if ! command -v uv >/dev/null 2>&1 && [[ ! -x "${UV_BIN}" ]]; then
    echo "Installing standalone uv into ${TOOLS_DIR}..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${TOOLS_DIR}" UV_NO_MODIFY_PATH=1 sh
fi

if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
else
    UV="${UV_BIN}"
fi

echo "Using uv: $("${UV}" --version)"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating Python 3.12 virtual environment at ${VENV_DIR}..."
    "${UV}" venv --python 3.12 "${VENV_DIR}"
fi

echo "Installing PyTorch 2.6.0+cu124 and numpy into ${VENV_DIR}..."
"${UV}" pip install --python "${VENV_DIR}/bin/python" \
    --index-strategy unsafe-best-match \
    --index-url https://download.pytorch.org/whl/cu124 \
    --extra-index-url https://pypi.org/simple \
    "torch==2.6.0+cu124" "numpy>=2.0,<3.0"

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
