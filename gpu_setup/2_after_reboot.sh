#!/usr/bin/env bash
# Step 2 of 2 - after the reboot: check the driver, give Flatpak VS Code the NVIDIA runtime,
# and swap the CPU-only PyTorch in the project venv for the CUDA build.
#     bash ~/Projects/DLP_Evasion_Project/gpu_setup/2_after_reboot.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Driver check"
nvidia-smi || { echo "nvidia-smi failed: the driver is not loaded (MOK key not enrolled? run: mokutil --test-key /etc/pki/akmods/certs/public_key.der)"; exit 1; }

echo "== NVIDIA runtime for Flatpak apps (VS Code)"
flatpak update -y

echo "== CUDA PyTorch in the project venv"
venv/bin/pip install "torch==2.14.1+cu126" \
  --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple

echo "== Test (host)"
venv/bin/python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
echo "== Test (inside the VS Code Flatpak sandbox)"
flatpak run --command=sh com.visualstudio.code -c \
  "$PWD/venv/bin/python -c \"import torch; print('CUDA in VS Code sandbox:', torch.cuda.is_available())\"" || true
echo "All set - restart VS Code and re-run 06_hardening.ipynb."
