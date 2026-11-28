#!/usr/bin/env bash
# Step 1 of 2 - install the proprietary NVIDIA driver + CUDA libs on Fedora (GTX 1650 Mobile).
# Run in a HOST terminal (GNOME Terminal / Ptyxis), NOT the VS Code terminal (VS Code is a Flatpak sandbox):
#     bash ~/Projects/DLP_Evasion_Project/gpu_setup/1_install_nvidia_driver.sh
set -euo pipefail
FED=$(rpm -E %fedora)

echo "== 1/4 Enabling RPM Fusion (free + nonfree)"
sudo dnf install -y \
  "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-${FED}.noarch.rpm" \
  "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-${FED}.noarch.rpm"

echo "== 2/4 Secure Boot is ON: preparing the module-signing key"
sudo dnf install -y kmodtool akmods mokutil openssl
sudo kmodgenca -a || true
echo ">>> You will now choose a ONE-TIME password. Remember it: you type it once after the reboot."
sudo mokutil --import /etc/pki/akmods/certs/public_key.der

echo "== 3/4 Installing the NVIDIA driver and CUDA support"
sudo dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda

echo "== 4/4 Building the kernel module (can take ~5 minutes)"
sudo akmods --force
sudo dracut --force
modinfo -F version nvidia && echo "module built OK"

cat <<'EOF'

==================================================================
 DONE. Now REBOOT.
 On the blue "MOK management" screen:
   Enroll MOK -> Continue -> Yes -> type the password you chose -> Reboot
 After logging in, run step 2:
   bash ~/Projects/DLP_Evasion_Project/gpu_setup/2_after_reboot.sh
==================================================================
EOF
