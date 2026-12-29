#!/usr/bin/env bash
# One-time setup inside a WSL2 Ubuntu/Debian distro for the TinyASR runtimes.
# Run inside WSL:  bash scripts/wsl_setup.sh
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "[wsl-setup] installing system packages (build-essential cmake git zlib1g-dev curl)"
$SUDO apt-get update -y
$SUDO apt-get install -y build-essential cmake git zlib1g-dev curl ca-certificates

if ! command -v cargo >/dev/null 2>&1; then
  if [ ! -f "$HOME/.cargo/env" ]; then
    echo "[wsl-setup] installing Rust toolchain via rustup"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  fi
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
cargo --version
echo "[wsl-setup] done"
