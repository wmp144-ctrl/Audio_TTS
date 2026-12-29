#!/usr/bin/env bash
# Build the TinyASR command line engine used by Persian-Lombalo.
# Works on Linux, macOS and WSL2 (Ubuntu/Debian). Run from anywhere.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/runtimes/src/tinyasr"
OUT="$ROOT/runtimes/build/tinyasr"
REV="${TINYASR_REV:-074a32767c4e9a1088355399156372b38ee09354}"
REPO="${TINYASR_REPO:-https://github.com/dkaraush/tinyasr.git}"

echo "[tinyasr] root: $ROOT"
if ! command -v cargo >/dev/null 2>&1; then
  if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
  fi
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo (Rust toolchain) not found. Install it with:"
  echo "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"
  exit 10
fi
if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git not found. Install git first."
  exit 11
fi

mkdir -p "$ROOT/runtimes/src" "$OUT"
if [ ! -d "$SRC/.git" ]; then
  echo "[tinyasr] cloning $REPO"
  git clone --quiet "$REPO" "$SRC"
fi
if ! git -C "$SRC" cat-file -e "$REV^{commit}" 2>/dev/null; then
  echo "[tinyasr] fetching revision $REV"
  git -C "$SRC" fetch --quiet origin "$REV" || git -C "$SRC" fetch --quiet --all
fi
if ! git -C "$SRC" checkout --quiet "$REV"; then
  echo "ERROR: cannot checkout tinyasr revision $REV"
  exit 12
fi
echo "[tinyasr] building tinyasr_cli (release)"
cd "$ROOT/runtimes/tinyasr_cli"
cargo build --release
cp -f "$ROOT/runtimes/tinyasr_cli/target/release/tinyasr_cli" "$OUT/tinyasr_cli"
echo "[tinyasr] OK: $OUT/tinyasr_cli"
