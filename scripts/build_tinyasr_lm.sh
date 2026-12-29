#!/usr/bin/env bash
# Build the patched TinyASR engine with KenLM shallow fusion for
# "Shenava Rizeh v1.6 + Persian LM" exactly as described in the model card:
#   1. clone dkaraush/tinyasr at the commit stored in engine/UPSTREAM_COMMIT.txt
#   2. apply engine/tinyasr-lm-fusion-hotwords.patch (in-beam KenLM fusion)
#   3. build KenLM and the klm_shim.cc bridge
#   4. build tbench_fz (the model's own CLI)
#
# usage: build_tinyasr_lm.sh <model_dir>
# Works on Linux and WSL2 (Ubuntu/Debian). Needs: git, cargo (Rust), cmake, g++, zlib.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${1:-}"
if [ -z "$MODEL_DIR" ] || [ ! -d "$MODEL_DIR" ]; then
  echo "usage: build_tinyasr_lm.sh <model_dir>"
  exit 2
fi
MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
OUT="$ROOT/runtimes/build/tinyasr_lm"
WORK="$ROOT/runtimes/src/tinyasr_lm"
mkdir -p "$OUT" "$WORK"

for tool in git cargo g++ ar; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    if [ -f "$HOME/.cargo/env" ] && [ "$tool" = cargo ]; then . "$HOME/.cargo/env"; fi
  fi
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found. On Ubuntu/WSL2 run: sudo apt-get install -y build-essential git curl && install Rust via rustup (see scripts/wsl_setup.sh)."
    exit 10
  fi
done

UPSTREAM_REV="$(tr -d '[:space:]' < "$MODEL_DIR/engine/UPSTREAM_COMMIT.txt" 2>/dev/null || true)"
[ -n "$UPSTREAM_REV" ] || UPSTREAM_REV="bcf0eb100590d737f07952736d9391fa18d88c49"
REPO="https://github.com/dkaraush/tinyasr.git"
PATCH="$MODEL_DIR/engine/tinyasr-lm-fusion-hotwords.patch"
SHIM="$MODEL_DIR/engine/klm_shim.cc"

if [ ! -f "$PATCH" ] || [ ! -f "$SHIM" ]; then
  echo "ERROR: engine files (patch, klm_shim.cc) not found in $MODEL_DIR/engine"
  exit 3
fi

# --- 1. short-lived KenLM clone: only the core LM library sources ------------
# The core library needs neither Boost, CMake nor zlib (those are only used by
# KenLM's own command line tools), so it is compiled directly with g++.
KL="$ROOT/runtimes/src/kenlm"
if [ ! -d "$KL/.git" ]; then
  git clone --quiet --depth 1 https://github.com/kpu/kenlm.git "$KL"
fi
mkdir -p "$WORK/klm"
if [ ! -f "$WORK/klm/libkenlm.a" ]; then
  echo "[kenlm] compiling static library (this takes a few minutes)"
  KOBJ="$WORK/klm_build"
  rm -rf "$KOBJ"; mkdir -p "$KOBJ"
  # Core LM + util + double-conversion only. util/stream and the command line
  # tools need Boost and are not used by libkenlm / the klm shim.
  SRCS="$(ls "$KL"/lm/*.cc | grep -vE '_main\.cc$|_test\.cc$')"
  SRCS="$SRCS $(ls "$KL"/util/*.cc | grep -vE '_main\.cc$|_test\.cc$')"
  SRCS="$SRCS $(ls "$KL"/util/double-conversion/*.cc)"
  KFLAGS="-O2 -fPIC -std=c++17 -w -DKENLM_MAX_ORDER=6 -I$KL -I$KL/util -I$KL/util/double-conversion"
  JOBS="$(nproc 2>/dev/null || echo 2)"
  export KOBJ KFLAGS
  printf '%s\n' $SRCS | xargs -P "$JOBS" -I{} sh -c 'f="$1"; o="$KOBJ/$(printf %s "$f" | tr "/" "_").o"; g++ $KFLAGS -c "$f" -o "$o"' _ {}
  ar rcs "$WORK/klm/libkenlm.a" "$KOBJ"/*.o
  echo "[kenlm] libkenlm.a built ($(ls "$KOBJ" | wc -l) objects)"
fi

# --- 2. tinyasr at the pinned commit: dk (plain) + dk_fz (patched) -----------
if [ ! -d "$WORK/dk/.git" ]; then
  git clone --quiet "$REPO" "$WORK/dk"
fi
if ! git -C "$WORK/dk" cat-file -e "$UPSTREAM_REV^{commit}" 2>/dev/null; then
  git -C "$WORK/dk" fetch --quiet origin "$UPSTREAM_REV" || git -C "$WORK/dk" fetch --quiet --all
fi
git -C "$WORK/dk" checkout --quiet "$UPSTREAM_REV"
rm -rf "$WORK/dk_fz"
cp -r "$WORK/dk" "$WORK/dk_fz"
rm -rf "$WORK/dk_fz/.git"
# The patch file uses paths like dk/src/model.rs -> dk_fz/src/model.rs, so it must
# be applied with -p1 inside dk_fz (the target copy).
if [ ! -f "$WORK/dk_fz/.fusion_applied" ]; then
  patch -p1 -d "$WORK/dk_fz" --batch --forward < "$PATCH"
  grep -q "Fusion" "$WORK/dk_fz/src/model.rs" || { echo "ERROR: TinyASR LM fusion patch did not apply"; exit 4; }
  touch "$WORK/dk_fz/.fusion_applied"
fi

# --- 3. klm shim -------------------------------------------------------------
g++ -O2 -fPIC -std=c++17 -w -DKENLM_MAX_ORDER=6 -I"$KL" -I"$KL/util" -c "$SHIM" -o "$WORK/klm/klm_shim.o"
ar rcs "$WORK/klm/libklmshim.a" "$WORK/klm/klm_shim.o"

# --- 4. model's tbench_fz CLI ------------------------------------------------
TCLI="$WORK/tbench_fz"
rm -rf "$TCLI"
cp -r "$MODEL_DIR/engine/tbench_fz" "$TCLI"
cat > "$TCLI/build.rs" <<EOF
fn main() {
    println!("cargo:rustc-link-search=native=$WORK/klm");
    println!("cargo:rustc-link-lib=static=klmshim");
    println!("cargo:rustc-link-lib=static=kenlm");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
EOF
cat > "$TCLI/Cargo.toml" <<EOF
[package]
name = "tbench_fz"
version = "0.1.0"
edition = "2024"
[dependencies]
tinyasr = { path = "../dk_fz" }
hound = "3.5"
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
EOF
echo "[tinyasr_lm] building tbench_fz"
(cd "$TCLI" && cargo build --release)
cp -f "$TCLI/target/release/tbench_fz" "$OUT/tbench_fz"
echo "[tinyasr_lm] OK: $OUT/tbench_fz (tinyasr $UPSTREAM_REV + KenLM fusion)"
