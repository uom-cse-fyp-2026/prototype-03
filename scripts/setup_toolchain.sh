#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 0 || "$(uname -s)" != Linux ]]; then
  echo "Run just setup on x86-64 or AArch64 Linux." >&2
  exit 2
fi
case "$(uname -m)" in
  x86_64|amd64)
    subdir=linux-64
    suffix=""
    spec="$root/configs/host-environment.yml"
    ;;
  aarch64|arm64)
    subdir=linux-aarch64
    suffix="-aarch64"
    spec="$root/configs/host-environment-aarch64.yml"
    ;;
  *) echo "Unsupported target architecture: $(uname -m)" >&2; exit 2 ;;
esac

# Preserve the original Xeon layout; prevent copying an incompatible host
# toolchain into an ARM run when both architectures share model assets.
bootstrap="$root/.deps/bootstrap$suffix"
mamba="$bootstrap/bin/micromamba"
toolchain="$root/.deps/toolchain$suffix"
export MAMBA_ROOT_PREFIX="$root/.deps/mamba-root$suffix"
mkdir -p "$bootstrap"
exec 9>"$bootstrap/setup.lock"
flock -x 9
if [[ ! -x "$mamba" ]]; then
  curl --proto '=https' --fail --location --retry 3 \
    "https://micro.mamba.pm/api/micromamba/$subdir/2.0.5" \
    -o "$bootstrap/micromamba.tar.bz2"
  tar -xjf "$bootstrap/micromamba.tar.bz2" -C "$bootstrap" bin/micromamba
fi

spec_hash="$(sha256sum "$spec" | cut -d' ' -f1)"
stamp="$bootstrap/toolchain-spec.sha256"
lockfile="$bootstrap/toolchain-explicit.txt"
if [[ ! -x "$toolchain/bin/mlir-opt" || ! -x "$toolchain/bin/python" ||
      ! -f "$stamp" || "$(cat "$stamp")" != "$spec_hash" ]]; then
  action=create
  [[ ! -f "$toolchain/conda-meta/history" ]] || action=install
  "$mamba" --no-rc "$action" --yes --prefix "$toolchain" \
    --override-channels --channel conda-forge --strict-channel-priority --file "$spec"
fi
for tool in python cmake ninja mlir-opt mlir-translate llc-22; do
  "$toolchain/bin/$tool" --version
done
"$mamba" --no-rc env export --prefix "$toolchain" --explicit > "$lockfile.tmp"
mv "$lockfile.tmp" "$lockfile"
printf '%s\n' "$spec_hash" > "$stamp"
echo "Prototype 03 toolchain is ready for just build."
