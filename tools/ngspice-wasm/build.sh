#!/usr/bin/env bash
# Compiles ngspice to WebAssembly with Docker and copies ngspice.js and
# ngspice.wasm to docs/assets/js/ngspice/.
#
# Usage, from any folder (Git Bash on Windows too):
#   tools/ngspice-wasm/build.sh
#
# Optional variables:
#   OUT_DIR       destination folder (default <repo>/docs/assets/js/ngspice)
#   DOCKER_ARGS   extra arguments for "docker build" (for example --no-cache)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out_dir="${OUT_DIR:-$repo/docs/assets/js/ngspice}"

# In Git Bash (MSYS), paths that start with / are converted to Windows paths
# when passed to native programs; docker must receive them unchanged.
export MSYS_NO_PATHCONV=1

# Docker on Windows needs C:/... paths, not /c/...
to_docker_path() {
  if command -v cygpath > /dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}

tmp_out="$(mktemp -d)"
trap 'rm -rf "$tmp_out"' EXIT

echo "Compiling ngspice to WebAssembly (the first time can take several minutes)..."
# shellcheck disable=SC2086
DOCKER_BUILDKIT=1 docker build \
  --target artifacts \
  --output "type=local,dest=$(to_docker_path "$tmp_out")" \
  ${DOCKER_ARGS:-} \
  "$(to_docker_path "$here")"

for f in ngspice.js ngspice.wasm; do
  if [[ ! -s "$tmp_out/$f" ]]; then
    echo "Error: the build did not produce $f" >&2
    exit 1
  fi
done

mkdir -p "$out_dir"
cp "$tmp_out/ngspice.js" "$tmp_out/ngspice.wasm" "$out_dir/"

echo "Done. Files copied to $out_dir:"
ls -l "$out_dir/ngspice.js" "$out_dir/ngspice.wasm"
