#!/usr/bin/env bash
# Fetch ONNX Runtime (C/C++ library + headers) and its WebGPU plugin into
# third_party/onnxruntime/{include,lib}. CMake runs this automatically when
# that folder is missing; run it by hand to update or change versions:
#
#   tools/get_onnxruntime.sh [ORT_VERSION] [WEBGPU_PLUGIN_VERSION]
#
# Both come from Microsoft's official PyPI wheels (onnxruntime contains
# libonnxruntime.so; onnxruntime-ep-webgpu contains the WebGPU plugin), the
# headers from the matching ONNX Runtime source tag on GitHub. Needs python3
# with pip, git and unzip.
set -euo pipefail

ORT_VERSION="${1:-1.32.0}"
WEBGPU_VERSION="${2:-0.6.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/onnxruntime"

case "$(uname -m)" in
    x86_64)  PLAT=manylinux_2_28_x86_64 ;;
    aarch64) PLAT=manylinux_2_28_aarch64 ;;
    *) echo "Unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Fetching onnxruntime $ORT_VERSION and onnxruntime-ep-webgpu $WEBGPU_VERSION ($PLAT) ..."
python3 -m pip download --quiet --no-deps --only-binary=:all: --platform "$PLAT" --python-version 3.12 \
    -d "$TMP/wheels" "onnxruntime==$ORT_VERSION" "onnxruntime-ep-webgpu==$WEBGPU_VERSION"
mkdir -p "$TMP/x"
for w in "$TMP"/wheels/*.whl; do unzip -q -o "$w" -d "$TMP/x"; done

rm -rf "$DEST"
mkdir -p "$DEST/lib" "$DEST/include"
LIB="$(ls "$TMP"/x/onnxruntime/capi/libonnxruntime.so.* | head -1)"
cp "$LIB" "$DEST/lib/"
ln -sf "$(basename "$LIB")" "$DEST/lib/libonnxruntime.so"
SONAME="$(objdump -p "$LIB" 2>/dev/null | awk '/SONAME/ {print $2}')"
[ -n "$SONAME" ] && [ "$SONAME" != "$(basename "$LIB")" ] && ln -sf "$(basename "$LIB")" "$DEST/lib/$SONAME"
cp "$TMP"/x/onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.so "$DEST/lib/"

echo "Fetching ONNX Runtime $ORT_VERSION headers ..."
git clone --quiet --depth 1 --filter=blob:none --sparse -b "v$ORT_VERSION" \
    https://github.com/microsoft/onnxruntime "$TMP/src"
git -C "$TMP/src" sparse-checkout set include/onnxruntime/core/session
cp "$TMP"/src/include/onnxruntime/core/session/*.h "$DEST/include/"
echo "$ORT_VERSION webgpu-plugin $WEBGPU_VERSION" > "$DEST/VERSION"
echo "ONNX Runtime $ORT_VERSION + WebGPU plugin $WEBGPU_VERSION in $DEST"
