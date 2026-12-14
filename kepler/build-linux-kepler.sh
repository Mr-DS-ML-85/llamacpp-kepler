#!/usr/bin/env bash
#
# build-linux-kepler.sh — one-switch build of llama.cpp for legacy NVIDIA Kepler GPUs
# (compute capability 3.5/3.7: GeForce GT 710 / GTX 660 / GTX 780, Tesla K40, K80).
#
# Requirements (see README-KEPLER.md for the full matrix):
#   * CUDA toolkit 11.x (11.4 recommended, 11.8 is the newest that still accepts sm_35)
#   * NVIDIA 470.xx legacy driver (Kepler is not supported by newer drivers)
#   * GCC host compiler supported by your CUDA version:
#       CUDA 11.4.0  -> GCC <= 10
#       CUDA 11.4.1+ -> GCC <= 11
#       CUDA 11.8    -> GCC <= 11
#   * CMake >= 3.18, Ninja (recommended) and the usual llama.cpp build prerequisites
#
# Usage:
#   ./build-linux-kepler.sh [build_dir]        # default build dir: build-kepler
#
# Environment overrides:
#   CUDA_PATH      path to the CUDA toolkit (default: /usr/local/cuda; conda
#                  prefixes work too, e.g. CUDA_PATH=$HOME/miniconda3 - the
#                  script then adds $CUDA_PATH/lib* to LIBRARY_PATH,
#                  LD_LIBRARY_PATH and the build rpath for you)
#   CUDA_ARCHS     CUDA architectures (default: 35 = SASS+PTX for compute_35)
#                  use "35;37" to also emit native SASS for sm_37 (Titan, K20, K80)
#   HOST_CC        explicit host compiler binary for nvcc (e.g. g++-10)
#   KEPLER_KV_STREAM  build the MFlashKV-style streaming attention kernels so the
#                  KV cache can live in host RAM (LLAMA_KV_HOST=1) with in-kernel
#                  q8_0/q4_0 dequant. Default: ON (the kernels are small and are
#                  never selected on non-Kepler GPUs)
#   EXTRA_CMAKE    extra -D arguments for CMake
#
set -euo pipefail

BUILD_DIR="${1:-build-kepler}"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
CUDA_ARCHS="${CUDA_ARCHS:-35}"
KEPLER_KV_STREAM="${KEPLER_KV_STREAM:-ON}"
EXTRA_CMAKE="${EXTRA_CMAKE:-}"

say() { printf 'build-linux-kepler.sh: %s\n' "$*" >&2; }

# --- make toolkits outside /usr/local/cuda linkable ----------------------------------------
# Conda, distro or user-local CUDA installs (CUDA_PATH=~/miniconda3 and friends)
# are not on the default linker path: targets that link CUDA::cudart directly
# (test-tokenizer-0, test-unicode, test-llama-context, ...) fail with undefined
# references to libcudart symbols and the build stops even though the main
# targets are fine. Export LIBRARY_PATH (compile-time link search) and
# LD_LIBRARY_PATH (runtime search), and bake an rpath into the binaries so they
# also run without the user exporting anything.
CUDA_LIBDIR="${CUDA_PATH}/lib64"
[ -d "${CUDA_LIBDIR}" ] || CUDA_LIBDIR="${CUDA_PATH}/lib"
if [ -d "${CUDA_LIBDIR}" ] && [ "${CUDA_LIBDIR}" != "/usr/local/cuda/lib64" ]; then
    export LIBRARY_PATH="${CUDA_LIBDIR}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    export LD_LIBRARY_PATH="${CUDA_LIBDIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    say "using CUDA libraries from ${CUDA_LIBDIR} (added to LIBRARY_PATH/LD_LIBRARY_PATH + rpath)"
fi
RPATH_ARGS=""
if [ -d "${CUDA_LIBDIR}" ] && [ "${CUDA_LIBDIR}" != "/usr/local/cuda/lib64" ]; then
    RPATH_ARGS="-DCMAKE_BUILD_RPATH=${CUDA_LIBDIR} -DCMAKE_INSTALL_RPATH=${CUDA_LIBDIR}"
fi

# --- locate nvcc ---------------------------------------------------------------------------
if ! command -v nvcc >/dev/null 2>&1 && [ ! -x "${CUDA_PATH}/bin/nvcc" ]; then
    say "ERROR: nvcc not found (neither in PATH nor at ${CUDA_PATH}/bin/nvcc)."
    say "       Install CUDA 11.4-11.8 or set CUDA_PATH=<toolkit root>."
    exit 1
fi
NVCC="$(command -v nvcc || echo "${CUDA_PATH}/bin/nvcc")"

CUDA_VER="$("$NVCC" --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -1)"
say "found CUDA ${CUDA_VER}"

# --- refuse CUDA 12+ (Kepler removed) ------------------------------------------------------
case "${CUDA_VER%%.*}" in
    1[2-9])
        say "ERROR: CUDA ${CUDA_VER} cannot build for Kepler."
        say "       Kepler (compute capability 3.5/3.7) was removed in CUDA 12.0."
        say "       Install CUDA 11.4-11.8 and the NVIDIA 470.xx legacy driver, then retry."
        exit 1
        ;;
esac

# --- pick a host compiler supported by the CUDA version -----------------------------------
HOST_CC="${HOST_CC:-}"
if [ -z "${HOST_CC}" ]; then
    # CUDA 11.4.0 supports GCC <= 10, CUDA 11.4.1+ supports GCC <= 11.
    for cand in g++-10 g++-9 g++-11; do
        if command -v "${cand}" >/dev/null 2>&1; then
            HOST_CC="${cand}"
            break
        fi
    done
    if [ -z "${HOST_CC}" ]; then
        if command -v g++ >/dev/null 2>&1; then
            HOST_CC="g++"
        else
            say "ERROR: no host C++ compiler found. Install g++-10 (recommended for CUDA 11.4)."
            exit 1
        fi
    fi
fi
say "using host compiler ${HOST_CC}"

# --- configure -----------------------------------------------------------------------------
if [ ! -x "${NVCC}" ]; then
    NVCC="${CUDA_PATH}/bin/nvcc"
fi

cmake -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_KEPLER=ON \
    -DGGML_CUDA_KEPLER_ARCHS="${CUDA_ARCHS}" \
    -DGGML_CUDA_KEPLER_KV_STREAM="${KEPLER_KV_STREAM}" \
    -DCMAKE_CUDA_COMPILER="${NVCC}" \
    -DCUDAToolkit_ROOT="${CUDA_PATH}" \
    -DCMAKE_CUDA_HOST_COMPILER="${HOST_CC}" \
    ${RPATH_ARGS} \
    ${EXTRA_CMAKE}

cmake --build "${BUILD_DIR}" -j"$(nproc)"

# the main executable is llama-app (older trees: llama-cli); in some trees the
# llama-app target writes the binary as plain "llama"
if [ -x "${BUILD_DIR}/bin/llama-app" ]; then
    BIN="${BUILD_DIR}/bin/llama-app"
elif [ -x "${BUILD_DIR}/bin/llama" ]; then
    BIN="${BUILD_DIR}/bin/llama"
else
    BIN="${BUILD_DIR}/bin/llama-cli"
fi
say "done. smoke test:"
say "  ${BIN} --list-devices"
say "  ${BIN} -m <model.gguf> --kepler-preset balanced -ngl all -p 'Hello Kepler' -n 64"
say "  kepler/run-kepler.sh <model.gguf> auto --kv int8        # + TurboQuant rotation"
say "  kepler/run-kepler.sh <model.gguf> auto --kv k8v4 --host-kv  # KV cache in host RAM"
