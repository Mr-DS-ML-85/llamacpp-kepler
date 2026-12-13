#!/usr/bin/env bash
#
# run-kepler.sh — launch helper for llama.cpp on small-VRAM Kepler cards
# (GT 710 2GB and friends). Sizes batches/context to the model, computes a
# safe -ngl for partial offload ("hybrid") from the actually free VRAM, and
# adds KV-cache quantization presets that are safe for the FlashAttention-less
# GGML_CUDA_KEPLER CUDA build.
#
# Usage:
#   ./run-kepler.sh <model.gguf> [mode] [--kv <preset>] [--kv-rot <seed|0>]
#                    [--host-kv] [extra llama-app args...]
#   ./run-kepler.sh --quants        # print the GGUF + KV cache format cheat sheet
#
# Modes (default: auto — picks by model file size):
#   auto          pick tiny/small/medium/large by file size
#   tiny|small    <= 2B : everything on the GPU            (--kepler-preset balanced)
#   medium|large  ~3-4B : partial offload, -ngl computed   (--kepler-preset hybrid)
#   gen-max       any   : smallest context, max generation tok/s
#   prefill-max   any   : larger ubatch for prompt processing
#
# KV cache quantization presets (--kv <preset>, or KEPLER_KV=<preset>):
#   f16     no KV quantization (default)
#   int8    K cache = q8_0  ("INT8"; works on Kepler)  -> -ctk q8_0
#   int4    K cache = q4_0  ("INT4"; works on Kepler)  -> -ctk q4_0
#   k8v4    K = q8_0, V = q4_0 ("K8V4")                -> -ctk q8_0 -ctv q4_0
#   k4v4    K = q4_0, V = q4_0                          -> -ctk q4_0 -ctv q4_0
#
#   On a stock Kepler build the V side needs FlashAttention (disabled there), so
#   k8v4/k4v4 apply their K side only. With --host-kv (see below) on a
#   GGML_CUDA_KEPLER_KV_STREAM build the full K+V flags are emitted.
#
# TurboQuant rotation (--kv-rot <seed>, or KEPLER_KV_ROT; default: on for
# quantized presets, seed 1):
#   llama.cpp already rotates quantized K/V caches with a Walsh-Hadamard matrix
#   (the rotation stage of TurboQuant, arXiv:2504.19874). This patch series adds
#   the paper's randomization on top: LLAMA_KV_ROT_SIGNS=<seed> multiplies in a
#   seeded +/-1 diagonal, making the transform a random rotation, which further
#   evens out the coordinates before quantization. Orthogonal transform: exact
#   attention scores are unchanged; only quantization noise improves. Use
#   --kv-rot 0 to disable and get the plain upstream Hadamard rotation.
#
# Host-resident KV cache (--host-kv, or KEPLER_KV_HOST=1):
#   MFlashKV-style (MiniMax, github.com/MiniMax-AI/MFlashKV): keep the KV cache
#   in pinned host RAM instead of VRAM; the streaming attention kernels built by
#   GGML_CUDA_KEPLER_KV_STREAM fetch it tile by tile over PCIe, dequantizing
#   q8_0/q4_0 in-kernel. Frees the whole KV share of VRAM (e.g. ~224 MB for a 3B
#   at 2048 ctx) and unlocks the full K8V4/K4V4 presets on Kepler. Requires a
#   build with KEPLER_KV_STREAM=ON (the default of build-linux-kepler.sh).
#
set -euo pipefail

quants() {
    cat <<'QUANTS'
GGUF weight formats (llama-quantize NAME / convert-hf-to-gguf --outtype NAME):
  f32, f16, bf16                 unquantized (32 / 16 / 16 bpw)
  q4_0 q4_1 q5_0 q5_1 q8_0        4.5 / 5.0 / 5.5 / 6.0 / 8.5 bpw block quants
  q2_k q3_k_S/M/L q4_k_S/M q5_k_S/M q6_k
                                 ~3.0 - 6.6 bpw K-quants (the _M mixes are the default pick)
  iq1_s iq1_m iq2_xxs/xs/s/m iq3_xxs/xs/s/m iq4_xs/nl
                                 ~2.0 - 4.7 bpw i-quants (quantize with an imatrix)
  tq1_0 tq2_0                     1.69 / 2.06 bpw ternarization — TriLM / BitNet b1.58 models only
  q1_0 q2_0                       1.125 / 2.25 bpw minimal 1/2-bit block formats
  mxfp4 nvfp4 f8_e4m3             4.25 / 4.5 / 8 bpw MX / NVFP4 / FP8 (Blackwell/FP8-era formats)
KV cache types (-ctk / -ctv):     f32 f16 bf16 f8_e4m3 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1
  a quantized V cache additionally requires FlashAttention:
    on Kepler via --host-kv + a GGML_CUDA_KEPLER_KV_STREAM build (streaming kernels)
    otherwise the presets apply the K side only
TurboQuant rotation: LLAMA_KV_ROT_SIGNS=<seed> (this patch series, default seed 1
  via --kv preset above) randomizes the Hadamard KV rotation before quantization
  (arXiv:2504.19874) — orthogonal, no exact-math effect, less quantization noise
Unsloth Dynamic (UD-*) GGUFs are ordinary GGUFs built from the types above —
no special support needed; they run on any current llama.cpp build incl. Kepler.
QUANTS
    exit 0
}

usage() {
    cat >&2 <<'USAGE'
usage: run-kepler.sh <model.gguf> [mode] [--kv <preset>] [--kv-rot <seed|0>] [--host-kv] [extra llama-app args...]
       run-kepler.sh --quants

modes:       auto (default) | tiny | small | medium | large | gen-max | prefill-max
kv presets:  f16 | int8 | int4 | k8v4 | k4v4     (or export KEPLER_KV=<preset>)
kv-rot:      TurboQuant rotation seed (default 1 for quantized presets, 0 = off)
host-kv:     keep the KV cache in host RAM (needs a KEPLER_KV_STREAM build)
extra args are passed to llama-cli verbatim, after the preset flags
USAGE
    exit 1
}

say() { printf 'run-kepler.sh: %s\n' "$*" >&2; }

if [ "${1:-}" = "--quants" ]; then quants; fi

# current llama.cpp names the main binary llama-app; older trees called it llama-cli
if [ -n "${LLAMA_CLI:-}" ]; then
    CLI="${LLAMA_CLI}"
else
    for cand in ./build-kepler/bin/llama-app ./build-kepler/bin/llama ./build/bin/llama-app ./build/bin/llama ./build-kepler/bin/llama-cli ./build/bin/llama-cli; do
        if [ -x "${cand}" ]; then CLI="${cand}"; break; fi
    done
    CLI="${CLI:-./build-kepler/bin/llama}"
fi
MODEL="${1:-}"
[ -n "${MODEL}" ] || usage
[ -x "${CLI}" ]   || { say "llama binary not found at ${CLI} (set LLAMA_CLI=<path>)"; exit 1; }
[ -f "${MODEL}" ] || { say "model file '${MODEL}' not found"; exit 1; }
shift

# Pull the script-owned flags out of the arguments; the rest pass through.
KV="${KEPLER_KV:-f16}"
KV_ROT="${KEPLER_KV_ROT:-}"
HOST_KV="${KEPLER_KV_HOST:-0}"
PASS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --kv)       [ $# -ge 2 ] || usage; KV="$2"; shift 2 ;;
        --kv=*)     KV="${1#--kv=}"; shift ;;
        --kv-rot)   [ $# -ge 2 ] || usage; KV_ROT="$2"; shift 2 ;;
        --kv-rot=*) KV_ROT="${1#--kv-rot=}"; shift ;;
        --host-kv)  HOST_KV=1; shift ;;
        *)          PASS+=("$1"); shift ;;
    esac
done
if [ "${#PASS[@]}" -gt 0 ]; then
    set -- "${PASS[@]}"
else
    set --
fi

# The first remaining argument is the mode when it names a known mode;
# anything else is a llama-cli flag and the mode defaults to auto.
MODE="auto"
if [ $# -gt 0 ]; then
    case "$1" in
        auto|tiny|small|medium|large|gen-max|prefill-max) MODE="$1"; shift ;;
    esac
fi

SIZE_MB=$(( $(stat -c%s "${MODEL}") / 1024 / 1024 ))

# Free VRAM in MB (headless card assumed; add ~30MB reserve if this card drives a display).
free_mb() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo 0
    else
        nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1
    fi
}

# GPU compute capability as an integer ("3.5" -> 35, "12.0" -> 120), 0 if unknown.
gpu_cc_x10() {
    local cc
    cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' .')"
    case "${cc}" in
        ''|*[!0-9]*) echo 0 ;;
        *)           echo "${cc}" ;;
    esac
}

# Number of decoder blocks, scanned straight from the GGUF binary header
# (pure shell: find "block_count" key, read the u32 value that follows).
# Falls back to a conservative 24-layer guess when the file does not match.
gguf_block_count() {
    local file="$1" off bytes type val
    # GGUF key-value metadata always sits at the start of the file; scanning the
    # first 64 MiB avoids feeding grep a multi-GB NUL-padded "line" for big models.
    off="$(dd if="$file" bs=1M count=64 2>/dev/null | LC_ALL=C grep -abo block_count | head -1 | cut -d: -f1)"
    [ -n "${off}" ] || { echo 24; return; }
    # "block_count" ends at off+11; then: value type (u32 LE), value (u32 LE)
    bytes="$(dd if="$file" bs=1 skip=$(( off + 11 )) count=8 2>/dev/null | od -An -tu1 | tr -s ' ')"
    set -- ${bytes}
    type=$(( ${1:-0} + 256 * ${2:-0} ))
    val=$(( ${5:-0} + 256 * ${6:-0} + 65536 * ${7:-0} ))
    # GGUF type 4 == uint32 and a sane layer count, else fall back
    if [ "${type}" -eq 4 ] && [ "${val}" -gt 0 ] && [ "${val}" -lt 1000 ]; then
        echo "${val}"
    else
        echo 24
    fi
}
N_LAYERS="$(gguf_block_count "${MODEL}")"

# Suggest -ngl so the GPU-resident layers + KV + workspaces fit in the free VRAM:
#   weights/layer ~ 95% of file size / block count,
#   reserve 420MB for CUDA context, cuBLAS workspaces, activations and safety.
hybrid_ngl() {
    local free weight_per_layer reserve ngl
    free="$(free_mb)"
    reserve=420
    weight_per_layer=$(( SIZE_MB * 95 / 100 / N_LAYERS ))
    [ "${weight_per_layer}" -le 0 ] && weight_per_layer=1
    ngl=$(( (free - reserve) / weight_per_layer ))
    [ "${ngl}" -lt 0 ] && ngl=0
    [ "${ngl}" -gt "${N_LAYERS}" ] && ngl="${N_LAYERS}"
    echo "${ngl}"
}

# Build KV cache quantization flags (sets the KV_ARGS array) for the preset in
# ${KV}. Everything is composed from stock llama.cpp flags — no patched binary
# needed. On a stock Kepler build (cc < 6.0, no FA) only the K side may be
# quantized; the V side needs the streaming attention kernels of a
# GGML_CUDA_KEPLER_KV_STREAM build, which --host-kv turns on.
kv_args() {
    KV_ARGS=()
    local cc fa_ok
    cc="$(gpu_cc_x10)"
    fa_ok=0
    if [ "${cc}" -ge 60 ] || [ "${KEPLER_KV_FORCE_V:-0}" = "1" ]; then
        fa_ok=1
    fi
    if [ "${HOST_KV}" = "1" ]; then
        fa_ok=1
    fi
    case "${KV}" in
        f16|fp16|off)
            say "KV cache: f16 (no quantization)"
            ;;
        int8|int|8|q8_0)
            say "KV cache: INT8 preset -> K=q8_0 (V stays f16; K-side needs no FlashAttention)"
            KV_ARGS=(-ctk q8_0)
            ;;
        int4|4|q4_0)
            say "KV cache: INT4 preset -> K=q4_0 (V stays f16; expect some quality loss)"
            KV_ARGS=(-ctk q4_0)
            ;;
        k8v4)
            if [ "${fa_ok}" = 1 ]; then
                if [ "${HOST_KV}" = "1" ]; then
                    say "KV cache: K8V4 -> K=q8_0 V=q4_0, attention via the host-KV streaming kernels"
                else
                    say "KV cache: K8V4 -> K=q8_0 V=q4_0 (-fa on: FA-capable GPU reported)"
                fi
                KV_ARGS=(-ctk q8_0 -ctv q4_0 -fa on)
            else
                say "KV cache: K8V4 requested, but a quantized V cache requires FlashAttention"
                say "          and stock GGML_CUDA_KEPLER builds ship with FA disabled."
                say "          Applied the K side only: K=q8_0, V=f16 -> ~23% KV memory saved"
                say "          (the full K8V4 combo would save ~59%). Rebuild with"
                say "          KEPLER_KV_STREAM=ON and pass --host-kv to unlock the full preset"
                say "          on Kepler, or set KEPLER_KV_FORCE_V=1 on an FA build."
                KV_ARGS=(-ctk q8_0)
            fi
            ;;
        k4v4)
            if [ "${fa_ok}" = 1 ]; then
                if [ "${HOST_KV}" = "1" ]; then
                    say "KV cache: K4V4 -> K=q4_0 V=q4_0, attention via the host-KV streaming kernels"
                else
                    say "KV cache: K4V4 -> K=q4_0 V=q4_0 (-fa on: FA-capable GPU reported)"
                fi
                KV_ARGS=(-ctk q4_0 -ctv q4_0 -fa on)
            else
                say "KV cache: K4V4 requested, but a quantized V cache requires FlashAttention"
                say "          and stock GGML_CUDA_KEPLER builds ship with FA disabled."
                say "          Applied the K side only: K=q4_0, V=f16 -> ~36% KV memory saved."
                say "          Rebuild with KEPLER_KV_STREAM=ON and pass --host-kv for the"
                say "          full preset on Kepler."
                KV_ARGS=(-ctk q4_0)
            fi
            ;;
        *)
            say "unknown --kv preset '${KV}' (f16|int8|int4|k8v4|k4v4)"
            usage
            ;;
    esac

    # TurboQuant-style randomized rotation on top of the upstream Hadamard KV
    # rotation (patch 0004): default seed 1 whenever the cache is quantized,
    # 0 = keep the plain upstream Hadamard rotation.
    case "${KV}" in
        f16|fp16|off)
            ;;
        *)
            KV_ROT="${KV_ROT:-1}"
            if [ "${KV_ROT}" != "0" ]; then
                export LLAMA_KV_ROT_SIGNS="${KV_ROT}"
                say "TurboQuant rotation: LLAMA_KV_ROT_SIGNS=${KV_ROT} (randomized Hadamard; --kv-rot 0 disables)"
            else
                say "TurboQuant rotation: disabled (--kv-rot 0), plain Hadamard rotation stays"
            fi
            ;;
    esac

    # host-resident KV cache (patch 0005): requires a GGML_CUDA_KEPLER_KV_STREAM
    # build; llama.cpp itself enables FlashAttention for the streaming kernels
    if [ "${HOST_KV}" = "1" ]; then
        export LLAMA_KV_HOST=1
        say "KV cache: host-resident (LLAMA_KV_HOST=1) - streamed tile by tile by the"
        say "          Kepler streaming attention kernels; requires KEPLER_KV_STREAM=ON at build time"
    fi
}

case "${MODE}" in
    auto)
        if   [ "${SIZE_MB}" -le 900  ]; then MODE=tiny
        elif [ "${SIZE_MB}" -le 1600 ]; then MODE=small
        elif [ "${SIZE_MB}" -le 2100 ]; then MODE=medium
        else                                MODE=large
        fi
        say "model is ~${SIZE_MB}MB -> mode '${MODE}'"
        ;;
esac

kv_args

case "${MODE}" in
    tiny|small)
        say "full GPU offload (~${SIZE_MB}MB weights, ctx 2048, KV preset '${KV}')"
        exec "${CLI}" -m "${MODEL}" --kepler-preset balanced ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
        ;;
    medium|large)
        free="$(free_mb)"
        case "${free}" in ''|*[!0-9]*) free=0 ;; esac
        if [ "${free}" -eq 0 ]; then
            say "WARNING: could not read free VRAM (is nvidia-smi installed?) - using the preset's -ngl 8"
            exec "${CLI}" -m "${MODEL}" --kepler-preset hybrid ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
        fi
        NGL="$(hybrid_ngl)"
        say "hybrid offload: ${NGL}/${N_LAYERS} layers on GPU (free VRAM ~${free}MB, ctx 1536, KV preset '${KV}')"
        exec "${CLI}" -m "${MODEL}" --kepler-preset hybrid -ngl "${NGL}" ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
        ;;
    gen-max)
        exec "${CLI}" -m "${MODEL}" --kepler-preset gen-max ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
        ;;
    prefill-max)
        exec "${CLI}" -m "${MODEL}" --kepler-preset prefill-max ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
        ;;
    *)
        say "unknown mode '${MODE}' (auto|tiny|small|medium|large|gen-max|prefill-max)"
        usage
        ;;
esac
