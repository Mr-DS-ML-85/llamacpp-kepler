# llamacpp-kepler — run llama.cpp on NVIDIA Kepler (GT 710 / GTX 6xx-7xx / Tesla K)

Patch series + helper files that add **Kepler (compute capability 3.5/3.7) support** to current
llama.cpp `main`, built for a **GT 710 2GB GDDR5** homelab GPU running CUDA 11.4.
Base commit: upstream `ggml-org/llama.cpp` `65c49a2e` (2026-12-12) — no forks involved.

For requirements (470 legacy driver, CUDA 11.4-11.8, host GCC), VRAM budget tables for 0.5B-4B
models, preset documentation and tuning — plus the complete GGUF format guide (TQ1_0/TQ2_0 ternary,
Q1_0/Q2_0, MXFP4/NVFP4, F8_E4M3), Unsloth Dynamic (UD) GGUF guidance, KV-cache quantization
presets (`--kv int8|int4|k8v4|k4v4`) with the **TurboQuant randomized rotation**, the
**MFlashKV-style host-RAM KV cache** (`--host-kv`), the **CUDA 13→11.4 source translator**
(`scripts/cuda13to11.py`) and the custom-driver landscape (nvdriver, nouveau, open kernel
modules, 470 legacy) — read **[README-KEPLER.md](README-KEPLER.md)**.

## What is in this folder

| Path | What it is | Where it goes in your fork |
|---|---|---|
| `patches/0001-*.patch` | CMake: `GGML_CUDA_KEPLER` option (sm_35/37 targets, CUDA 12 guard, FA/graphs off) | applied with `git am` |
| `patches/0002-*.patch` | CLI: `--kepler-preset {balanced,gen-max,prefill-max,hybrid}` runtime flag | applied with `git am` |
| `patches/0003-*.patch` | `kepler/` helper scripts, CI workflow, README-KEPLER | applied with `git am` |
| `patches/0004-*.patch` | **TurboQuant-style randomized KV rotation** (`LLAMA_KV_ROT_SIGNS`) on top of the upstream Hadamard KV rotation — orthogonal transform, less quantization noise for every quantized cache type | applied with `git am` |
| `patches/0005-*.patch` | **MFlashKV-style streaming attention kernels** (`kepler-stream.cu`, `GGML_CUDA_KEPLER_KV_STREAM`) + `LLAMA_KV_HOST=1` host-RAM KV cache — 256-row tiles over PCIe, 2 in flight, in-kernel q8_0/q4_0 dequant; unlocks K8V4/K4V4 on Kepler | applied with `git am` |
| `patches/0006-*.patch` | **CUDA 13→11.4 source translator** (`scripts/cuda13to11.py` + `cuda13-compat.cuh`) with a self-verifying test corpus | applied with `git am` |
| `patches/0007-*.patch` | Scripts/CI/docs refresh: `--kv-rot`, `--host-kv`, binary-name detection (`llama-app`/`llama`/`llama-cli`), CI runs the translator selftest | applied with `git am` |
| `kepler/build-linux-kepler.sh` | one-switch build helper (KEPLER_KV_STREAM=ON default) | `<repo>/kepler/` |
| `kepler/run-kepler.sh` | model-size-aware launcher: `--kv` presets, `--kv-rot`, `--host-kv`, `--quants` cheat sheet | `<repo>/kepler/` |
| `github-workflow/kepler-cuda.yml` | CI: compile check + translator selftest in the CUDA 11.4 container | `<repo>/.github/workflows/` |
| `README-KEPLER.md` | full documentation | `<repo>/README-KEPLER.md` |

## Apply and build (verified path)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git am /path/to/llamacpp-kepler/patches/*.patch     # all 7, in order

# one-switch build (assumes CUDA 11.4 at /usr/local/cuda and g++-10 installed):
kepler/build-linux-kepler.sh

# run a model sized for your card:
kepler/run-kepler.sh ~/models/qwen2.5-1.5b-q4km.gguf auto

# INT8 KV cache with the TurboQuant rotation:
kepler/run-kepler.sh ~/models/llama-3.2-3b-q4.gguf auto --kv int8

# full K8V4 with the KV cache in host RAM (frees ~all KV VRAM on a 2 GB card):
kepler/run-kepler.sh ~/models/llama-3.2-3b-q4.gguf auto --kv k8v4 --host-kv
```

Prefer plain apply without commit authorship? `git apply` instead of `git am` also works
(`git apply /path/to/llamacpp-kepler/patches/*.patch`).

## Make it your GitHub fork

1. Fork `ggml-org/llama.cpp` on GitHub (or create an empty repo).
2. Add your fork as a remote and push the patched branch:

```bash
git remote add fork git@github.com:<you>/llama.cpp.git
git push -u fork master:master            # or any branch you like
```

3. Once pushed, the included GitHub Actions workflow (`.github/workflows/kepler-cuda.yml`)
   runs a Kepler compile/link check **and the cuda13to11 translator self-test** on every
   change to `ggml-cuda` in the CUDA 11.4 container.
   Enable Actions in the repo settings if it asks.

## What was verified

- All **7 patches apply cleanly in order** (`git am`) onto pristine upstream `65c49a2e`.
- Full `ggml-cuda` compile + link for `sm_35` with the **real CUDA 11.4 packages**
  (`nvcc V11.4.152`, NVIDIA cuda-11.4 debs, GCC 10 host, CMake 3.31): all 373 build
  targets, `cuobjdump --list-elf` shows **154 native Kepler SASS cubins**
  (including `kepler-stream.1.sm_35.cubin`).
- The **cuda13to11 translator self-test passes** with the CUDA 11.4 toolchain:
  translated CUDA-13-style snippets (cuda::barrier, cuda::atomic_ref, memcpy_async, PDL,
  cudaLaunchKernelEx, __grid_constant__, FP8) compile for sm_35, and the E4M3 conversion
  is unit-tested on the host CPU (all 126 encodings idempotent).
- Upstream `main` compiles for sm_35 with **zero code changes**: every blocker was
  configuration-level (architecture list), which is what patch 0001 fixes.
- The `--kepler-preset` flag and the KV presets were exercised via the helpers;
  the TurboQuant rotation composes with the stock cache types in the CPU build.
- Runtime on physical Kepler hardware (your GT 710) is the one thing this sandbox could
  not run — the smoke test in README-KEPLER.md takes under a minute, please run it after
  your first build.

## Credits

- Upstream llama.cpp maintainers for keeping pre-Pascal fallback paths alive.
- [babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) for prior Kepler
  restoration work (Tesla K80 numbers), and
  [ggml-org/llama.cpp#18743](https://github.com/ggml-org/llama.cpp/issues/18743) for the
  original "no kernel image" report.
- TurboQuant (arXiv:2504.19874, Google Research) for the randomized-rotation method
  behind patch 0004; MiniMax (github.com/MiniMax-AI/MFlashKV, arXiv:2612.09588) for the
  accelerator-driven KV streaming design patch 0005 adapts to PCIe.

License: MIT (same as llama.cpp).
