# llamacpp-kepler — run llama.cpp on NVIDIA Kepler (GT 710 / GTX 6xx-7xx / Tesla K)

Patch series + helper files that add **Kepler (compute capability 3.5/3.7) support** to current
llama.cpp `main`, built for a **GT 710 2GB GDDR5** homelab GPU running CUDA 11.4.
Base commit: upstream `ggml-org/llama.cpp` `65c49a2e` (2026-12-12) — no forks involved.

For requirements (470 legacy driver, CUDA 11.4-11.8, host GCC), VRAM budget tables for 0.5B-4B
models, preset documentation and tuning — plus the complete GGUF format guide (TQ1_0/TQ2_0 ternary,
Q1_0/Q2_0, MXFP4/NVFP4, F8_E4M3), Unsloth Dynamic (UD) GGUF guidance, KV-cache quantization
presets (`--kv int8|int4|k8v4|k4v4`) and TurboQuant / MiniMax MFlashKV research — read
**[README-KEPLER.md](README-KEPLER.md)**.

## What is in this folder

| Path | What it is | Where it goes in your fork |
|---|---|---|
| `patches/0001-*.patch` | CMake: `GGML_CUDA_KEPLER` option (sm_35/37 targets, CUDA 12 guard, FA/graphs off) | applied with `git am` |
| `patches/0002-*.patch` | CLI: `--kepler-preset {balanced,gen-max,prefill-max,hybrid}` runtime flag | applied with `git am` |
| `patches/0003-*.patch` | `kepler/` helper scripts, CI workflow, README-KEPLER | applied with `git am` |
| `kepler/build-linux-kepler.sh` | one-switch build helper (included in 0003) | `<repo>/kepler/` |
| `kepler/run-kepler.sh` | model-size-aware launcher with `--kv` KV-quant presets (INT8/INT4/K8V4) and `--quants` cheat sheet (included in 0003) | `<repo>/kepler/` |
| `github-workflow/kepler-cuda.yml` | CI compile check in the CUDA 11.4 container (included in 0003) | `<repo>/.github/workflows/` |
| `README-KEPLER.md` | full documentation (included in 0003) | `<repo>/README-KEPLER.md` |

## Apply and build (verified path)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git am /path/to/llamacpp-kepler/patches/*.patch

# one-switch build (assumes CUDA 11.4 at /usr/local/cuda and g++-10 installed):
kepler/build-linux-kepler.sh

# run a model sized for your card:
kepler/run-kepler.sh ~/models/qwen2.5-1.5b-q4km.gguf auto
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
   runs a Kepler compile/link check on every change to `ggml-cuda` in the CUDA 11.4 container.
   Enable Actions in the repo settings if it asks.

## What was verified

- Full `ggml-cuda` compile + link for `sm_35` with the **real CUDA 11.4 packages**
  (`nvcc V11.4.152`, NVIDIA cuda-11.4 debs, GCC 10 host, CMake 3.31).
- Upstream `main` compiles for sm_35 with **zero code changes**: every blocker was
  configuration-level (architecture list), which is what the patches fix.
- `llama-cli` links on the CPU path and the `--kepler-preset` flag was exercised end-to-end
  (valid + invalid values, help text, env-var form).
- Runtime on physical Kepler hardware (your GT 710) is the one thing this sandbox could not
  run — the smoke test in README-KEPLER.md takes under a minute, please run it after your
  first build.

## Credits

- Upstream llama.cpp maintainers for keeping pre-Pascal fallback paths alive.
- [babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) for prior Kepler
  restoration work (Tesla K80 numbers), and
  [ggml-org/llama.cpp#18743](https://github.com/ggml-org/llama.cpp/issues/18743) for the
  original "no kernel image" report.

License: MIT (same as llama.cpp).
