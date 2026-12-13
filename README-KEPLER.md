# llama.cpp on NVIDIA Kepler (GT 710 / GTX 6xx-7xx / Tesla K) — 1-4B models on 2 GB

This repository adds **legacy NVIDIA Kepler support** (compute capability 3.5 / 3.7) on top of
current llama.cpp `main`, targeted at small cards like the **GeForce GT 710 2GB GDDR5**:

* a single-switch CMake option `GGML_CUDA_KEPLER=ON` that produces a working `sm_35`/`sm_37` CUDA build,
* a runtime flag `--kepler-preset {balanced,gen-max,prefill-max,hybrid}` with VRAM-tuned defaults,
* KV-cache quantization presets — `--kv int8`, `--kv int4`, `--kv k8v4`, `--kv k4v4` — composed from
  stock llama.cpp flags, with the TurboQuant-style randomized KV rotation (`--kv-rot`, patch 0004),
* MFlashKV-style **host-RAM KV cache** (`--host-kv`, patch 0005): the streaming attention kernels
  (`GGML_CUDA_KEPLER_KV_STREAM`) fetch the KV cache tile by tile over PCIe with in-kernel q8_0/q4_0
  dequant — which also unlocks the full K8V4/K4V4 presets on Kepler,
* `scripts/cuda13to11.py` + `cuda13-compat.cuh` (patch 0006): a tested source translator that
  compiles CUDA 12/13-era kernel code down to CUDA 11.4 / sm_35,
* a complete GGUF format guide (legacy quants, K-quants, i-quants, TQ1_0/TQ2_0 ternary, the new
  Q1_0/Q2_0, MXFP4/NVFP4/FP8) plus Unsloth Dynamic (UD) GGUF guidance,
* build + run helper scripts and a CI workflow that keeps the Kepler path compiling (and runs the
  translator self-test in the CUDA 11.4 container).

Everything is based on **upstream `main` only** (verified on `65c49a2e`, 2026-12-12; the quantization
and KV-cache facts below were re-checked against current `main` sources on 2026-12-13: `ggml.h`,
`ggml-common.h`, `common/arg.cpp`, `mmq.cu`, `mmvq.cu`, `fattn.cu`, `ggml-cuda.cu`, `common.cuh`,
`llama-kv-cache.cpp`, `llama-graph.cpp`) — no forks. Note the binary name: current `main` calls the
main executable `llama-app`; older trees called it `llama-cli` — the scripts detect both.

---

## Why this is needed

| Event | Consequence for Kepler |
|---|---|
| CUDA 11.x deprecated Kepler (compute 3.5/3.7) | last toolkit line that can still emit `sm_35` code |
| **CUDA 12.0 removed Kepler** | any CUDA 12+ build *cannot* target Kepler at all |
| NVIDIA moved Kepler to the **470.xx legacy driver branch** (last: `470.256.02`) | you must run the 470 legacy driver |
| llama.cpp dropped `sm_35` from its default architecture list | default CUDA builds emit no Kepler kernels |

The last row is the sneaky one: if you build llama.cpp with CUDA 11.4 and *think* you support your
GT 710, the build actually contains only sm_50+ code. At runtime every CUDA kernel launch fails with

```
CUDA error: no kernel image is available for execution on the device
```

exactly as reported for a Tesla K40c in [issue #18743]. The user there built with an unsupported
`CUDA_ARCH_LIST` variable that llama.cpp's CMake never reads. `GGML_CUDA_KEPLER` fixes this by
setting the architectures the supported way (`CMAKE_CUDA_ARCHITECTURES`).

## Requirements

**Card**: a Kepler part — GT 710 (GK208, CC 3.5), GTX 660/680/780, Tesla K40/K80, etc.
> Some GT 710 boards are **GF119 (Fermi, CC 2.1)** — those are *not* supported (Fermi was removed
> from CUDA long before Kepler). Verify with:
> `nvidia-smi --query-gpu=compute_cap --format=csv` (must print `3.5` or `3.7`)
> or `cat /proc/driver/nvidia/gpus/*/information | grep -i "model\|chip"`.

| Component | Requirement | Notes |
|---|---|---|
| Driver | NVIDIA **470.xx** legacy (e.g. `470.256.02`) | newest branch that supports Kepler; on Debian/Ubuntu: `nvidia-driver-470` packages or the `.run` file from nvidia.com |
| CUDA toolkit | **11.4** (what this was verified with) up to 11.8 | 11.8 is the last release accepting `sm_35` |
| Host compiler | GCC ≤ 10 with CUDA 11.4.0; GCC ≤ 11 with 11.4.1+ | e.g. on Ubuntu 22.04 install `g++-10` and pass it via `-DCMAKE_CUDA_HOST_COMPILER=g++-10` |
| CMake | ≥ 3.18 | for `CMAKE_CUDA_ARCHITECTURES` |
| Python | not required for the build | |

Build verified end-to-end with the exact NVIDIA `cuda-11.4` packages (`nvcc V11.4.152`,
the `cuda-nvcc`/`cuda-cudart`/`libcublas`/`cuda-cccl`/`cuda-nvml-dev` 11.4 debs) and GCC 10:
the full `ggml-cuda` backend and `llama-app` compile and link for `sm_35` with zero source
changes, and `cuobjdump --list-elf` confirms 114 native Kepler SASS kernel images embedded in
the resulting `llama-app` binary (plus `compute_35` PTX so sm_37 parts can JIT) — including the
quantized decode kernels, which is what makes every GGUF format below work. Runtime on
physical Kepler hardware was not possible in that environment — run the smoke test above after
your first build.

## Quick start

```bash
git clone https://github.com/<you>/llama.cpp && cd llama.cpp
kepler/build-linux-kepler.sh                  # configures + builds build-kepler/

# smoke test
./build-kepler/bin/llama-app --list-devices
./build-kepler/bin/llama-app -m model-1b-q4.gguf --kepler-preset balanced -ngl all \
    -p "Hello Kepler" -n 64

# let the helper size everything for your card + model:
kepler/run-kepler.sh model-3b-q4.gguf auto

# ... with INT8 KV cache quantization + the TurboQuant randomized rotation
# (frees ~23% of KV memory, quality-neutral in exact math):
kepler/run-kepler.sh model-3b-q4.gguf auto --kv int8

# MFlashKV-style: whole KV cache in host RAM, full K8V4 on the 2 GB card:
kepler/run-kepler.sh model-3b-q4.gguf auto --kv k8v4 --host-kv

# what quant formats exist (weights + KV cache)?
kepler/run-kepler.sh --quants
```

### Applying the patches to a fresh upstream clone

If you are starting from pristine upstream `main`:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git am /path/to/patches/00*.patch      # 0001 cmake, 0002 CLI flag, 0003 kepler extras,
                                       # 0004 TurboQuant rotation, 0005 KV streaming,
                                       # 0006 cuda13to11 translator, 0007 script refresh
```

## Build options

| Option | Default | Meaning |
|---|---|---|
| `GGML_CUDA_KEPLER=ON` | OFF | one switch: builds Kepler targets, refuses CUDA ≥ 12 with a clear error, disables the FlashAttention kernels (compile fine for sm_35 but are not validated on pre-Pascal hardware; ggml automatically falls back to the classic attention path) and CUDA graphs for this build |
| `GGML_CUDA_KEPLER_ARCHS` | `35` | CMake architecture list. `35` = SASS + PTX for compute_35 — the PTX lets sm_37 parts (GTX 780 Ti / Titan / K20 / K80) JIT. Use `35;37` for native sm_37 SASS too |
| `GGML_CUDA_KEPLER_KV_STREAM` | OFF | build the MFlashKV-style streaming attention kernels (`kepler-stream.cu`): on compute capability 3.x they claim the flash-attention op for the shapes they implement, stream host-resident KV tiles over PCIe (2 in flight) and dequantize q8_0/q4_0 in-kernel. Never selected on other GPUs; with this OFF a Kepler build behaves exactly like patch 0001-0003 |
| `CMAKE_CUDA_ARCHITECTURES` | — | if you set it yourself it wins over the preset, for mixing e.g. `35;86` (rare) |

Manual build:

```bash
cmake -B build-kepler -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DGGML_CUDA_KEPLER=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=g++-10
cmake --build build-kepler -j$(nproc)
```

## Runtime presets — `--kepler-preset`

Accepted by `llama-app` (older trees: `llama-cli`) and `llama-server`. Put it **before** other flags so explicit flags can override:

| Preset | `-c` | `-b` | `-ub` | `-ngl` | `-fa` | Intended use |
|---|---|---|---|---|---|---|
| `balanced` | 2048 | 128 | 256 | all | off | 0.5-2B Q4 models fully in VRAM |
| `gen-max` | 1024 | 64 | 128 | all | off | squeeze maximum generation tok/s (1-2B) |
| `prefill-max` | 2048 | 256 | 512 | all | off | fastest prompt ingestion when VRAM allows |
| `hybrid` | 1536 | 96 | 128 | 8 (tune!) | off | 3-4B models, partial offload |

The flag prints what it applied. FlashAttention is pinned off because the FA kernels are compiled
for pre-Pascal targets but are **not validated on Kepler hardware** — the classic `KQ_softmax`
attention path is well-tested there and is also what `--fa off` selects on any GPU.
If you want to experiment with FA on Kepler, remove the two `set(... OFF)` lines from the
`GGML_CUDA_KEPLER` block in `ggml/src/ggml-cuda/CMakeLists.txt` and rebuild.

`kepler/run-kepler.sh <model.gguf> [mode] [--kv <preset>]` layers on top of this:

* `auto` picks the mode from the GGUF file size,
* for 3B/4B models it reads your **free VRAM** via `nvidia-smi`, reads the model's layer count
  straight from the GGUF header (no external tools needed), and computes a safe `-ngl` so the GPU
  side actually fits (420 MB reserved for the CUDA context, cuBLAS workspaces and activations),
* `--kv <preset>` adds KV-cache quantization (next sections).

### VRAM budget for a GT 710 2GB (headless ⇒ ~1.85 GB usable)

Approximate Q4_K_M sizes and what fits (KV cache f16, classic attention):

| Model size | Q4_K_M weights | Full offload? | Recommended |
|---|---|---|---|
| 0.5B | ~0.4 GB | yes, comfortably | `balanced` |
| 1B | ~0.8 GB | yes | `balanced` |
| 1.5B | ~1.0 GB | yes | `balanced` |
| 2B | ~1.6 GB | borderline | `gen-max` (ctx 1024) or `hybrid` |
| 3B | ~1.9-2.0 GB | no | `hybrid` — roughly 20-24 layers on GPU |
| 4B | ~2.3-2.5 GB | no | `hybrid` — roughly 18-21 layers on GPU |

For a display-attached GT 710 subtract another ~250 MB (framebuffer + window manager).
KV quantization stretches this budget: `--kv int8` shrinks the KV share by ~23% (see the
table in the KV section), which at 2k context is worth ~15-55 MB depending on the model —
often the difference between one more `-ngl` layer or a larger `-c`.

## GGUF formats: what runs on Kepler

### How quantized tensors execute on this card

Every GGUF tensor type in current `main` compiles sm_35 kernels, so **all of them load and run**
— the differences are only in speed:

1. **Decode (1-few query tokens)**: quantized weights are read *packed* by the MMVQ kernels.
   `ggml_cuda_should_use_mmvq()` (mmvq.cu) has no pre-Pascal exclusion — for everything below
   Volta it falls through to the generic small-batch rule — and the kernels carry a
   `pascal_older` variant for old architectures. The byte-wise dot products use
   `ggml_cuda_dp4a()` (common.cuh), which maps to the hardware `__dp4a` intrinsic on
   CC ≥ 6.1 and to a **software emulation** on older GPUs like Kepler. So generation-time
   matmuls (including the attention K read) consume the packed 4/8-bit data directly.
2. **Prefill / large batches (GEMM)**: the fused integer-kernel path (MMQ) requires *real*
   `__dp4a` (CC 6.1) or tensor-core mma. `ggml_cuda_should_use_mmq()` (mmq.cu) therefore
   returns false on Kepler, and batches are **dequantized to f16 and multiplied with cuBLAS**.
   Correct, and at GT 710 speed it is cheap: prefill on this card is compute-bound
   (≈0.35 FP32 TFLOPS) long before it is bandwidth-bound, so the dequant detour costs a few
   percent, not a catastrophe.
3. **FlashAttention**: disabled in Kepler builds (see above) — attention runs the classic
   `KQ_softmax` path. This only matters for V-cache quantization (below).

### The int4 question — "don't Kepler forks support int4?"

Yes, int4 works — and it always has, via exactly the two paths above. GGUFs like `Q4_0`,
`Q4_K_M`, `IQ4_XS`, `UD-Q4_K_XL` or `NVFP4` all load and generate correctly on Kepler with this
patch series. To be precise about the one thing Kepler *cannot* do: the **MMQ GEMM kernels**
(the fused int4 matrix engine that made Pascal famous) need the `__dp4a` intrinsic, which
Kepler silicon predates (2012). Community forks from the CUDA 9/10 era never had MMQ on
sm_35 either — their "int4 support" was the same decode-kernels + dequant-GEMM combination you
get from current `main` plus this patch series. Nothing extra is required, and nothing extra is
possible on this silicon: there is no fork anywhere that gives sm_35 a real int4 GEMM.

### Weight formats (complete list, current `main`)

bpw with `*` = Llama-3.1-8B effective values from upstream `tools/quantize/README.md`
(they include the tensors kept at higher precision); bpw with `°` = block-level math from
`ggml-common.h`. File size ≈ parameters × bpw / 8.

| Format | bpw | Notes | On a 2 GB card |
|---|---|---|---|
| F32 | 32 | conversion source | — |
| F16 | 16.0* | max quality reference | ≤0.5B full offload |
| BF16 | 16 | bf16 checkpoints; no fast bf16 hardware below Ampere, so it dequants | ≤0.5B full offload |
| Q8_0 | 8.5* / 8.5° | near-lossless | ≤1.5B full; 2B hybrid |
| Q6_K | 6.56* | excellent quality/size | 1-2B full; 3B hybrid |
| Q5_K_M / Q5_K_S | 5.70* / 5.57* | | 1.5-2B full |
| Q5_1 / Q5_0 | 6.0° / 5.5° | legacy block quants | like Q5_K |
| Q4_K_M / Q4_K_S | 4.89* / 4.67* | **the default recommendation** | 1-2B full; 3B hybrid; 4B tight hybrid |
| IQ4_NL / IQ4_XS | 4.68* / 4.46* | i-quants, nonlinear codebook, want an imatrix | 1-2B full; 3B hybrid |
| MXFP4 | 4.25° | OCP MX 4-bit (per-32 scales); made for Blackwell tensor cores (`mma with block scale`) and MoE presets (`MXFP4_MOE`) | runs via dequant; no advantage here |
| NVFP4 | 4.5° | 16-element E4M3 sub-block scales; Blackwell-oriented | runs via dequant; skip on Kepler |
| Q4_1 / Q4_0 | 5.0° / 4.5° | legacy block quants | 1-2B full; 3B hybrid |
| Q3_K_L / Q3_K_M / Q3_K_S | 4.30* / 4.00* / 3.64* | | 4B hybrid |
| IQ3_M / IQ3_S / IQ3_XS / IQ3_XXS | 3.76* … 3.25* | i-quants | 4B hybrid |
| Q2_K / Q2_K_S | 3.16* / 2.97* | noticeable loss at 4B scale | 4B hybrid (or avoid) |
| IQ2_M … IQ1_S | 2.93* … 2.00* | i-quants, quality drops fast | 4B fits; expect damage |
| Q2_0 | 2.25° | new minimal 2-bit block format (group 64) — completes the Q1_0/Q2_0/Q4_0/Q8_0 family | 4B full-ish |
| TQ2_0 | 2.06° | **ternary models only** (TriLM, BitNet b1.58) — "ternarization" | TriLM-class 3.8B ≈ 1 GB, full offload |
| TQ1_0 | 1.69° | ternary models only | TriLM-class 1.8B ≈ 0.4 GB |
| Q1_0 | 1.125° | new minimal 1-bit block format (group 128) | 1-bit-era models |
| F8_E4M3 | 8 | FP8 E4M3 weights (also a KV cache type) | runs via dequant |

Not found in files: `Q8_1` and `Q8_K` (internal/accumulator types). Removed from GGUF files in
current `main`: the old KV-specialized `Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8` and `IQ4_NL_*`
variants (marked "support has been removed from gguf files" in `ggml.h`) — KV quantization now
reuses the standard types (below).

On **ternary formats**: TQ1_0/TQ2_0 come from [PR #8151] ("ternary packing for TriLMs and
BitNet b1.58", 1.6875/2.0625 bpw) and are *only meaningful for models trained to be ternary*
— quantizing an ordinary Llama/Qwen checkpoint into {-1, 0, +1} destroys it. Q1_0/Q2_0 are the
new minimal 1/2-bit block formats (see the "Ternary Bonsai" discussion [r_bonsai] and
[issue #29058] for how they landed as types 41/42); MXFP4/NVFP4 exist for Blackwell-era serving
and convert scripts.

### Making your own quantized GGUF

```bash
# importance matrix (recommended for i-quants and all low-bpw work), then quantize:
./build-kepler/bin/llama-imatrix -m calibration.txt -f wiki.txt -o imatrix.dat model-f16.gguf
./build-kepler/bin/llama-quantize --imatrix imatrix.dat model-f16.gguf model-q4km.gguf Q4_K_M
```

The letter case does not matter (`q4_k_m` == `Q4_K_M`); every name from the table above is
accepted by `llama-quantize`, mixed presets included. For 1-4B models on 2 GB prefer
`Q4_K_M`/`Q5_K_S` at ≤2B and `Q3_K_M`/`IQ3_M`-class at 4B — or grab a ready-made
Unsloth Dynamic GGUF (next section).

## Unsloth Dynamic (UD) GGUFs — no special support needed

**Unsloth Dynamic** ("Dynamic 2.0", now 3.0) quants are *not a new format*: they are ordinary
GGUFs whose tensors are quantized **per-layer with selective upcasting** — sensitive layers
(attention, gate, embeddings...) get higher-precision types, the rest gets lower ones, tuned
with an importance matrix. Unsloth's claims for the current generation: >10% better top-1
accuracy at equal size vs other providers, with UD-Q2_K_XL about +8% over the next best quant
([unsloth docs]).

Because every tensor inside is a standard GGML type from the table above, UD GGUFs run on
**any** current llama.cpp binary — including this Kepler build. There is nothing to enable.

Current Dynamic 3.0 lineup ([unsloth docs], [unsloth collection]):

```
UD-Q2_K_XL  UD-Q3_K_XL  UD-Q4_K_XL  UD-Q2_K  UD-Q4_K_M  UD-Q5_K_M  UD-Q6_K  UD-Q8_0
UD-IQ1_S  UD-IQ1_M  UD-IQ2_XXS  UD-IQ2_S  UD-IQ2_M  UD-IQ3_XXS
```

Picks for a GT 710 2GB (sizes are params × bpw / 8 estimates):

| Model size | Recommended UD pick | ~file size | Mode |
|---|---|---|---|
| 0.5-1B | UD-Q8_0 or UD-Q6_K | 0.6-1.1 GB | `balanced`, everything fits |
| 1.5-2B | UD-Q5_K_M / UD-Q4_K_XL | 1.0-1.4 GB | `balanced` (2B: `gen-max`) |
| 3B | UD-Q4_K_XL | ~1.9 GB | `hybrid` (auto computes -ngl) |
| 4B | UD-Q3_K_XL — or UD-Q2_K_XL to keep more layers on GPU | 1.3-2.0 GB | `hybrid` |

Ternary note: for TriLM/BitNet-class models Unsloth and others ship TQ1_0/TQ2_0 quants — at
1.7-2.1 bpw a 3.8B ternary model lands around 1 GB and runs **fully offloaded** on this card,
the best weight/quality fit a 2 GB Kepler can get today.

## KV cache quantization: INT8 / INT4 / K8V4

### What current `main` accepts

`-ctk/--cache-type-k` and `-ctv/--cache-type-v` accept exactly these types
(`kv_cache_types` in `common/arg.cpp`):

```
f32  f16  bf16  f8_e4m3  q8_0  q4_0  q4_1  iq4_nl  q5_0  q5_1
```

The CUDA FlashAttention path supports `f32/f16/bf16/q4_0/q4_1/q5_0/q5_1/q8_0/f8_e4m3` for KV
(`fattn.cu`), including **mixed K/V types** — so a true `K=q8_0, V=q4_0` combination is valid on
FA-capable builds. `iq4_nl` KV exists for the classic attention path.

### The FlashAttention rule — and what it means on Kepler

Current llama.cpp **errors out when the V cache is quantized and FlashAttention is not used**
— see [issue #25007] ("FA auto-disables, and the quantized-V path then errors out because it
needs FA") and [AI Atlas on -fa]. The **K side has no such requirement**: a `q8_0`/`q4_0` K
cache works with the classic attention path, which is exactly what Kepler builds run.

Consequences for this repository:

* `--kv int8` and `--kv int4` (K-side quantization) are **fully available** on every Kepler build,
* `--kv k8v4` / `--kv k4v4` need attention that accepts a quantized V. Two ways on this card:
  on another GPU (FA-capable build, cc ≥ 6.0) as before, or on Kepler itself with `--host-kv`
  on a `GGML_CUDA_KEPLER_KV_STREAM` build — the streaming kernels implement the
  flash-attention op for sm_35, so llama.cpp keeps FA enabled and the quantized-V path works,
* forcing `-fa on` in a stock Kepler build (no KV_STREAM) would schedule attention on the CPU — do not.

### `run-kepler.sh --kv` presets

| Preset | Flags on a stock Kepler build | Flags with `--host-kv` (KV_STREAM build) or on cc ≥ 6.0 | KV memory vs f16 |
|---|---|---|---|
| `f16` (default) | — | — | 100% |
| `int8` (aliases `int`, `8`) | `-ctk q8_0` | same | ~77% |
| `int4` | `-ctk q4_0` | same | ~64% |
| `k8v4` | `-ctk q8_0` (V stays f16) | `-ctk q8_0 -ctv q4_0 -fa on` | ~77% / ~41% |
| `k4v4` | `-ctk q4_0` (V stays f16) | `-ctk q4_0 -ctv q4_0 -fa on` | ~64% / ~28% |

For every quantized preset the script also sets the TurboQuant rotation seed
(`LLAMA_KV_ROT_SIGNS=1`, see the next sections); `--kv-rot 0` keeps only the plain upstream
Hadamard rotation.

### What you save

Per-token KV bytes = 2 × layers × kv_heads × head_dim × bytes/elem. Worked examples
(computed from the models' public configs; bytes/elem: f16 2.0, q8_0 1.0625, q4_0 0.5625):

| Model (ctx 2048) | f16 KV | `--kv int8` (K=q8_0) | K8V4 (FA build) | INT4 both |
|---|---|---|---|---|
| Llama-3.2-1B (16L, 8KV, hd64) | 64.0 MB | 49.0 MB (-23%) | 26.0 MB (-59%) | 18.0 MB (-72%) |
| Qwen2.5-1.5B (28L, 2KV, hd128) | 56.0 MB | 42.9 MB (-23%) | 22.8 MB (-59%) | 15.8 MB (-72%) |
| Llama-3.2-3B (28L, 8KV, hd128) | 224.0 MB | 171.5 MB (-23%) | 91.0 MB (-59%) | 63.0 MB (-72%) |

Speed expectation: treat KV quantization as a **memory lever, not a speed lever**. Decode on a
40 GB/s card is bandwidth-bound; a `q8_0` K cache is read *packed* by the MMVQ path (≈47% fewer
bytes than f16 in the attention K read), so `--kv int8` should be roughly neutral-to-slightly-
faster while saving memory — but the KV cache is usually much smaller than the weights, so do
not expect miracles.

### Quality notes

* `q8_0` K cache is widely considered near-lossless in the community — recent builds also
  rotate the K cache by default, which helps scalar quantization a lot
  ([r/LocalLLaMA], [The Kaitchup]; external observations, benchmark your own prompts).
* `q4_0` K is where quality loss becomes visible on some models — try it and compare.
* V-cache quantization (FA builds only) is generally the lossier side; the classic advice is
  V at q8_0/q5_0, or, with the TurboQuant forks, `K=turbo4, V=turbo3` (below).
* `bf16` KV saves nothing over f16 (same 2 bytes/elem) — pointless on Kepler. `f8_e4m3` KV is
  aimed at FP8-era hardware; on this card use `q8_0`.

## TurboQuant — research summary (two things share the name)

**1. TQ1_0 / TQ2_0 weight formats — in upstream `main`, run on Kepler.**
Ternary packing for **ternary-trained models** (TriLMs, BitNet b1.58) added in [PR #8151]:
each weight is a trit {-1, 0, +1}; TQ1_0 = 1.6875 bpw (54 B/256 block), TQ2_0 = 2.0625 bpw
(66 B/256 block); `llama-quantize` lists them as "1.69 / 2.06 bpw ternarization". Community
measurements note TQ quants are also *fast to dequantize* on CPU, which helps hybrid runs.
They are meaningless for non-ternary checkpoints. Kepler status: **works** — integer-only
kernels, compiled for sm_35 with this patch series.

**2. Google TurboQuant — extreme *KV cache* quantization — the rotation stage is here (patch 0004).**
A Google Research + NYU method ([arXiv 2504.19874], "TurboQuant: Online Vector Quantization
with Near-optimal Distortion Rate", ICLR 2026; authors Zandieh, Daliri, Hadian, Mirrokni).
One fixed random rotation per vector makes coordinates near-Gaussian, then a small precomputed
scalar codebook quantizes them — no per-block scales/zero-points (which ordinary block quants
spend 1-2 bits/number on). Claims: practical 2.5-3.5 bits/value (the 2.5-bit variant uses
32 outlier channels at 3 bits + 96 channels at 2 bits for head_dim 128), within ~2.7x of the
theoretical distortion lower bound at every bit width, ≥6x KV memory cut with needle-in-a-
haystack intact, and up to 8x attention-logit speedup for 4-bit keys on H100
([morphllm], [kaitchup], Google blog 2026-03-24).

What this repo ships (patch 0004) is the paper's **randomized rotation** built on the rotation
machinery upstream `main` already has: `main` rotates quantized K/V caches with a Walsh-Hadamard
matrix (the deterministic stage — one reason `q8_0` K cache quality is as good as the community
reports). TurboQuant's transform is *random*; the standard randomized Hadamard is R = D·H with a
seeded ±1 sign diagonal D. Patch 0004 adds exactly that as `LLAMA_KV_ROT_SIGNS=<seed>`:

* the Hadamard matrix stays a plain Walsh-Hadamard because the backends' FWHT fast paths
  (`GGML_HINT_SRC0_IS_HADAMARD` — shared-memory FWHT, `src0` never read) do not read the
  matrix data at all; the diagonal is applied as elementwise muls around the Hadamard op
  (`llama_kv_rot_fwd`: R·x = D·(H·x), `llama_kv_rot_inv`: R⁻¹·x = H·(D·x)),
* R is orthogonal, so exact attention scores and outputs are unchanged — only the
  quantization noise of the cached K/V improves (incoherence processing before quantization),
* it composes with every cache type (`--kv int8/int4/k8v4/k4v4`), rotates K and V, and also
  randomizes the K-RoPE shift path (rotate-back → RoPE → rotate-fwd),
* it is skipped where the rotation belongs to the model format instead of the cache
  quantization (lightning-indexer/lid models incl. DeepSeek V4.1 — those fold the Hadamard
  into their latent tables, and are detected and left alone with a log line),
* `run-kepler.sh` sets seed 1 automatically for quantized presets; `--kv-rot 0` opts out.

Status in the ecosystem (as of 2026-12):

* **vLLM**: merged a TurboQuant attention backend on 2026-04-15 ([morphllm]).
* **llama.cpp `main`**: the rotation stage only; no `turbo3/turbo4` cache types. Tracking
  thread: [discussion #20969] "TurboQuant — Extreme KV Cache Quantization". TheTom's prototype
  [llama-cpp-turboquant] fork adds **`turbo3`** (3.25 bits/value, 4.9x compression, MSE 0.034)
  and **`turbo4`** (4.25 bits/value, 3.8x, MSE 0.009) as native cache types — first on Metal,
  CUDA partially done; reported on an M5 Max with a 35B MoE: initially 10.7 tok/s vs 85.5
  for q8_0, optimized to **98.7-99.5% of q8_0 speed through 32K context**, perplexity +1.1%
  (5.471 vs 5.414).
* **Verdict for this repo**: with the upstream-only constraint you get the full randomized
  transform stage on every quantized cache (quality lever, free), but *not* the 2.5-3.5-bit
  VQ codebook — those `turbo3/turbo4` types live in fork code. The memory levers here are
  `--kv int8/int4` (stock block quants through the random rotation) and K8V4/K4V4 once
  `--host-kv` unlocks the V side (patch 0005). When TurboQuant lands in `main` it will
  arrive as ordinary cache types and slot into `--kv` presets the same way.

## KV cache in RAM / on SSD?

Stock llama.cpp keeps the KV of GPU-offloaded layers in VRAM and of CPU layers in RAM;
the levers on this card:

* **Hybrid `-ngl`**: CPU-side layers keep their KV in system RAM automatically (`run-kepler.sh`
  `medium`/`large` computes this for you).
* **KV quantization** (`--kv`, above) — same goal, different axis.
* **`--host-kv`** (`LLAMA_KV_HOST=1`, patch 0005): keep the *whole* KV cache in host RAM on
  100 %-offloaded runs too, streamed by the Kepler attention kernels — next section.
* `--cache-reuse N`: reuses cached prompt chunks across requests instead of re-prefilling —
  big win for chat/agent-style workloads on slow prefill hardware.
* `mmap` (default): weights are paged in from disk on demand — only useful when layers run
  on the CPU.
* Third-party [llama-swap]: swaps whole models in/out of VRAM between requests — model
  swapping, not KV offload.

## MFlashKV-style host-RAM KV cache (patch 0005, `--host-kv`)

**MiniMax open-sourced MFlashKV** (2026-12-07, [minimax blog], [MiniMax-AI/MFlashKV],
arXiv:2612.09588): an accelerator-driven NVMe I/O engine that serves sparse-attention KV caches
from SSDs in 4 KiB blocks, fetching the blocks MSA2 selects two layers ahead while the model
keeps computing — SSD-backed KV matched an all-HBM baseline on their M4 traces at ~99.4 %
lower cost per GB (their numbers, Nov 2026 prices).

A GT 710 cannot talk to an NVMe pool — but the *pattern* translates to a homelab card, and
patch 0005 implements exactly that translation (`ggml/src/ggml-cuda/kepler-stream.cu`):

| MFlashKV (datacenter) | this repo (`--host-kv`) |
|---|---|
| KV blocks on remote NVMe SSD | KV cache in pinned host RAM (`LLAMA_KV_HOST=1`, placed in the backend's host buffer) |
| accelerator-driven UDMA reads | `cudaMemcpyAsync` tile reads issued from the GPU-side launcher on a dedicated prefetch stream |
| 4 KiB blocks, batched | 256-row KV tiles (one contiguous slab per tensor — the cache is row-major per token), 2 tiles in flight |
| prefetch two layers ahead | ring buffer of 3 staging slots: while tile N computes, tile N+1 is already on the wire |
| custom kernels read the blocks | fused online-softmax (flash) kernel reads the ring, dequantizes q8_0/q4_0 **in-kernel** (INT8/K8V4 traffic shrink) and writes only the attention output |

Selection is conservative: the kernels only claim the flash-attention op on compute
capability 3.x, for head dims divisible by 32 and the shapes they implement (no sinks/bias/kv-row-lists
— llama.cpp automatically falls back to the classic attention path for those models). On any
non-Kepler GPU they are never selected.

What it buys on a 2 GB card (GT 710, PCIe 2.0 x8):

* **VRAM**: the whole KV share of the budget comes back. A 3B model at 2048 ctx has ≈ 224 MB of
  f16 KV — that is 2-3 more offloaded layers, or room for a larger context. With `--kv k8v4`
  the host-side cache is also ~59 % smaller to stream.
* **K8V4/K4V4 unlocked**: with the streaming kernels answering the FA probe, llama.cpp keeps
  FlashAttention enabled on sm_35, so the quantized-V presets run their full form on this card.
* **Speed expectation (derived, not measured)**: decode reads the whole KV once per token
  through the pipe: PCIe 2.0 x8 ≈ 4 GB/s → f16 KV of 64 MB (1B @ 2048) ≈ ~60 tok/s ceiling,
  224 MB (3B @ 2048) ≈ ~17 tok/s; with K8V4 ~1.6-2.4× that. Real generation will land below
  these ceilings — benchmark with `llama-bench`.

Honest limits: this is compute-light, bandwidth-heavy streaming — it makes *capacity* possible,
not fast. The pinned-host allocation means the KV needs that much free system RAM. And unlike
MFlashKV (which co-designs a sparse-attention model to touch few blocks), dense attention
streams the whole cache — the SSD tier of the original design is *not* reproducible on PCIe,
which is why this implementation stops at host RAM.

## Custom drivers: why none of them can give Kepler CUDA 13

People are indeed writing clean-room NVIDIA drivers, and the projects are real (checked
2026-12-13) — but none of them changes the Kepler situation, for a structural reason:

> **PTX JIT is forward-only.** A driver loads PTX compiled for `.target sm_XX` onto hardware
> of capability ≥ XX only. CUDA 13 emits PTX for sm_75+ at the oldest; CUDA 12 dropped sm_35
> code generation entirely. No driver — proprietary, legacy or clean-room — can translate
> *down*: the missing instructions (warp matrices, cp.async, mbarrier, TMA, clusters) are
> hardware features a 2012/2013 GK chip lacks.

The landscape:

| Project | What it is | Kepler? |
|---|---|---|
| **[nvdriver]** (github.com/nvdriver/nvdriver) | clean-room `#![no_std]` **Rust** Linux kernel driver (`nvidia_rs.ko`), MIT, drop-in for unmodified `libcuda.so`/UVM/PyTorch/cuDNN/NCCL/llama.cpp; supports pre-GSP (Maxwell, Pascal, Volta) through Turing, Ampere, Hopper, Ada, Blackwell, Rubin | **No — Maxwell is the oldest supported generation** |
| **[NVIDIA open-gpu-kernel-modules]** | the official open kernel modules (dual GPL/MIT, since R515) | No — Turing and newer only |
| **[nouveau]** | the classic open-source driver; good Kepler *graphics* (Vulkan on Kepler+) | No CUDA compute stack at all |
| **NVIDIA 470.xx legacy** (last: 470.256.02) | the proprietary legacy branch | **Yes — the only driver with working Kepler CUDA**, paired with the CUDA 11.x runtime |

So for sm_35 the driver side is solved and frozen (470 legacy), and the only freedom is on
the compiler side — which is exactly what the rest of this repo is about: nvcc 11.4-11.8 can
still emit sm_35 SASS, so CUDA 12/13-era *source* is the sole route new kernels ever reach
a Kepler card. That is what `scripts/cuda13to11.py` (next section) is for.

## Bringing CUDA 12/13 kernels to sm_35: `scripts/cuda13to11.py` (patch 0006)

A source translator that scans `.cu`/`.cuh` files for CUDA 12/13-era constructs, reports each
with a rule id + rationale, and (`--fix`) rewrites the mechanical ones into CUDA-11.4-
compilable form. Rewritten files include `ggml/src/ggml-cuda/cuda13-compat.cuh`, which
provides sm_35-safe stand-ins — each verified against the actual cuda-11.4 packages:

| CUDA 12/13 construct | What CUDA 11.4 does | Compat provides |
|---|---|---|
| `<cuda/barrier>` | `#error "...only supported for sm_70 and up"` | `cuda::barrier` (sense-reversing, shared-memory atomics) |
| `<cuda/atomic>` (`cuda::atomic_ref`) | `#error "...sm_60 and up on *nix"`; libcudacxx 1.4 has no `atomic_ref` | CAS-loop `atomic_ref` (4/8-byte types) |
| `cuda::pipeline`, `cuda::memcpy_async` | cp.async is sm_80 hardware | degenerate synchronous pipeline (+ `__syncthreads()` for block scope) — semantics preserved, overlap lost (sm_35 never had any) |
| `cudaLaunchConfig_t` / `cudaLaunchKernelEx` / `cudaLaunchAttribute` | **do not exist** (all three arrived in CUDA 11.8) | minimal config struct + classic `<<<>>>` launch (PDL/cluster attrs dropped — matches upstream's own PDL gate) |
| `cudaGridDependencySynchronize()` etc. (PDL) | missing below CUDA 11.8/12.3 | no-ops |
| `__CUDA_ARCH_LIST__` | introduced in CUDA 11.5 | `350` fallback |
| `__grid_constant__` | CUDA 12.0 | dropped (const stays) |
| `cuda_fp8.h` / `__nv_fp8_e4m3` | header arrived in CUDA 11.8 | minimal saturating E4M3 type |
| `std::numeric_limits<...>::infinity()/max()` in `__global__` | constexpr host function — nvcc 11.4 rejects it for sm_35 (no `--expt-relaxed-constexpr`) | translator rewrites to `INFINITY`/`FLT_MAX`/`DBL_MAX` (+ `<cfloat>`) |
| raw `cp.async` PTX, `cluster.sync()`, `cuda::ptx::`, `arrive_tx` | sm_80/sm_90 hardware | **ERROR with explanation** — no safe translation exists; llama.cpp-style `CP_ASYNC_AVAILABLE` gating is detected and allowed |

Usage:

```bash
# scan only (report what would need changing)
python3 scripts/cuda13to11.py my_new_kernel.cu

# apply the rewrites in place
python3 scripts/cuda13to11.py --fix my_new_kernel.cu

# run the embedded test corpus; --check also compiles the translated
# snippets with nvcc for sm_35 and host-runs the FP8 conversion checks
python3 scripts/cuda13to11.py --selftest --check --arch sm_35

# rule table / background documentation
python3 scripts/cuda13to11.py --list-rules
python3 scripts/cuda13to11.py --doc drivers
```

The self-test is part of the CI workflow: the translated corpus must compile for sm_35 in the
CUDA 11.4 container, and the E4M3 conversion is unit-tested on the host CPU (all 126 non-NaN
encodings verified for encode→decode→encode idempotence, plus spot values: 0, ±1, 1.5,
448, saturation at 512, the 2⁻⁹ denormal, RNE ties, NaN passthrough).

Scope note: this is a practical, rule-based translator for the language/runtime surface that
llama.cpp-style kernels use — not a full C++ re-architecting tool. Constructs it cannot
translate safely (clusters, TMA, raw cp.async) are reported as hard errors with pointers to
the gated-helper pattern instead of being silently broken.

## Performance expectations (and how to tune)

Honest framing: these are **derived estimates**, not measurements on your exact card — please
benchmark and tune. The GT 710 GDDR5 gives you 192 CUDA cores at ~0.8-0.95 GHz and ~40 GB/s
memory bandwidth (PCIe 2.0 x8 to the host).

* **Generation speed** is memory-bandwidth bound once the model is on the GPU:
  `ceiling ≈ 40 GB/s ÷ (bytes of weights + KV read per token)`.
  A 1B Q4 model (~0.8 GB) has a ~50 tok/s theoretical ceiling; small-GPU efficiency is typically
  10-25 % of ceiling, so **roughly 5-12 tok/s** is the realistic band for 1B fully offloaded,
  a bit less for 1.5-2B.
* **Prompt processing (prefill)** is compute bound: the card delivers ≈0.3-0.37 FP32 TFLOPS, so
  expect tens of tok/s for 1B-class models — CPU prefill may even beat the GPU for long prompts;
  benchmark with `llama-bench -m model.gguf -p 128,512 -n 0` with and without `-ngl 0`.
* **Hybrid (3-4B)**: the GPU-resident layers offload real matmul work from your CPU, but the CPU
  still streams its own layers from system RAM each token — you get a moderate speedup over
  pure CPU, bounded by CPU and PCIe traffic.

Tuning knobs, in order of impact:

1. `-c` context size — the KV cache is the most flexible VRAM consumer (f16 KV ≈ 15-30 KB/token
   for 1-4B GQA models).
2. `-ngl` — push layers until you are ~150 MB below full VRAM (the CUDA allocator needs slack).
3. `-ub` physical batch — larger = faster prefill, but activation buffers grow with it.
4. `-t` CPU threads — with hybrid offload give the CPU side your physical core count minus one.
5. KV cache quantization: `--kv int8` (K = q8_0) is safe VRAM relief on Kepler — K-side
   quantization needs no FlashAttention. A quantized **V** cache requires FA, is unavailable in
   Kepler builds, and errors without FA — do not pass `-ctv` by hand on this card.
6. If you OOM at load: lower `-c` first, then `-ngl`. `--fit` only shrinks contexts you never set
   explicitly (`-c 0`), so explicit preset values are kept — by design, so results are predictable.

## CI

`.github/workflows/kepler-cuda.yml` builds the Kepler configuration on every change touching
`ggml-cuda`, inside the official `nvidia/cuda:11.4.2-devel-ubuntu20.04` container (GCC 9 host,
CMake via pip). It asserts the configuration really produced `sm_35`, links `llama-app` and runs
the cuda13to11 translator self-test (its translated corpus must also compile for sm_35).
No GPU is needed for this job — it is a compile/link smoke test. Runtime behavior on your
GT 710 is the thing GitHub runners cannot verify, so run the smoke test above after your first build.

## Frequently asked questions

* **Can I use CUDA 12.x with Kepler?** No — Kepler code generation was physically removed from
  CUDA 12.0. Build with CUDA 11.4-11.8. Both the toolkit and the 470 driver are frozen, which is
  fine for an inference-only homelab box.
* **Does int4 really work on Kepler?** Yes: decode reads the packed weights directly (MMVQ
  kernels with software dp4a), and prefill GEMMs dequantize to f16 for cuBLAS because the fused
  MMQ engine needs CC 6.1 hardware. Every GGUF quant type loads and runs. "Kepler forks with
  int4" were always using these same paths — current `main` + this patch series gives you the
  identical capability while staying on upstream.
* **FlashAttention?** The stock FA kernels compile for sm_35 in current main, but their numerical
  behavior on Kepler is untested, so the stock Kepler build ships with them disabled and
  `--kepler-preset` pins `-fa off`. The classic attention path is what you get — it is reliable
  and, at GT 710 speeds, not the bottleneck. Two exceptions: a `GGML_CUDA_KEPLER_KV_STREAM`
  build provides the *Kepler-native* streaming FA kernels (patch 0005, selected on sm_35 for
  the shapes they implement), and forcing `-fa on` in a stock Kepler build pushes the
  attention op to the CPU — almost never what you want.
* **KV cache quantization?** K-side: yes — `--kv int8` (recommended) or `--kv int4`, no FA
  needed, ~23% / ~36% less KV memory, with the TurboQuant randomized rotation applied
  automatically. V-side: needs attention that accepts a quantized V — on Kepler that is
  `--host-kv` on a `GGML_CUDA_KEPLER_KV_STREAM` build (the streaming kernels answer the FA
  probe); without it llama.cpp errors out, by design. The script handles this for you.
* **Can I use the TurboQuant KV cache (`turbo3`/`turbo4`)?** The 2.5-3.5-bit VQ codebook types
  only exist in TheTom's fork ([llama-cpp-turboquant], [discussion #20969]) and vLLM's merged
  backend. This repo ships the paper's *randomized rotation* (patch 0004, `--kv-rot`), which
  improves every stock quantized cache type; watch the discussion thread for the codebook
  types landing upstream.
* **Do Unsloth Dynamic (UD-*) GGUFs need a fork or newer llama.cpp?** No — they are standard
  GGUFs with per-layer type mixes. Any current llama.cpp runs them, including this Kepler build.
  Unsloth's docs list the full UD lineup ([unsloth docs]).
* **Can a custom driver give me CUDA 13 on Kepler?** No — see "Custom drivers" above. nvdriver
  (clean-room Rust, impressive) starts at Maxwell; NVIDIA's open kernel modules at Turing;
  nouveau has no CUDA. PTX JIT is forward-only, so sm_35 needs nvcc ≤ 11.8 — which is why this
  repo includes `cuda13to11.py` to bring CUDA 12/13 *source* down instead.
* **Which quant for a 4B model on 2 GB?** `UD-Q3_K_XL` or `Q3_K_M`-class in `hybrid` mode; if
  you want more layers on the GPU, `UD-Q2_K_XL`. For 3B, `UD-Q4_K_XL` hybrid ≈ `Q4_K_M`.
* **TQ1_0/TQ2_0 for my Qwen/Llama model?** No — ternary formats are only for ternary-trained
  models (TriLM, BitNet b1.58). For ordinary checkpoints use i-quants (IQ1/IQ2) at that size.
* **K40/K80?** `GGML_CUDA_KEPLER_ARCHS=35;37` for native sm_37 SASS. A K80 exposes two GPUs —
  restrict with `CUDA_VISIBLE_DEVICES` and let llama.cpp pipeline layers across both.
* **GT 710 with DDR3?** The DDR3 variants have ~14 GB/s bandwidth — everything works, but expect
  roughly a third of the GDDR5 speeds.
* **My card shows CC 2.1 (GF119).** That GT 710 is Fermi, not Kepler. Fermi has been unsupported
  since CUDA 9 — no CUDA build of current llama.cpp can target it.
* **Why does the build emit deprecation warnings for `compute_35`?** CUDA 11.x compiles Kepler
  targets but warns that a future release will drop them. Harmless.
* **The build wants to download a webui tarball from HuggingFace.** Current `main` fetches the
  prebuilt chat-UI assets once during the build. On an offline box this fails gracefully
  ("building without an embedded UI") and `llama-app` still builds; if you want the chat UI,
  download the `dist.tar.gz` from a llama.cpp release and extract it to `ui/apps/chat/dist/`.
* **`nvidia-smi` shows 2.0 GB but the build says "no CUDA device"?** Check the driver is 470.xx and
  that `nvidia-smi --query-gpu=compute_cap --format=csv` prints 3.5/3.7. A GT 710 in a headless
  homelab sometimes needs `nvidia-smi --query-gpu=pci.bus_id --format=csv` + a reboot after the
  legacy driver install to register for compute.

## Related work

* [issue #18743] — "Successful Build Crash on Execution Kepler (35)" — the
  runtime `no kernel image` failure this patch makes impossible to hit by accident.
* [issue #25007] — quantized V cache requires FlashAttention.
* [discussion #20969] — TurboQuant KV cache: all-in-one thread, prototype
  forks and benchmarks.
* [PR #8151] — TQ1_0/TQ2_0 ternary packing for TriLMs and BitNet b1.58.
* [issue #29058] — context on the new Q1_0 (type 41) / Q2_0 (type 42) formats.
* [unsloth docs] and the [unsloth collection] — UD quant lineup.
* [TurboQuant paper (arXiv 2504.19874)], [The Kaitchup] and [Morph] — Google TurboQuant research
  context; [vito974 docker guide] for TheTom's fork (`turbo2/3/4` cache types).
* [minimax blog], [MiniMax-AI/MFlashKV] and [MFlashKV paper (arXiv 2612.09588)] — the open-source
  accelerator-driven NVMe KV engine this repo's `--host-kv` streaming kernels are modeled after.
* [nvdriver], [NVIDIA open-gpu-kernel-modules] and [nouveau] — the custom-driver projects
  checked for the "can a driver give Kepler CUDA 13?" question (answer: no; see the section above).
* [Google TurboQuant blog] — "TurboQuant: Redefining AI Efficiency with Extreme Compression",
  the authors' summary of the method.
* [babal35/llamacpp-kepler] — a community fork that restored Kepler for Tesla K80-class parts,
  useful cross-check for K80-level throughput expectations (independent work; this repository is
  based on upstream `main` only).

## License

MIT, same as llama.cpp.

[issue #18743]: https://github.com/ggml-org/llama.cpp/issues/18743
[issue #25007]: https://github.com/ggml-org/llama.cpp/issues/25007
[discussion #20969]: https://github.com/ggml-org/llama.cpp/discussions/20969
[PR #8151]: https://github.com/ggml-org/llama.cpp/pull/8151
[issue #29058]: https://github.com/ggml-org/llama.cpp/issues/29058
[r_bonsai]: https://www.reddit.com/r/LocalLLaMA/comments/1uqur7o/ternary_bonsai_158bit_models_ggml_add_q2_0/
[r/LocalLLaMA]: https://www.reddit.com/r/LocalLLaMA/comments/1t1t4nw/kv_cache_quantization_ignorance_or_malice/
[unsloth docs]: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
[unsloth collection]: https://huggingface.co/collections/unsloth/unsloth-dynamic-20-quants
[arXiv 2504.19874]: https://arxiv.org/abs/2504.19874
[kaitchup]: https://kaitchup.substack.com/p/turboquant-finally-fast-and-widely
[morphllm]: https://www.morphllm.com/turboquant
[vito974 docker guide]: https://hub.docker.com/r/vito974/llama-cpp-turboquant
[llama-cpp-turboquant]: https://github.com/TheTom/llama-cpp-turboquant
[AI Atlas on -fa]: https://ai.ozdemir.be/terms/flash-attention
[minimax blog]: https://www.minimax.io/blog/mflashkv-open
[MiniMax-AI/MFlashKV]: https://github.com/MiniMax-AI/MFlashKV
[MFlashKV paper (arXiv 2612.09588)]: https://arxiv.org/abs/2612.09588
[nvdriver]: https://github.com/nvdriver/nvdriver
[NVIDIA open-gpu-kernel-modules]: https://github.com/NVIDIA/open-gpu-kernel-modules
[nouveau]: https://nouveau.freedesktop.org
[Google TurboQuant blog]: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression
[StorageReview]: https://www.storagereview.com/news/minimax-mflashkv-open-source-kv-cache-nvme-ssd
[Tom's Hardware]: https://www.tomshardware.com/tech-industry/artificial-intelligence/chinese-ai-lab-open-sources-method-to-offload-ai-memory-bottleneck-from-hbm-to-ssds-minimaxs-mflashkv-allows-company-to-retain-performance-similar-to-hbm-at-176x-lower-cost
[TechRadar]: https://www.techradar.com/pro/ssd-backed-kv-matched-all-hbm-chinas-minimax-open-sources-the-flash-engine-behind-its-2-74-trillion-parameter-m4-but-the-speed-match-comes-with-an-hbm-caveat-in-tow
[llama-swap]: https://github.com/mostlygeek/llama-swap
[babal35/llamacpp-kepler]: https://github.com/babal35/llamacpp-kepler
[Morph]: https://www.morphllm.com/turboquant
[TurboQuant paper (arXiv 2504.19874)]: https://arxiv.org/abs/2504.19874
[The Kaitchup]: https://kaitchup.substack.com/p/turboquant-finally-fast-and-widely
