# Dynamic MLX-QUANT Engine (`libcoli_mlx_quant`) for Colibri

This fork (`8b-is/colibri`) adds an opt-in, runtime-loaded (`dlopen`/`dlsym`) **MLX-QUANT** engine and compute kernel plugin (`libcoli_mlx_quant.dylib` on macOS, `libcoli_mlx_quant.so` on Linux, `coli_mlx_quant.dll` on Windows) built in Rust (`#![no_std]` core + multi-arch inline assembly + Apple Metal / CUDA bridges) while keeping Colibri's default pure-C build completely free of Rust or GPU SDK dependencies.

## Architecture

- **`mlx-quant-engine/`** (isolated Cargo workspace compiling to `cdylib`):
  - Wraps `mlx-quant-core` (`Trit`, BITCOS sparse format, H-BitLinear AbsMean Q15.16 quantizer), `mlx-quant-asm` (AArch64 NEON / `FEAT_DotProd` `sdot`, `x86_64` AVX2 & AVX-512BW+VNNI), and `mlx-quant-gpu`.
  - **`shaders/colibri_mlx_quant.metal` + `ffi/colibri_metal_resident.m`**: Vectorized 2-bit ternary GEMV (`{0,1,2} -> {-1,0,+1}`), Colibri `fmt=3` (`{0,1,2,3} -> {-2,-1,0,+1}`) GEMV, fused Gate+Up+SwiGLU, RMSNorm, residual add, RoPE+KV-cache write, and online-softmax GQA decode attention executed inside a single `MTLCommandBuffer` per token using persistent `MTLResourceStorageModeShared` buffers.
- **`c/backend_mlx_quant.h` & `c/backend_mlx_quant.c`**:
  - Versioned dynamic loader (`COLI_MLX_QUANT_ABI_VERSION = 1`), resolving `libcoli_mlx_quant` via `COLI_MLX_QUANT_LIB` or the executable directory at runtime. Fails closed to C fallback when absent.
- **`c/colibri.c` (`MLX_QUANT=1`)**:
  - Intercepts `fmt == 3` (`int2` per-row) `matmul_qt_ex` calls when `COLI_MLX_QUANT=1` is active (outside OpenMP parallel regions) and dispatches through cached resident Metal buffers or multi-threaded NEON `sdot`.
- **`c/mlx_quant_engine.c`**:
  - Standalone C host binary for integer/float parity verification (`--verify`, `--verify-fallback`), real `.safetensors` quantization & decode (`--safetensors`), and full-model `tok/s` benchmarking (`--bench-suite`).

## Environment Variables

Registered in `c/coli_env.h` (`make -C c check-env`):

| Variable | Type | Default | Description |
|---|---|---|---|
| `COLI_MLX_QUANT` | int | `0` | Enable dynamic MLX-QUANT acceleration in `colibri` (`MLX_QUANT=1` build) |
| `COLI_MLX_QUANT_DEVICE` | string | `auto` | Execution preference (`auto`, `cpu`, `metal`/`gpu`) |
| `COLI_MLX_QUANT_LIB` | path | auto | Explicit path to `libcoli_mlx_quant.dylib` / `.so` |
| `COLI_MLX_QUANT_THREADS` | int | physical cores | Worker thread count for CPU SIMD/ASM execution |

## Build & Verify

```sh
# 1. Default C build remains zero-dependency (never links Rust or libcoli_mlx_quant)
make -C c colibri

# 2. Build dynamic Rust/ASM/Metal plugin and Colibri with dynamic hook + harness
make -C c mlx-quant-lib
make -C c colibri MLX_QUANT=1
make -C c mlx_quant_engine

# 3. Run parity, fallback, safetensors checkpoint, and multi-scale tok/s benchmarks
./c/mlx_quant_engine --verify
COLI_MLX_QUANT_LIB=/nonexistent/libcoli_mlx_quant.dylib ./c/mlx_quant_engine --verify-fallback
./c/mlx_quant_engine --bench-suite
```

## Measured Performance — Apple M1 Max (64 GB Unified Memory, macOS 27.2)

Plugin build verified with `isa=aarch64-neon-dotprod`, `threads=8`, `gpu=1(Apple M1 Max)`:

### Kernel Parity (`--verify`)

- 1.58-bit ternary GEMV (`i8 -> i32`) across `64x64`, `131x259`, `256x256`, `512x1024`, `2048x2048`: **`err = 0`** across scalar C reference, CPU NEON `sdot`, and resident Metal GPU (`9.46 us` to `47.75 us` GPU kernel time).
- BITCOS sparse ternary (`256x512`, `1.507 bpw`): **`err = 0`** across CPU (`bitcos_gemv`) and Metal GPU (`10.75 us`).
- Colibri `fmt=3` drop-in (`512x1024`): relative diff vs native C `matmul_i2` = `0.00452` (CPU `sdot` with INT8 activations) and `0.0000290` (Metal `f32`).
- H-BitLinear `hadamard_wht_16` NEON involution (`1024` elements): **`err = 0`**.

### Isolated `S=1` Matrix GEMV Microbenchmark (2-bit Weights)

| Matrix Shape (`O x I`) | 2-bit Size | Colibri C `matmul_i2` (OMP) | Dynamic MLX-QUANT NEON `sdot` | Dynamic MLX-QUANT Metal GPU (wall / kernel) |
|---|---:|---:|---:|---:|
| `2048 x 2048` | `1.00 MB` | `815.7 us` (`1.3 GB/s`) | `412.3 us` (`2.5 GB/s`) | `1350.1 us` / `84.5 us` (`12.4 GB/s`) |
| `6144 x 2048` | `3.00 MB` | `2773.8 us` (`1.1 GB/s`) | `1805.0 us` (`1.7 GB/s`) | `1645.9 us` / `108.1 us` (`29.1 GB/s`) |
| `11008 x 4096` | `10.75 MB` | `9155.9 us` (`1.2 GB/s`) | `3654.9 us` (`3.1 GB/s`) | `1459.2 us` / `201.9 us` (`55.8 GB/s`) |
| `32000 x 4096` | `31.25 MB` | `20089.4 us` (`1.6 GB/s`) | `6150.1 us` (`5.3 GB/s`) | `3022.5 us` / `497.5 us` (`65.9 GB/s`) |

*(Isolated single-op GPU calls pay per-invocation command buffer wait latency; full-model decode amortizes launch overhead into a single `MTLCommandBuffer` per token below.)*

### Full End-to-End Transformer Decode (`S=1`, KV Cache, RoPE, GQA, SwiGLU, LM Head)

| Model Config | Linear Params | 2-bit Weight Footprint | Colibri C `matmul_i2` | Dynamic MLX-QUANT CPU `sdot` | Dynamic MLX-QUANT Metal GPU (1-CB) |
|---|---:|---:|---:|---:|---:|
| Real `eightb-nostd-rust-coder-ternary` (`model.safetensors`, `L=8, D=512, F=1024, H=8, V=256`) | `0.02B` | `5.03 MB` | `65.62 tok/s` (`15.24 ms`) | `53.22`–`99.35 tok/s` (`10.07`–`18.79 ms`) | `127.66`–`263.26 tok/s` (`3.80`–`7.83 ms`, up to `4.12x` vs C) |
| `1.5B-ternary` (`L=24, D=2048, F=5632, H=16, KV=4, V=32000`) | `1.15B` | `273.6 MB` | `3.46 tok/s` (`288.94 ms`) | `7.26 tok/s` (`137.83 ms`, `2.10x`) | **`64.91 tok/s`** (`15.41 ms`, **`18.75x`** vs C, `18.6 GB/s`) |
| `3B-active-MoE` (`L=40, D=2048, F=6144, H=16, KV=4, V=32000`) | `1.99B` | `475.6 MB` | `1.84 tok/s` (`542.75 ms`) | `4.28 tok/s` (`233.75 ms`, `2.32x`) | **`43.31 tok/s`** (`23.09 ms`, **`23.51x`** vs C, `21.6 GB/s`) |
| `7B-ternary` (`L=32, D=4096, F=11008, H=32, KV=8, V=32000`) | `5.80B` | `1383.2 MB` | `1.42 tok/s` (`706.00 ms`) | `3.18 tok/s` (`314.05 ms`, `2.25x`) | **`35.00 tok/s`** (`28.58 ms`, **`24.71x`** vs C, `50.8 GB/s`) |

For comparison on the same Apple M1 Max host, Colibri's native `qwen36` Metal graph running a disk-streamed `21.71 GB` Q4_K_M GGUF (`qwen3.6-35b-a3b-coding-mtp`, 40 layers, 256 experts top-8, 69.5% expert cache hit rate, 4.13 GB peak RSS) measured `2.80 tok/s` (`22.9s` for 64 tokens).
