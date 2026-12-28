# MSA CHANGELOG

## [0.1.1+v0.1.3] - 2026-12

### Bug Fixes

- Updated the actlize submodule to v1.0.0 to select the correct BF16
  broadcast builtin for PPU SDK 2.2 and 2.3.

### Packaging

- Wheels built from this tag use version `0.1.1+v0.1.3.ppu<sdk>`.

## [0.1.1+v0.1.2] - 2026-12

### Features

- Sparse prefill accepts non-contiguous flat and paged K/V views, including
  `kv.split(head_dim, dim=-1)`, when the head dim is dense and the page,
  token, and head strides are positive, fit in int32, and are 16B-aligned.
- JIT builds select PPU SDK 2.2 or 2.3 BF16 intrinsics and CUB interfaces
  (`__hg_`-prefixed builtins and the `sail::cub` namespace) from the SDK
  version.

### Bug Fixes

- Synchronize the plan kernel before restoring the nosplit plan so every warp
  has finished reading `split_cost` before `sm_cost` is reset, removing a
  race in the split/nosplit decision.
- Force-include the SDK-versioned BF16 intrinsics header on both JIT compile
  paths so bf16 builds work against SDK 2.3.

### Packaging

- Wheels built from this tag use version `0.1.1+v0.1.2.ppu<sdk>`; builds after
  it use `0.1.1.dev<distance>+v0.1.2.ppu<sdk>.<sha>`.
- Building a wheel requires the `0.1.1+v0.1.2` git tag and `hgcc` on `PATH`
  (or `PPU_SDK` set).
- The JIT cache does not hash `csrc/.ppu_compat/compatible_wrapper.h`,
  `plan.cuh`, or `sparse_topk_select.cuh`; run
  `scripts/clear_fmha_cache.sh --all` after upgrading a warm cache.

## [0.1.1+v0.1.1] - 2026-12

### Features

- Added a CSR-based sparse FMHA prefill backend on PPU, including q2k-to-k2q
  CSR construction, schedule preparation, split forward kernels, and an
  online-softmax combine kernel.
- Added flat and paged KV support, stream-aware and graph-safe planning, and
  device-side scheduler metadata recomputation for graph replay. NHD is the
  default paged KV layout, and non-contiguous Q is supported when its head_dim
  axis is dense and its strides are positive and 16-byte aligned.
- Added bf16 support on PPU0010 and bf16/fp8 variants on PPU0015. The CSR
  prefill path supports head_dim 128, KV block size 128, and top-k values of
  4, 8, 16, and 32.
- Added content-hash JIT caching, parallel kernel-variant prewarming, a
  compile-only CLI, and `scripts/clear_fmha_cache.sh` for clearing legacy and
  transitive-header caches.

### Bug Fixes

- Use 64-bit page strides in AIU paged K/V loads to prevent 32-bit overflow
  when calculating page addresses.

### CI

- Added a temporary wheel upload workflow and a nightly wheel build workflow.

### Packaging

- Wheels built from this tag use version `0.1.1+v0.1.1.ppu<sdk>`.

## [0.1.1+v0.1.0] - 2026-11

Alpha release of MSA (MiniMax Sparse Attention), the `msa_for_sail` package for
PPU (HGGC). Provides dense FlashAttention and sparse top-k attention through
a single JIT-compiled `csrc` stack.

### Features

- Dense attention: prefill and decode, contiguous and paged KV cache, in fp8
  and bf16.
- Sparse attention: proxy pass with per-block max score, `sparse_topk_select`
  indexer producing top-k KV block indexes, and sparse prefill/decode over
  `kv_block_indexes`.
- Public API: `fmha_sail_plan`, `fmha_sail`, `sparse_topk_select`, plus
  `allocate_graph_workspace`; also registered as `minfer.ops.*` TVM FFI globals.
- Kernels JIT-compiled at first import from `csrc` Jinja templates with
  `hgcc` + `ninja`; ACTLIZE submodule pinned to v1.0.0 (`664f5c19`).
- Benchmark suite covering dense/paged/sparse prefill and decode in fp8 and
  bf16 (`benchmarks/bench_sparse_attention_ops.py`).

### Compatibility

- Python ≥ 3.10; Linux x86_64; PPU SDK with `hgcc` on `PATH` (or `PPU_SDK`).
- FP8 sparse requires PPU0015 (890 / M890); not supported on PPU0010 (810E).

### Packaging

- Package version is composed at build time from the release tag and the PPU SDK:
  `0.1.1+v0.1.0.ppu<sdk>` on this tag, and
  `0.1.1.dev<distance>+v0.1.0.ppu<sdk>.<sha>` after it.
- Building a wheel requires the `0.1.1+v0.1.0` git tag and `hgcc` on `PATH`
  (or `PPU_SDK` set).
