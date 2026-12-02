// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: MIT

#ifndef COMPATIBLE_WRAPPER_H
#define COMPATIBLE_WRAPPER_H

/*
 * compatible_wrapper.h — sailify compat layer for the msa_for_sail PPU build
 *
 * Force-included by jit.py into every hgcc translation unit.  Trimmed to
 * exactly what the converted sources consume:
 *   * <stdio.h>/<hggc.h> — pow_2.hpp and fmha_fusion.hpp call printf
 *     without including <cstdio>, and every TU uses hggcError_t /
 *     hggcStream_t from <hggc.h>.
 *   * COMPATIBLE_VERSION / __COMPATIBLECC_VER_* — SAIL toolchain version
 *     gates in vec_dtypes.cuh, cutlass_utils.cuh and tvm_ffi_utils.h.
 *   * COMPATIBLE_ARCH — device architecture mirror, mapped from __HGGC_ARCH__.
 * The rest of what sailify generates (PPU SDK library headers, version
 * macros, GetVersion/GetProperty stubs, SDK fixups) served only the
 * unsupported-API stub layer and was removed with it.
 */

#include <stdio.h>
#include <hggc.h>

/* SAIL 13.0.0 toolchain version equivalents (sailify version config). */
#define COMPATIBLE_VERSION 13000

#define __COMPATIBLECC_VER_MAJOR__  13
#define __COMPATIBLECC_VER_MINOR__  0
#define __COMPATIBLECC_VER_BUILD__  0

/* COMPATIBLE_ARCH exposes the device architecture: device-only.
 * Do NOT use __HGGCCC__ here — it's defined for all -x cu code. */
#if defined(__HGGC_ARCH__)
  #ifndef COMPATIBLE_ARCH
    #if __HGGC_ARCH__ == 100
      #define COMPATIBLE_ARCH 800
    #elif __HGGC_ARCH__ == 150
      #define COMPATIBLE_ARCH 890
    #else
      #define COMPATIBLE_ARCH __HGGC_ARCH__
    #endif
  #endif
#endif

/* PPU SDK 2.2 / 2.3 interface selection. Absent or incomplete compiler version
 * macros fall back to the 2.2 (old) names, matching this repo's historical
 * behavior under non-HGCC preprocessing. Unrelated to __COMPATIBLECC_VER_*
 * above, which mirrors the SAIL toolchain version. */
#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define MSA_PPU_HAS_SDK_23_API 1
#else
#define MSA_PPU_HAS_SDK_23_API 0
#endif

/* Variadic so braced initializers like {x, y} survive macro argument splitting. */
#if MSA_PPU_HAS_SDK_23_API
#define MSA_BF1622FLOAT2(...)      __hg_bfloat1622float2(__VA_ARGS__)
#define MSA_FLOAT2BF16_RN(...)     __hg_float2bfloat16_rn(__VA_ARGS__)
#define MSA_FLOAT2BF162_RN(...)    __hg_float2bfloat162_rn(__VA_ARGS__)
#define MSA_FLOAT22BF162_RN(...)   __hg_float22bfloat162_rn(__VA_ARGS__)
#define MSA_MAKE_BF162(...)        __hg_make_bfloat162(__VA_ARGS__)
#define MSA_BF16_AS_USHORT(...)    __hg_bfloat16_as_ushort(__VA_ARGS__)
#define MSA_USHORT_AS_BF16(...)    __hg_ushort_as_bfloat16(__VA_ARGS__)
#else
#define MSA_BF1622FLOAT2(...)      __bfloat1622float2(__VA_ARGS__)
#define MSA_FLOAT2BF16_RN(...)     __float2bfloat16_rn(__VA_ARGS__)
#define MSA_FLOAT2BF162_RN(...)    __float2bfloat162_rn(__VA_ARGS__)
#define MSA_FLOAT22BF162_RN(...)   __float22bfloat162_rn(__VA_ARGS__)
#define MSA_MAKE_BF162(...)        make_bfloat162(__VA_ARGS__)
#define MSA_BF16_AS_USHORT(...)    __bfloat16_as_ushort(__VA_ARGS__)
#define MSA_USHORT_AS_BF16(...)    __ushort_as_bfloat16(__VA_ARGS__)
#endif

#endif /* COMPATIBLE_WRAPPER_H */
