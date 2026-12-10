// SPDX-FileCopyrightText: Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Older SDKs use the unprefixed intrinsics. Absent compiler version macros
// retain the historical SDK 2.2 behavior.
#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define MSA_PPU_HAS_SDK_23_API 1
#else
#define MSA_PPU_HAS_SDK_23_API 0
#endif

// Variadic arguments also accept braced initializers such as {x, y}.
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
