#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 FACT Lab
#
# Bit-exact OCP MX v1.0 & IEEE-754 binary32 RNE golden model and test vector
# generator for LaneMxDot.sv.
#
# Uses Python's exact rational arithmetic (`fractions.Fraction`) as an
# independent mathematical oracle (zero bit-twiddling shortcuts) to verify
# Kulisch reduction, aligned BF16/FP16 reduction, unbounded scaling, tininess
# after rounding, FP32 RNE accumulation, and RISC-V exception flags.

import argparse
import os
import random
import struct
from fractions import Fraction
from typing import List, Optional, Tuple

FP32_QNAN = 0x7FC00000
FP32_POS_INF = 0x7F800000
FP32_NEG_INF = 0xFF800000
FP32_POS_ZERO = 0x00000000
FP32_NEG_ZERO = 0x80000000

FLAG_NV = 1 << 4
FLAG_DZ = 1 << 3
FLAG_OF = 1 << 2
FLAG_UF = 1 << 1
FLAG_NX = 1 << 0


# ---------------------------------------------------------------------------
# Element decoders -> tuple(kind, sign, val_or_snan)
#   kind in {"finite", "inf", "nan"}
#   For "finite": (kind, sign:int, val:Fraction)  (val == 0 for zero)
#   For "inf":    (kind, sign:int, None)
#   For "nan":    (kind, 0, is_snan:bool)
# ---------------------------------------------------------------------------

def decode_e4m3(b: int):
    s = (b >> 7) & 1
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0xF and m == 0x7:
        return ("nan", 0, False)  # OCP MX v1.0 E4M3 single NaN is quiet
    if e == 0 and m == 0:
        return ("finite", s, Fraction(0))
    if e == 0:
        mag = Fraction(m, 512)  # m * 2^-9
    else:
        mag = Fraction(8 + m, 8) * (Fraction(2) ** (e - 7))
    return ("finite", s, -mag if s else mag)


def decode_e5m2(b: int):
    s = (b >> 7) & 1
    e = (b >> 2) & 0x1F
    m = b & 0x3
    if e == 0x1F:
        if m == 0:
            return ("inf", s, None)
        is_snan = ((m >> 1) & 1) == 0
        return ("nan", 0, is_snan)
    if e == 0 and m == 0:
        return ("finite", s, Fraction(0))
    if e == 0:
        mag = Fraction(m, 65536)  # m * 2^-16
    else:
        mag = Fraction(4 + m, 4) * (Fraction(2) ** (e - 15))
    return ("finite", s, -mag if s else mag)


E2M1_TABLE = [
    Fraction(0),
    Fraction(1, 2),
    Fraction(1),
    Fraction(3, 2),
    Fraction(2),
    Fraction(3),
    Fraction(4),
    Fraction(6),
]


def decode_e2m1(n: int):
    s = (n >> 3) & 1
    mag = E2M1_TABLE[n & 0x7]
    return ("finite", s, -mag if s else mag)


def decode_bf16(h: int):
    s = (h >> 15) & 1
    e = (h >> 7) & 0xFF
    m = h & 0x7F
    if e == 0xFF:
        if m == 0:
            return ("inf", s, None)
        is_snan = ((m >> 6) & 1) == 0
        return ("nan", 0, is_snan)
    if e == 0 and m == 0:
        return ("finite", s, Fraction(0))
    if e == 0:
        mag = Fraction(m, 128) * (Fraction(2) ** -126)
    else:
        mag = Fraction(128 + m, 128) * (Fraction(2) ** (e - 127))
    return ("finite", s, -mag if s else mag)


def decode_fp16(h: int):
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0x1F:
        if m == 0:
            return ("inf", s, None)
        is_snan = ((m >> 9) & 1) == 0
        return ("nan", 0, is_snan)
    if e == 0 and m == 0:
        return ("finite", s, Fraction(0))
    if e == 0:
        mag = Fraction(m, 1024) * (Fraction(2) ** -14)
    else:
        mag = Fraction(1024 + m, 1024) * (Fraction(2) ** (e - 15))
    return ("finite", s, -mag if s else mag)


def decode_fp32(u: int):
    s = (u >> 31) & 1
    e = (u >> 23) & 0xFF
    m = u & 0x7FFFFF
    if e == 0xFF:
        if m == 0:
            return ("inf", s, None)
        is_snan = ((m >> 22) & 1) == 0
        return ("nan", 0, is_snan)
    if e == 0 and m == 0:
        return ("finite", s, Fraction(0))
    if e == 0:
        mag = Fraction(m, 1 << 23) * (Fraction(2) ** -126)
    else:
        mag = Fraction((1 << 23) + m, 1 << 23) * (Fraction(2) ** (e - 127))
    return ("finite", s, -mag if s else mag)


# ---------------------------------------------------------------------------
# Exact IEEE-754 binary32 RNE rounding from exact positive rational `mag > 0`
# with IEEE-754-2008 / RISC-V tininess AFTER rounding.
# ---------------------------------------------------------------------------

def rne_round_int(num: int, den: int) -> Tuple[int, bool]:
    """Round exact positive rational num/den to nearest integer, ties to even."""
    q, r = divmod(num, den)
    if r == 0:
        return q, False
    twice_r = r * 2
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        return q + 1, True
    return q, True


def floor_log2_fraction(x: Fraction) -> int:
    """Return integer e such that 2^e <= x < 2^(e+1), for exact Fraction x > 0."""
    n = x.numerator
    d = x.denominator
    e = n.bit_length() - d.bit_length()
    # Adjust by +/-1 using exact integer comparison.
    if e >= 0:
        if n < (d << e):
            e -= 1
        elif n >= (d << (e + 1)):
            e += 1
    else:
        if (n << (-e)) < d:
            e -= 1
        elif (n << (-e - 1)) >= d:
            e += 1
    return e


def fraction_to_fp32_rne(val: Fraction, zero_sign: int = 0) -> Tuple[int, int]:
    """Convert exact Fraction to (fp32_bits, fflags) using IEEE-754 RNE
    with RISC-V tininess after rounding."""
    if val == 0:
        return (FP32_NEG_ZERO if zero_sign else FP32_POS_ZERO), 0

    sign = 1 if val < 0 else 0
    mag = -val if sign else val
    e = floor_log2_fraction(mag)

    # First check unbounded-exponent 24-bit RNE rounding (for normal/overflow
    # AND for exact IEEE-754 tininess-after-rounding detection!).
    # Scale so integer part is in [2^23, 2^24): val_scaled = mag * 2^(23 - e).
    shift = 23 - e
    if shift >= 0:
        s_num = mag.numerator << shift
        s_den = mag.denominator
    else:
        s_num = mag.numerator
        s_den = mag.denominator << (-shift)
    sig_unb, inexact_unb = rne_round_int(s_num, s_den)
    e_unb = e
    if sig_unb == (1 << 24):
        sig_unb >>= 1
        e_unb += 1

    # Overflow?
    if e_unb > 127:
        return ((sign << 31) | 0x7F800000), (FLAG_OF | FLAG_NX)

    # Normal (non-tiny)?
    if e >= -126:
        biased = e_unb + 127
        mant = sig_unb & 0x7FFFFF
        flags = FLAG_NX if inexact_unb else 0
        return ((sign << 31) | (biased << 23) | mant), flags

    # Subnormal / underflow path (e < -126).
    # Exact IEEE-754 tininess AFTER rounding: tiny iff unbounded 24-bit RNE
    # result has magnitude strictly < 2^(-126), i.e., e_unb < -126.
    tiny_after_rnd = (e_unb < -126)

    # Scale to units of 2^(-149) (subnormal ULP).
    sub_num = mag.numerator << 149
    sub_den = mag.denominator
    sub_q, sub_inexact = rne_round_int(sub_num, sub_den)

    flags = 0
    if sub_inexact:
        flags |= FLAG_NX
        if tiny_after_rnd:
            flags |= FLAG_UF

    if sub_q >= (1 << 23):
        # Rounded up to smallest normal 2^(-126).
        return ((sign << 31) | (1 << 23)), flags
    else:
        return ((sign << 31) | sub_q), flags


def fp32_add_rne_golden(a_bits: int, b_bits: int) -> Tuple[int, int]:
    """Independent exact IEEE-754 binary32 RNE adder."""
    ak, asgn, av = decode_fp32(a_bits)
    bk, bsgn, bv = decode_fp32(b_bits)

    if ak == "nan" or bk == "nan":
        nv = (ak == "nan" and av) or (bk == "nan" and bv)
        return FP32_QNAN, (FLAG_NV if nv else 0)

    if ak == "inf" or bk == "inf":
        if ak == "inf" and bk == "inf" and asgn != bsgn:
            return FP32_QNAN, FLAG_NV
        s = asgn if ak == "inf" else bsgn
        return (FP32_NEG_INF if s else FP32_POS_INF), 0

    # Both finite.
    if av == 0 and bv == 0:
        s = asgn & bsgn
        return (FP32_NEG_ZERO if s else FP32_POS_ZERO), 0
    if av == 0:
        return b_bits, 0
    if bv == 0:
        return a_bits, 0

    total = av + bv
    if total == 0:
        return FP32_POS_ZERO, 0  # Exact cancellation in RNE -> +0.0
    return fraction_to_fp32_rne(total, zero_sign=0)


# ---------------------------------------------------------------------------
# Full LaneMxDot golden model
# ---------------------------------------------------------------------------

def mxdot_golden(
    src0: int,
    src1: int,
    src2: int,
    efma_scale: int,
    exec_mask: int,
) -> Tuple[int, int]:
    scale_a = efma_scale & 0xFF
    scale_b = (efma_scale >> 8) & 0xFF
    fmt_mode = (efma_scale >> 16) & 0xF
    zero_acc = (efma_scale >> 20) & 1
    mask0 = exec_mask & 1

    if fmt_mode > 6:
        flags = FLAG_NV if mask0 else 0
        return FP32_QNAN, flags

    # Decode elements per mode.
    lanes_a = []
    lanes_b = []
    if fmt_mode in (0, 1, 2, 3):
        dec_a = decode_e5m2 if (fmt_mode in (2, 3)) else decode_e4m3
        dec_b = decode_e5m2 if (fmt_mode in (1, 3)) else decode_e4m3
        for i in range(4):
            lanes_a.append(dec_a((src0 >> (8 * i)) & 0xFF))
            lanes_b.append(dec_b((src1 >> (8 * i)) & 0xFF))
    elif fmt_mode == 4:
        for i in range(8):
            lanes_a.append(decode_e2m1((src0 >> (4 * i)) & 0xF))
            lanes_b.append(decode_e2m1((src1 >> (4 * i)) & 0xF))
    elif fmt_mode == 5:
        for i in range(2):
            lanes_a.append(decode_bf16((src0 >> (16 * i)) & 0xFFFF))
            lanes_b.append(decode_bf16((src1 >> (16 * i)) & 0xFFFF))
    elif fmt_mode == 6:
        for i in range(2):
            lanes_a.append(decode_fp16((src0 >> (16 * i)) & 0xFFFF))
            lanes_b.append(decode_fp16((src1 >> (16 * i)) & 0xFFFF))

    # Lane products & exact reduction.
    any_nan = False
    any_nv = False
    any_pinf = False
    any_ninf = False
    all_neg_zero = True
    exact_sum = Fraction(0)

    for (ak, asgn, av), (bk, bsgn, bv) in zip(lanes_a, lanes_b):
        psgn = asgn ^ bsgn
        if ak == "nan" or bk == "nan":
            any_nan = True
            if (ak == "nan" and av) or (bk == "nan" and bv):
                any_nv = True
            all_neg_zero = False
        elif ak == "inf" or bk == "inf":
            a_zero = (ak == "finite" and av == 0)
            b_zero = (bk == "finite" and bv == 0)
            if a_zero or b_zero:
                any_nan = True
                any_nv = True
            elif psgn:
                any_ninf = True
            else:
                any_pinf = True
            all_neg_zero = False
        else:
            prod = av * bv
            exact_sum += prod
            if not (prod == 0 and psgn == 1):
                all_neg_zero = False

    if any_pinf and any_ninf:
        any_nan = True
        any_nv = True

    scale_nan = (scale_a == 0xFF) or (scale_b == 0xFF)

    # Step 1: scaled_dot_fp32
    if any_nan or scale_nan:
        scaled_dot = FP32_QNAN
        scaled_flags = FLAG_NV if any_nv else 0
    elif any_pinf or any_ninf:
        scaled_dot = FP32_NEG_INF if any_ninf else FP32_POS_INF
        scaled_flags = 0
    else:
        scale_exp = scale_a + scale_b - 254
        if exact_sum == 0:
            scaled_dot = FP32_NEG_ZERO if all_neg_zero else FP32_POS_ZERO
            scaled_flags = 0
        else:
            scaled_val = exact_sum * (Fraction(2) ** scale_exp)
            scaled_dot, scaled_flags = fraction_to_fp32_rne(scaled_val, zero_sign=0)

    # Step 2: accumulate with vd if zero_acc == 0
    if zero_acc:
        final_data = scaled_dot
        final_flags = scaled_flags
    else:
        add_data, add_flags = fp32_add_rne_golden(src2, scaled_dot)
        final_data = add_data
        final_flags = scaled_flags | add_flags

    if mask0 == 0:
        final_flags = 0

    return final_data, final_flags


# ---------------------------------------------------------------------------
# Helpers to pack operands & build directed + random test suites
# ---------------------------------------------------------------------------

def pack_bytes(b0, b1, b2, b3):
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def pack_nibbles(ns):
    v = 0
    for i, n in enumerate(ns):
        v |= (n & 0xF) << (4 * i)
    return v


def pack_halfs(h0, h1):
    return (h0 & 0xFFFF) | ((h1 & 0xFFFF) << 16)


def pack_scale(sa, sb, mode, zero_acc=0, rsvd=0):
    return (sa & 0xFF) | ((sb & 0xFF) << 8) | ((mode & 0xF) << 16) | ((zero_acc & 1) << 20) | ((rsvd & 0x7FF) << 21)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def generate_vectors(seed: int = 20261209, rand_per_mode: int = 350) -> List[Tuple[int, int, int, int, int, int, int, int]]:
    """Return list of (tag, src0, src1, src2, efma_scale, exec_mask, exp_data, exp_flags)."""
    rng = random.Random(seed)
    cases: List[Tuple[int, int, int, int, int]] = []

    def add(s0, s1, s2, sc, em=0xF):
        cases.append((s0 & 0xFFFFFFFF, s1 & 0xFFFFFFFF, s2 & 0xFFFFFFFF, sc & 0xFFFFFFFF, em & 0xF))

    # ---- Mode 0: E4M3 x E4M3 directed corners ----
    # Basic exact: 1.0=0x38, -1.0=0xB8, 448.0=0x7E, -448.0=0xFE, subnorm min=0x01 (2^-9), qNaN=0x7F/0xFF
    add(pack_bytes(0x38, 0x38, 0x38, 0x38), pack_bytes(0x38, 0x38, 0x38, 0x38), 0, pack_scale(127, 127, 0, 1))
    add(pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), 0, pack_scale(127, 127, 0, 1))  # 4*448^2
    add(pack_bytes(0xFE, 0xFE, 0xFE, 0xFE), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), 0, pack_scale(127, 127, 0, 1))  # -4*448^2
    # Catastrophic Kulisch cancellation: 448*448 + 2^-9*2^-9 - 448*448 + 0 = 2^-18
    add(pack_bytes(0x7E, 0x01, 0xFE, 0x00), pack_bytes(0x7E, 0x01, 0x7E, 0x00), 0, pack_scale(127, 127, 0, 1))
    # Signed zeros
    add(pack_bytes(0x80, 0x80, 0x80, 0x80), pack_bytes(0x00, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 0, 1))  # all -0.0 -> -0.0
    add(pack_bytes(0x80, 0x80, 0x80, 0x00), pack_bytes(0x00, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 0, 1))  # mixed -> +0.0
    add(pack_bytes(0x38, 0xB8, 0x80, 0x80), pack_bytes(0x38, 0x38, 0x00, 0x00), 0, pack_scale(127, 127, 0, 1))  # cancel -> +0.0
    # E4M3 NaN (quiet, NV=0)
    add(pack_bytes(0x7F, 0x38, 0x00, 0x00), pack_bytes(0x38, 0x38, 0x00, 0x00), 0, pack_scale(127, 127, 0, 1))
    add(pack_bytes(0x00, 0x00, 0x00, 0x00), pack_bytes(0xFF, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 0, 1))
    # Scale NaN even when dot == 0
    add(0, 0, f32_bits(1.5), pack_scale(255, 127, 0, 1))
    add(0, 0, f32_bits(1.5), pack_scale(127, 255, 0, 0))
    # Scale extremes: overflow, exact subnormal, underflow to 0
    add(pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), 0, pack_scale(254, 254, 0, 1))
    add(pack_bytes(0x01, 0x00, 0x00, 0x00), pack_bytes(0x01, 0x00, 0x00, 0x00), 0, pack_scale(0, 127, 0, 1))  # 2^-18 * 2^-127 = 2^-145 exact subnorm
    add(pack_bytes(0x01, 0x00, 0x00, 0x00), pack_bytes(0x01, 0x00, 0x00, 0x00), 0, pack_scale(0, 0, 0, 1))  # underflow to +0.0
    add(pack_bytes(0x81, 0x00, 0x00, 0x00), pack_bytes(0x01, 0x00, 0x00, 0x00), 0, pack_scale(0, 0, 0, 1))  # underflow to -0.0

    # ---- Modes 1, 2, 3: E4M3/E5M2 mixed & E5M2 x E5M2 directed corners ----
    # E5M2: 1.0=0x3C, max=0x7B(57344), subnorm=0x01(2^-16), +Inf=0x7C, -Inf=0xFC, sNaN=0x7D/0xFD, qNaN=0x7E/0x7F/0xFE/0xFF
    # Mode 1 (A=E4M3, B=E5M2) vs Mode 2 (A=E5M2, B=E4M3) asymmetry check
    add(pack_bytes(0x7E, 0x01, 0xFE, 0x00), pack_bytes(0x7B, 0x01, 0x7B, 0x00), 0, pack_scale(127, 127, 1, 1))  # 2^-25
    add(pack_bytes(0x7B, 0x01, 0xFB, 0x00), pack_bytes(0x7E, 0x01, 0x7E, 0x00), 0, pack_scale(127, 127, 2, 1))  # 2^-25
    # 0 * Inf -> NaN + NV
    add(pack_bytes(0x00, 0x38, 0x00, 0x00), pack_bytes(0x7C, 0x3C, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    add(pack_bytes(0xFC, 0x3C, 0x00, 0x00), pack_bytes(0x80, 0x38, 0x00, 0x00), 0, pack_scale(127, 127, 2, 1))
    # +Inf + -Inf -> NaN + NV
    add(pack_bytes(0x38, 0xB8, 0x00, 0x00), pack_bytes(0x7C, 0x7C, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    # +Inf + finite -> +Inf (flags=0), -Inf + finite -> -Inf (flags=0)
    add(pack_bytes(0x38, 0x38, 0x00, 0x00), pack_bytes(0x7C, 0x3C, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    add(pack_bytes(0xB8, 0x38, 0x00, 0x00), pack_bytes(0x7C, 0x3C, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    # E5M2 sNaN (NV=1) vs qNaN (NV=0)
    add(pack_bytes(0x38, 0x00, 0x00, 0x00), pack_bytes(0x7D, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    add(pack_bytes(0x38, 0x00, 0x00, 0x00), pack_bytes(0x7E, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 1, 1))
    add(pack_bytes(0xFD, 0x00, 0x00, 0x00), pack_bytes(0x00, 0x00, 0x00, 0x00), 0, pack_scale(127, 127, 2, 1))
    # Inf * scale(NaN) -> qNaN (NV=0), 0*Inf * scale(NaN) -> qNaN (NV=1)
    add(pack_bytes(0x38, 0x00, 0x00, 0x00), pack_bytes(0x7C, 0x00, 0x00, 0x00), 0, pack_scale(255, 127, 1, 1))
    add(pack_bytes(0x00, 0x00, 0x00, 0x00), pack_bytes(0x7C, 0x00, 0x00, 0x00), 0, pack_scale(255, 127, 1, 1))
    # Mode 3: Max 67-bit Kulisch dynamic range: 57344^2 + 2^-32 - 57344^2 = 2^-32!
    add(pack_bytes(0x7B, 0x01, 0xFB, 0x00), pack_bytes(0x7B, 0x01, 0x7B, 0x00), 0, pack_scale(127, 127, 3, 1))
    # Mode 3: Max positive & negative Kulisch sum: ±4 * 57344^2 (uses bit 65!)
    add(pack_bytes(0x7B, 0x7B, 0x7B, 0x7B), pack_bytes(0x7B, 0x7B, 0x7B, 0x7B), 0, pack_scale(127, 127, 3, 1))
    add(pack_bytes(0xFB, 0xFB, 0xFB, 0xFB), pack_bytes(0x7B, 0x7B, 0x7B, 0x7B), 0, pack_scale(127, 127, 3, 1))
    # Mode 3: High bit + low bit rounding (exact 67-bit Kulisch RNE test!)
    add(pack_bytes(0x7B, 0x01, 0x00, 0x00), pack_bytes(0x7B, 0x01, 0x00, 0x00), 0, pack_scale(127, 127, 3, 1))  # 57344^2 + 2^-32 -> NX=1
    add(pack_bytes(0x7B, 0x81, 0x00, 0x00), pack_bytes(0x7B, 0x01, 0x00, 0x00), 0, pack_scale(127, 127, 3, 1))  # 57344^2 - 2^-32 -> NX=1

    # ---- Mode 4: MXFP4 E2M1 x E2M1 directed corners ----
    add(pack_nibbles([7]*8), pack_nibbles([7]*8), 0, pack_scale(127, 127, 4, 1))  # +288.0
    add(pack_nibbles([15]*8), pack_nibbles([7]*8), 0, pack_scale(127, 127, 4, 1))  # -288.0
    add(pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), 0, pack_scale(127, 127, 4, 1))  # 0.25
    add(pack_nibbles([0, 1, 2, 3, 4, 5, 6, 7]), pack_nibbles([7, 6, 5, 4, 3, 2, 1, 0]), 0, pack_scale(127, 127, 4, 1))
    add(pack_nibbles([8, 9, 10, 11, 12, 13, 14, 15]), pack_nibbles([0, 1, 2, 3, 4, 5, 6, 7]), 0, pack_scale(127, 127, 4, 1))
    # All 8 lanes -0.0 -> -0.0 vs 7 lanes -0.0 + 1 lane +0.0 -> +0.0 vs cancel -> +0.0
    add(pack_nibbles([8]*8), pack_nibbles([0]*8), 0, pack_scale(127, 127, 4, 1))
    add(pack_nibbles([8, 8, 8, 8, 8, 8, 8, 0]), pack_nibbles([0]*8), 0, pack_scale(127, 127, 4, 1))
    add(pack_nibbles([7, 15, 3, 11, 5, 13, 1, 9]), pack_nibbles([7, 7, 3, 3, 5, 5, 1, 1]), 0, pack_scale(127, 127, 4, 1))
    # Scale NaN & scale extremes
    add(pack_nibbles([2]*8), pack_nibbles([2]*8), f32_bits(5.0), pack_scale(255, 127, 4, 0))
    add(pack_nibbles([7]*8), pack_nibbles([7]*8), 0, pack_scale(254, 254, 4, 1))  # overflow
    add(pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), 0, pack_scale(0, 127, 4, 1))  # 2^-129 exact subnorm
    add(pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), pack_nibbles([1, 0, 0, 0, 0, 0, 0, 0]), 0, pack_scale(0, 0, 4, 1))  # underflow to +0.0

    # ---- Mode 5: BF16 x BF16 directed corners ----
    # BF16: 1.0=0x3F80, -1.0=0xBF80, 2.0=0x4000, subnorm min=0x0001(2^-133), max=0x7F7F, +Inf=0x7F80, -Inf=0xFF80, sNaN=0x7F81, qNaN=0x7FC0
    # Unbounded exponent scaling: subnorm^2 (2^-266) * 2^+254 = 2^-12 (NORMAL!)
    add(pack_halfs(0x0001, 0x0000), pack_halfs(0x0001, 0x0000), 0, pack_scale(254, 254, 5, 1))
    # Unbounded exponent scaling: max^2 (~2^255) * 2^-254 = ~2^1 (NORMAL!)
    add(pack_halfs(0x7F7F, 0x0000), pack_halfs(0x7F7F, 0x0000), 0, pack_scale(0, 0, 5, 1))
    # Exact 2-term alignment sticky/guard subtraction tests:
    #   1.0 - 2^-25 (tie to even -> rounds up to 1.0, NX=1): 2^-25 = (2^-12) * (2^-13) -> 0x3980 * 0x3900
    add(pack_halfs(0x3F80, 0xB980), pack_halfs(0x3F80, 0x3900), 0, pack_scale(127, 127, 5, 1))
    #   1.0 - 1.5*2^-25 (rounds down to 0x3F7FFFFF, NX=1): 1.5*2^-12 = 0x39C0
    add(pack_halfs(0x3F80, 0xB9C0), pack_halfs(0x3F80, 0x3900), 0, pack_scale(127, 127, 5, 1))
    #   1.0 - 2^-26 (rounds up to 1.0, NX=1): 2^-13 * 2^-13 = 0x3900 * 0x3900
    add(pack_halfs(0x3F80, 0xB900), pack_halfs(0x3F80, 0x3900), 0, pack_scale(127, 127, 5, 1))
    #   1.0 - 2^-100 (sticky borrow -> rounds up to 1.0, NX=1)
    add(pack_halfs(0x3F80, 0xA680), pack_halfs(0x3F80, 0x2680), 0, pack_scale(127, 127, 5, 1))
    #   1.0 + 2^-100 (sticky -> 1.0, NX=1)
    add(pack_halfs(0x3F80, 0x2680), pack_halfs(0x3F80, 0x2680), 0, pack_scale(127, 127, 5, 1))
    #   1.0 + 2^-24 (exact tie to even -> 1.0, NX=1): 2^-12 * 2^-12
    add(pack_halfs(0x3F80, 0x3980), pack_halfs(0x3F80, 0x3980), 0, pack_scale(127, 127, 5, 1))
    #   (1 + 2^-23) -> not representable in single bf16 product, try 1.5 + 2^-24 etc.
    #   Exact cancellation -> +0.0, all -0.0 -> -0.0, mixed 0 -> +0.0
    add(pack_halfs(0x3F80, 0xBF80), pack_halfs(0x4040, 0x4040), 0, pack_scale(127, 127, 5, 1))
    add(pack_halfs(0x8000, 0x8000), pack_halfs(0x0000, 0x0000), 0, pack_scale(127, 127, 5, 1))
    add(pack_halfs(0x8000, 0x0000), pack_halfs(0x0000, 0x0000), 0, pack_scale(127, 127, 5, 1))
    #   Inf / NaN / 0*Inf / +Inf - Inf
    add(pack_halfs(0x7F80, 0x3F80), pack_halfs(0x0000, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # 0*Inf
    add(pack_halfs(0x7F80, 0xFF80), pack_halfs(0x3F80, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # +Inf-Inf
    add(pack_halfs(0x7F81, 0x3F80), pack_halfs(0x3F80, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # sNaN -> NV
    add(pack_halfs(0x7FC0, 0x3F80), pack_halfs(0x3F80, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # qNaN -> no NV
    add(pack_halfs(0x7F80, 0x3F80), pack_halfs(0x3F80, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # +Inf
    add(pack_halfs(0xFF80, 0x3F80), pack_halfs(0x3F80, 0x3F80), 0, pack_scale(127, 127, 5, 1))  # -Inf

    # ---- Mode 6: FP16 x FP16 directed corners ----
    # FP16: 1.0=0x3C00, 2.0=0x4000, subnorm min=0x0001(2^-24), 2^-23=0x0002, max=0x7BFF(65504), +Inf=0x7C00, sNaN=0x7C01, qNaN=0x7E00
    # Tininess AFTER rounding killer cases!!
    #   Case A: 2.0 - 2^-23 = 2 - 2^-23 = (2 - 2^-23)*2^0; scale by 2^-127 (sa=0, sb=127):
    #     exact = 2^-126 - 2^-150 -> FP32 result = 0x00800000, UF=1, NX=1!
    add(pack_halfs(0x4000, 0x8002), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1))
    #   Case B: 2.0 - 2^-24; scale by 2^-127 (sa=0, sb=127):
    #     exact = 2^-126 - 2^-151 -> FP32 result = 0x00800000, UF=0 (NOT tiny after rounding!), NX=1!
    add(pack_halfs(0x4000, 0x8001), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1))
    #   Case C: negative versions of Cases A & B!
    add(pack_halfs(0xC000, 0x0002), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1))
    add(pack_halfs(0xC000, 0x0001), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1))
    #   Subnormal midpoint tie-to-even at 2^-150:
    #     1.0 * 2^-150 (sa=0, sb=104 -> -150): exact half of min subnorm -> rounds to +0.0 (even), UF=1, NX=1
    add(pack_halfs(0x3C00, 0x0000), pack_halfs(0x3C00, 0x0000), 0, pack_scale(0, 104, 6, 1))
    #     (1 + 2^-10) * 2^-150 -> strictly > 2^-150 -> rounds up to 0x00000001, UF=1, NX=1
    add(pack_halfs(0x3C01, 0x0000), pack_halfs(0x3C00, 0x0000), 0, pack_scale(0, 104, 6, 1))
    #     3.0 * 2^-150 (= 1.5 * 2^-149, tie to even -> 2 * 2^-149 = 0x00000002), UF=1, NX=1
    add(pack_halfs(0x4200, 0x0000), pack_halfs(0x3C00, 0x0000), 0, pack_scale(0, 104, 6, 1))
    #   FP16 subnorm * subnorm = 2^-48, max * max = 65504^2
    add(pack_halfs(0x0001, 0x0001), pack_halfs(0x0001, 0x0001), 0, pack_scale(127, 127, 6, 1))
    add(pack_halfs(0x7BFF, 0x7BFF), pack_halfs(0x7BFF, 0x7BFF), 0, pack_scale(127, 127, 6, 1))
    add(pack_halfs(0x7BFF, 0x7BFF), pack_halfs(0x7BFF, 0x7BFF), 0, pack_scale(220, 127, 6, 1))  # overflow
    #   FP16 Inf / NaN / 0*Inf / +Inf - Inf
    add(pack_halfs(0x7C00, 0x3C00), pack_halfs(0x0000, 0x3C00), 0, pack_scale(127, 127, 6, 1))
    add(pack_halfs(0x7C00, 0xFC00), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(127, 127, 6, 1))
    add(pack_halfs(0x7C01, 0x3C00), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(127, 127, 6, 1))
    add(pack_halfs(0x7E00, 0x3C00), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(127, 127, 6, 1))

    # ---- Modes 7..15: Reserved / Invalid modes ----
    for m in range(7, 16):
        add(0x38383838, 0x38383838, f32_bits(1.0), pack_scale(127, 127, m, 0), 0x1)
        add(0x38383838, 0x38383838, f32_bits(1.0), pack_scale(127, 127, m, 1), 0x0)  # mask0=0 suppresses NV

    # ---- FP32 Accumulate (`zero_acc = 0` vs `1`) & `executeMask[0]` corners ----
    # zero_acc=1 ignores vd=sNaN (no NV!)
    add(pack_bytes(0x38, 0, 0, 0), pack_bytes(0x38, 0, 0, 0), 0x7F800001, pack_scale(127, 127, 0, 1), 0x1)
    # zero_acc=0 with vd=sNaN -> qNaN + NV=1
    add(pack_bytes(0x38, 0, 0, 0), pack_bytes(0x38, 0, 0, 0), 0x7F800001, pack_scale(127, 127, 0, 0), 0x1)
    # zero_acc=0 with vd=qNaN -> qNaN + NV=0
    add(pack_bytes(0x38, 0, 0, 0), pack_bytes(0x38, 0, 0, 0), 0x7FC00123, pack_scale(127, 127, 0, 0), 0x1)
    # vd=-0.0 + (-0.0) = -0.0; vd=-0.0 + (+0.0) = +0.0
    add(pack_bytes(0x80, 0x80, 0x80, 0x80), pack_bytes(0, 0, 0, 0), FP32_NEG_ZERO, pack_scale(127, 127, 0, 0), 0x1)
    add(pack_bytes(0x00, 0x00, 0x00, 0x00), pack_bytes(0, 0, 0, 0), FP32_NEG_ZERO, pack_scale(127, 127, 0, 0), 0x1)
    # vd + scaled_dot exact cancellation -> +0.0
    add(pack_bytes(0x38, 0, 0, 0), pack_bytes(0x38, 0, 0, 0), f32_bits(-1.0), pack_scale(127, 127, 0, 0), 0x1)
    # vd subnormal + subnormal -> subnormal AND carry to normal
    add(pack_halfs(0x3C00, 0), pack_halfs(0x3C00, 0), 0x00000001, pack_scale(0, 105, 6, 0), 0x1)  # 2^-149 + 2^-149 = 2*2^-149
    add(pack_halfs(0x3C00, 0), pack_halfs(0x3C00, 0), 0x007FFFFF, pack_scale(0, 105, 6, 0), 0x1)  # max_subnorm + 2^-149 = min_normal!
    # vd normal - normal cancelling into subnormal (exact, UF=0, NX=0)
    add(pack_halfs(0xBC00, 0), pack_halfs(0x3C00, 0), 0x00800005, pack_scale(0, 128, 6, 0), 0x1)  # (min_norm + 5*ulp) - min_norm = 5*2^-149
    # vd = 1.0, scaled_dot = -2^-25, -1.5*2^-25, -2^-26, +2^-24, +3*2^-24 (FP32 adder RNE corners)
    add(pack_halfs(0xBC00, 0), pack_halfs(0x3C00, 0), f32_bits(1.0), pack_scale(102, 127, 6, 0), 0x1)  # 1 - 2^-25
    add(pack_halfs(0xBE00, 0), pack_halfs(0x3C00, 0), f32_bits(1.0), pack_scale(102, 127, 6, 0), 0x1)  # 1 - 1.5*2^-25
    add(pack_halfs(0xBC00, 0), pack_halfs(0x3C00, 0), f32_bits(1.0), pack_scale(101, 127, 6, 0), 0x1)  # 1 - 2^-26
    add(pack_halfs(0x3C00, 0), pack_halfs(0x3C00, 0), f32_bits(1.0), pack_scale(103, 127, 6, 0), 0x1)  # 1 + 2^-24 (tie -> even 1.0)
    add(pack_halfs(0x3C00, 0), pack_halfs(0x3C00, 0), 0x3F800001, pack_scale(103, 127, 6, 0), 0x1)  # (1+ulp) + 2^-24 (tie -> even 1+2ulp)
    # vd = max_f32 + scaled_dot -> overflow (OF|NX)
    add(pack_halfs(0x3C00, 0), pack_halfs(0x3C00, 0), 0x7F7FFFFF, pack_scale(230, 127, 6, 0), 0x1)
    # vd = -Inf + scaled_dot(+Inf via overflow!) -> qNaN with NV|OF|NX!
    add(pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), FP32_NEG_INF, pack_scale(254, 254, 0, 0), 0x1)
    # executeMask[0] = 0 with executeMask[3:1] = 3'b111 -> MUST gate flags to 0!
    add(pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), FP32_NEG_INF, pack_scale(254, 254, 0, 0), 0xE)

    # ---- Randomized fuzz vectors across ALL 7 valid modes ----
    def rand_fp32() -> int:
        r = rng.random()
        if r < 0.08:
            return rng.choice([
                FP32_POS_ZERO, FP32_NEG_ZERO, FP32_POS_INF, FP32_NEG_INF,
                FP32_QNAN, 0x7F800001, 0xFF800001, 0x7F7FFFFF, 0xFF7FFFFF,
                0x00800000, 0x80800000, 0x007FFFFF, 0x00000001, 0x80000001,
            ])
        elif r < 0.25:
            # Subnormal
            return (rng.randint(0, 1) << 31) | rng.randint(1, 0x7FFFFF)
        else:
            # Normal across full exponent range
            s = rng.randint(0, 1)
            e = rng.randint(1, 254)
            m = rng.randint(0, 0x7FFFFF)
            return (s << 31) | (e << 23) | m

    def rand_scale() -> int:
        r = rng.random()
        if r < 0.05:
            return 255
        elif r < 0.20:
            return rng.choice([0, 1, 2, 60, 126, 127, 128, 200, 253, 254])
        else:
            return rng.randint(0, 254)

    def rand_e4m3() -> int:
        r = rng.random()
        if r < 0.06:
            return rng.choice([0x00, 0x80, 0x01, 0x81, 0x07, 0x7E, 0xFE, 0x7F, 0xFF])
        return rng.randint(0, 255)

    def rand_e5m2() -> int:
        r = rng.random()
        if r < 0.10:
            return rng.choice([0x00, 0x80, 0x01, 0x81, 0x7B, 0xFB, 0x7C, 0xFC, 0x7D, 0xFD, 0x7E, 0xFF])
        return rng.randint(0, 255)

    def rand_bf16() -> int:
        r = rng.random()
        if r < 0.12:
            return rng.choice([
                0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080,
                0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80,
                0x7F81, 0xFF81, 0x7FC0, 0xFFFF,
            ])
        elif r < 0.30:
            return (rng.randint(0, 1) << 15) | rng.randint(1, 0x7F)
        return rng.randint(0, 0xFFFF)

    def rand_fp16() -> int:
        r = rng.random()
        if r < 0.12:
            return rng.choice([
                0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x03FF, 0x0400,
                0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00,
                0x7C01, 0xFC01, 0x7E00, 0xFFFF,
            ])
        elif r < 0.30:
            return (rng.randint(0, 1) << 15) | rng.randint(1, 0x3FF)
        return rng.randint(0, 0xFFFF)

    for mode in range(7):
        for _ in range(rand_per_mode):
            if mode == 0:
                s0 = pack_bytes(*(rand_e4m3() for _ in range(4)))
                s1 = pack_bytes(*(rand_e4m3() for _ in range(4)))
            elif mode == 1:
                s0 = pack_bytes(*(rand_e4m3() for _ in range(4)))
                s1 = pack_bytes(*(rand_e5m2() for _ in range(4)))
            elif mode == 2:
                s0 = pack_bytes(*(rand_e5m2() for _ in range(4)))
                s1 = pack_bytes(*(rand_e4m3() for _ in range(4)))
            elif mode == 3:
                s0 = pack_bytes(*(rand_e5m2() for _ in range(4)))
                s1 = pack_bytes(*(rand_e5m2() for _ in range(4)))
            elif mode == 4:
                s0 = pack_nibbles([rng.randint(0, 15) for _ in range(8)])
                s1 = pack_nibbles([rng.randint(0, 15) for _ in range(8)])
            elif mode == 5:
                s0 = pack_halfs(rand_bf16(), rand_bf16())
                s1 = pack_halfs(rand_bf16(), rand_bf16())
            else:
                s0 = pack_halfs(rand_fp16(), rand_fp16())
                s1 = pack_halfs(rand_fp16(), rand_fp16())

            s2 = rand_fp32()
            sa = rand_scale()
            sb = rand_scale()
            zacc = rng.randint(0, 1)
            rsvd = rng.randint(0, 0x7FF)
            em = rng.choice([0xF, 0x1, 0x1, 0x1, 0x0, 0xE])
            add(s0, s1, s2, pack_scale(sa, sb, mode, zacc, rsvd), em)

    # ---- Adversarial targeted stress: close-exponent alignment, subnormal/overflow windows ----
    # 1) BF16 & FP16 close-exponent pairs (diff in 0..30) + subnormal/overflow scale windows
    for mode in (5, 6):
        for _ in range(300):
            if mode == 5:
                e0 = rng.randint(0, 254)
                e1 = max(0, min(254, e0 + rng.randint(-15, 15)))
                a0 = (rng.randint(0, 1) << 15) | (e0 << 7) | rng.randint(0, 0x7F)
                b0 = (rng.randint(0, 1) << 15) | (rng.randint(120, 134) << 7) | rng.randint(0, 0x7F)
                a1 = (rng.randint(0, 1) << 15) | (e1 << 7) | rng.randint(0, 0x7F)
                b1 = (rng.randint(0, 1) << 15) | (rng.randint(120, 134) << 7) | rng.randint(0, 0x7F)
            else:
                e0 = rng.randint(0, 30)
                e1 = max(0, min(30, e0 + rng.randint(-15, 15)))
                a0 = (rng.randint(0, 1) << 15) | (e0 << 10) | rng.randint(0, 0x3FF)
                b0 = (rng.randint(0, 1) << 15) | (rng.randint(0, 30) << 10) | rng.randint(0, 0x3FF)
                a1 = (rng.randint(0, 1) << 15) | (e1 << 10) | rng.randint(0, 0x3FF)
                b1 = (rng.randint(0, 1) << 15) | (rng.randint(0, 30) << 10) | rng.randint(0, 0x3FF)
            s0 = pack_halfs(a0, a1)
            s1 = pack_halfs(b0, b1)
            # Bias scale into subnormal window [-152..-124], normal, or overflow window [+124..+130]
            target_bias = rng.choice(["subnorm", "overflow", "normal"])
            if target_bias == "subnorm":
                sa = rng.randint(0, 20)
                sb = rng.randint(100, 135)
            elif target_bias == "overflow":
                sa = rng.randint(230, 254)
                sb = rng.randint(120, 160)
            else:
                sa = rng.randint(115, 140)
                sb = rng.randint(115, 140)
            # Compute scaled_dot first so we can generate a close-exponent vd!
            sd, _ = mxdot_golden(s0, s1, 0, pack_scale(sa, sb, mode, 1), 1)
            sd_e = (sd >> 23) & 0xFF
            if sd_e == 0:
                vd_e = rng.choice([0, 0, 1, 2])
            elif sd_e == 255:
                vd_e = rng.choice([254, 255])
            else:
                vd_e = max(0, min(254, sd_e + rng.randint(-27, 27)))
            s2 = (rng.randint(0, 1) << 31) | (vd_e << 23) | rng.randint(0, 0x7FFFFF)
            add(s0, s1, s2, pack_scale(sa, sb, mode, rng.randint(0, 1)), 0x1)

    # 2) FP8 & FP4 subnormal/overflow scale windows + close-exponent vd accumulation
    for mode in (0, 1, 2, 3, 4):
        for _ in range(200):
            if mode == 4:
                s0 = pack_nibbles([rng.randint(0, 15) for _ in range(8)])
                s1 = pack_nibbles([rng.randint(0, 15) for _ in range(8)])
            else:
                # Avoid NaN/Inf most of the time so we test numerical subnorm/overflow/add boundaries
                s0 = pack_bytes(*(rng.randint(0, 0x7B) | (rng.randint(0, 1) << 7) for _ in range(4)))
                s1 = pack_bytes(*(rng.randint(0, 0x7B) | (rng.randint(0, 1) << 7) for _ in range(4)))
            target_bias = rng.choice(["subnorm", "overflow", "close_add"])
            if target_bias == "subnorm":
                sa = rng.randint(0, 10)
                sb = rng.randint(95, 132)
            elif target_bias == "overflow":
                sa = rng.randint(235, 254)
                sb = rng.randint(115, 145)
            else:
                sa = rng.randint(120, 134)
                sb = rng.randint(120, 134)
            sd, _ = mxdot_golden(s0, s1, 0, pack_scale(sa, sb, mode, 1), 1)
            sd_e = (sd >> 23) & 0xFF
            if sd_e == 0:
                vd_e = rng.choice([0, 0, 1, 2])
            elif sd_e == 255:
                vd_e = rng.choice([254, 255])
            else:
                vd_e = max(0, min(254, sd_e + rng.randint(-27, 27)))
            # Occasionally exact opposite of scaled_dot to force cancellation -> +0.0!
            if rng.random() < 0.15:
                s2 = sd ^ 0x80000000
            else:
                s2 = (rng.randint(0, 1) << 31) | (vd_e << 23) | rng.randint(0, 0x7FFFFF)
            add(s0, s1, s2, pack_scale(sa, sb, mode, 0), 0x1)

    # Evaluate golden outputs for every case.
    vectors = []
    for idx, (s0, s1, s2, sc, em) in enumerate(cases):
        exp_data, exp_flags = mxdot_golden(s0, s1, s2, sc, em)
        vectors.append((idx & 0xF, s0, s1, s2, sc, em, exp_data, exp_flags))
    return vectors


def self_check_golden():
    """Sanity-check golden model against Python float/struct for non-edge FP32 ops."""
    # Check E4M3 448 * 448 * 4 = 802816.0
    d, f = mxdot_golden(pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), pack_bytes(0x7E, 0x7E, 0x7E, 0x7E), 0, pack_scale(127, 127, 0, 1), 1)
    assert d == f32_bits(802816.0) and f == 0, (hex(d), f)
    # Check tininess after rounding cases A & B
    d_a, f_a = mxdot_golden(pack_halfs(0x4000, 0x8002), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1), 1)
    assert d_a == 0x00800000 and f_a == (FLAG_UF | FLAG_NX), (hex(d_a), bin(f_a))
    d_b, f_b = mxdot_golden(pack_halfs(0x4000, 0x8001), pack_halfs(0x3C00, 0x3C00), 0, pack_scale(0, 127, 6, 1), 1)
    assert d_b == 0x00800000 and f_b == FLAG_NX, (hex(d_b), bin(f_b))
    # Check Kulisch 67-bit cancellation: 57344^2 + 2^-32 - 57344^2 = 2^-32
    d_k, f_k = mxdot_golden(pack_bytes(0x7B, 0x01, 0xFB, 0x00), pack_bytes(0x7B, 0x01, 0x7B, 0x00), 0, pack_scale(127, 127, 3, 1), 1)
    assert d_k == f32_bits(2.0 ** -32) and f_k == 0, (hex(d_k), f_k)
    # Check E2M1 max = 288.0
    d_4, f_4 = mxdot_golden(pack_nibbles([7]*8), pack_nibbles([7]*8), 0, pack_scale(127, 127, 4, 1), 1)
    assert d_4 == f32_bits(288.0) and f_4 == 0, (hex(d_4), f_4)


def main():
    parser = argparse.ArgumentParser(description="Generate OCP MX v1.0 golden vectors for LaneMxDot")
    parser.add_argument("--out", required=True, help="Output hex vector file path")
    parser.add_argument("--rand-per-mode", type=int, default=350, help="Random vectors per mode (0..6)")
    parser.add_argument("--seed", type=int, default=20261209, help="PRNG seed")
    args = parser.parse_args()

    self_check_golden()
    vectors = generate_vectors(seed=args.seed, rand_per_mode=args.rand_per_mode)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fp:
        # Format per line: 176-bit hex packed as:
        #   tag[3:0] exec_mask[3:0] exp_flags[7:0] src0[31:0] src1[31:0] src2[31:0] efma_scale[31:0] exp_data[31:0]
        # Total = 4 + 4 + 8 + 32*5 = 176 bits = 44 hex chars per line.
        for tag, s0, s1, s2, sc, em, exp_d, exp_f in vectors:
            fp.write(f"{tag:01x}{em:01x}{exp_f:02x}{s0:08x}{s1:08x}{s2:08x}{sc:08x}{exp_d:08x}\n")
    print(f"Generated {len(vectors)} golden vectors -> {args.out}")


if __name__ == "__main__":
    main()
