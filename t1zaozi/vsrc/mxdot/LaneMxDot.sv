// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 FACT Lab
//
// LaneMxDot.sv — Standalone synthesizable SystemVerilog implementation for the
// Chisel-declared FixedIOExtModule `org.chipsalliance.t1.rtl.LaneMxDot`.
//
// Supported microscaling / multi-precision dot-product modes (`efmaScale[19:16]`):
//   0 : MXFP8 E4M3 x E4M3 (4-way, exact 67-bit Kulisch reduction)
//   1 : MXFP8 E4M3 x E5M2 (4-way, exact 67-bit Kulisch reduction)
//   2 : MXFP8 E5M2 x E4M3 (4-way, exact 67-bit Kulisch reduction)
//   3 : MXFP8 E5M2 x E5M2 (4-way, exact 67-bit Kulisch reduction)
//   4 : MXFP4 E2M1 x E2M1 (8-way, exact 67-bit Kulisch reduction)
//   5 : BF16  x BF16      (2-way, exact 30-bit aligned significand + sticky)
//   6 : FP16  x FP16      (2-way, exact 30-bit aligned significand + sticky)
//   7..15 : reserved/invalid -> canonical qNaN (32'h7FC0_0000), NV=1
//
// Control fields (`requestIO_bits_efmaScale`):
//   [7:0]   scale_a  : OCP MX v1.0 E8M0 (0..254 -> 2^(s-127), 255 -> NaN)
//   [15:8]  scale_b  : OCP MX v1.0 E8M0 (0..254 -> 2^(s-127), 255 -> NaN)
//   [19:16] fmt_mode : format mode (0..6 valid, 7..15 invalid)
//   [20]    zero_acc : 0 = fp32_add_rne(vd, scaled_dot), 1 = scaled_dot (ignores vd)
//
// Semantics:
//   - OCP MX v1.0 E4M3 (no Inf, 0x7F/0xFF=qNaN, subnormals), E5M2 (IEEE Inf/NaN,
//     sNaN raises NV, subnormals), E2M1 (16 exact finite values, no Inf/NaN).
//   - Unbounded signed exponent scaling (dot_exp + scale_a + scale_b - 254)
//     followed by IEEE-754 binary32 RNE rounding (with tininess after rounding).
//   - IEEE-754 binary32 RNE accumulation with vd (`src_2`) when zero_acc == 0.
//   - Exception flags `[4:0] = {NV, DZ, OF, UF, NX}`, gated with `executeMask[0]`.
//
// Pipeline contract:
//   - Fully pipelined II=1, exact fixed latency = 5 cycles after accepting edge:
//       accepting edge (T)   : requestIO -> s0
//       T+1                  : s0 -> s1 (decode + element multiplies)
//       T+2                  : s1 -> s2 (exact Kulisch / 2-term aligned reduction)
//       T+3                  : s2 -> s3 (LZC normalization + scale exponent add)
//       T+4                  : s3 -> s4 (IEEE-754 FP32 RNE pack of scaled_dot)
//       T+5                  : s4 -> responseIO (FP32 RNE accumulate + flag gate)
//   - Global backpressure: `pipe_en = !responseIO_valid || responseIO_ready;`
//     `requestIO_ready = pipe_en;`

module LaneMxDot (
  input  logic        clock,
  input  logic        reset,
  input  logic        requestIO_valid,
  output logic        requestIO_ready,
  input  logic [3:0]  requestIO_bits_tag,
  input  logic [31:0] requestIO_bits_src_0,        // vs1: Operand A
  input  logic [31:0] requestIO_bits_src_1,        // vs2: Operand B
  input  logic [31:0] requestIO_bits_src_2,        // vd:  FP32 accumulator C
  input  logic [3:0]  requestIO_bits_opcode,
  input  logic [3:0]  requestIO_bits_mask,
  input  logic [3:0]  requestIO_bits_executeMask,
  input  logic [31:0] requestIO_bits_efmaScale,
  output logic        responseIO_valid,
  input  logic        responseIO_ready,
  output logic [3:0]  responseIO_bits_tag,
  output logic [31:0] responseIO_bits_data,
  output logic [4:0]  responseIO_bits_exceptionFlags
);

  // Unused request fields (kept for FixedIOExtModule interface compatibility).
  wire _unused_ok = &{
    1'b0,
    requestIO_bits_opcode,
    requestIO_bits_mask,
    requestIO_bits_executeMask[3:1],
    requestIO_bits_efmaScale[31:21]
  };

  localparam logic [31:0] FP32_QNAN = 32'h7FC0_0000;

  // Global pipeline advance enable & backpressure.
  wire pipe_en = !responseIO_valid || responseIO_ready;
  assign requestIO_ready = pipe_en;

  // ==========================================================================
  // Helper Functions (100% combinational, synthesizable, no latches)
  // ==========================================================================

  // Leading-zero counter for 22-bit unsigned value (returns 0..22).
  function automatic logic [4:0] lzc22(input logic [21:0] x);
    logic [4:0] res;
    res = 5'd22;
    for (int i = 0; i < 22; i++) begin
      if (x[i]) res = 5'(21 - i);
    end
    return res;
  endfunction

  // Leading-zero counter for 28-bit unsigned value (returns 0..28).
  function automatic logic [4:0] lzc28(input logic [27:0] x);
    logic [4:0] res;
    res = 5'd28;
    for (int i = 0; i < 28; i++) begin
      if (x[i]) res = 5'(27 - i);
    end
    return res;
  endfunction

  // Leading-zero counter for 30-bit unsigned value (returns 0..30).
  function automatic logic [4:0] lzc30(input logic [29:0] x);
    logic [4:0] res;
    res = 5'd30;
    for (int i = 0; i < 30; i++) begin
      if (x[i]) res = 5'(29 - i);
    end
    return res;
  endfunction

  // Leading-zero counter for 66-bit unsigned value (returns 0..66).
  function automatic logic [6:0] lzc66(input logic [65:0] x);
    logic [6:0] res;
    res = 7'd66;
    for (int i = 0; i < 66; i++) begin
      if (x[i]) res = 7'(65 - i);
    end
    return res;
  endfunction

  // OCP MX v1.0 E2M1 magnitude lookup: returns 2 * |val| in {0,1,2,3,4,6,8,12}.
  function automatic logic [3:0] e2m1_mag2(input logic [2:0] em);
    case (em)
      3'b000: return 4'd0;
      3'b001: return 4'd1;
      3'b010: return 4'd2;
      3'b011: return 4'd3;
      3'b100: return 4'd4;
      3'b101: return 4'd6;
      3'b110: return 4'd8;
      3'b111: return 4'd12;
      default: return 4'd0;
    endcase
  endfunction

  // IEEE-754 binary32 RNE adder with exact subnormal, sNaN, Inf, signed-zero,
  // and exception flag handling. Returns {flags[4:0], result[31:0]}.
  function automatic logic [36:0] fp32_add_rne(
    input logic [31:0] a,
    input logic [31:0] b
  );
    logic        a_s, b_s;
    logic [7:0]  a_e, b_e;
    logic [22:0] a_m, b_m;
    logic        a_zero, b_zero, a_sub, b_sub, a_inf, b_inf, a_nan, b_nan, a_snan, b_snan;

    logic [8:0]  ea, eb, e_big, e_sml, diff;
    logic [23:0] sa, sb, s_big, s_sml;
    logic        a_ge_b, sign_big, sign_sml, eff_sub;

    logic [51:0] sml_wide52, sh52;
    logic [25:0] sml_shifted26;
    logic        sml_sticky;
    logic [27:0] big_ext28, sml_ext28, sum28;
    logic [26:0] shifted27;
    logic [4:0]  lz;
    logic [8:0]  need_lshift, avail_exp, norm_exp, res_exp;
    logic [23:0] sig24;
    logic [24:0] sig25;
    logic        guard, sticky, rup, inexact;
    logic [22:0] res_mant;
    logic [31:0] res_data;
    logic [4:0]  res_flags;
    logic        _unused_fp32_add;

    a_s    = a[31];
    a_e    = a[30:23];
    a_m    = a[22:0];
    b_s    = b[31];
    b_e    = b[30:23];
    b_m    = b[22:0];

    a_zero = (a_e == 8'h00) && (a_m == 23'h0);
    b_zero = (b_e == 8'h00) && (b_m == 23'h0);
    a_sub  = (a_e == 8'h00) && (a_m != 23'h0);
    b_sub  = (b_e == 8'h00) && (b_m != 23'h0);
    a_inf  = (a_e == 8'hFF) && (a_m == 23'h0);
    b_inf  = (b_e == 8'hFF) && (b_m == 23'h0);
    a_nan  = (a_e == 8'hFF) && (a_m != 23'h0);
    b_nan  = (b_e == 8'hFF) && (b_m != 23'h0);
    a_snan = a_nan && !a_m[22];
    b_snan = b_nan && !b_m[22];

    // Default assignments to keep combinational paths crisp.
    ea            = 9'd0;
    eb            = 9'd0;
    sa            = 24'd0;
    sb            = 24'd0;
    a_ge_b        = 1'b0;
    e_big         = 9'd0;
    e_sml         = 9'd0;
    s_big         = 24'd0;
    s_sml         = 24'd0;
    sign_big      = 1'b0;
    sign_sml      = 1'b0;
    eff_sub       = 1'b0;
    diff          = 9'd0;
    sml_wide52    = 52'd0;
    sh52          = 52'd0;
    sml_shifted26 = 26'd0;
    sml_sticky    = 1'b0;
    big_ext28     = 28'd0;
    sml_ext28     = 28'd0;
    sum28         = 28'd0;
    shifted27     = 27'd0;
    lz            = 5'd0;
    need_lshift   = 9'd0;
    avail_exp     = 9'd0;
    norm_exp      = 9'd0;
    sig24         = 24'd0;
    guard         = 1'b0;
    sticky        = 1'b0;
    rup           = 1'b0;
    inexact       = 1'b0;
    sig25         = 25'd0;
    res_exp       = 9'd0;
    res_mant      = 23'd0;
    res_data      = 32'd0;
    res_flags     = 5'd0;
    _unused_fp32_add = 1'b0;

    if (a_nan || b_nan) begin
      res_data  = FP32_QNAN;
      res_flags = {a_snan || b_snan, 4'b0000};
    end else if (a_inf || b_inf) begin
      if (a_inf && b_inf && (a_s != b_s)) begin
        res_data  = FP32_QNAN;
        res_flags = 5'b10000; // NV: +Inf + -Inf
      end else begin
        res_data  = {a_inf ? a_s : b_s, 8'hFF, 23'h0};
        res_flags = 5'b00000;
      end
    end else if (a_zero && b_zero) begin
      res_data  = {a_s & b_s, 31'h0};
      res_flags = 5'b00000;
    end else if (a_zero) begin
      res_data  = b;
      res_flags = 5'b00000;
    end else if (b_zero) begin
      res_data  = a;
      res_flags = 5'b00000;
    end else begin
      ea = a_sub ? 9'd1 : {1'b0, a_e};
      eb = b_sub ? 9'd1 : {1'b0, b_e};
      sa = a_sub ? {1'b0, a_m} : {1'b1, a_m};
      sb = b_sub ? {1'b0, b_m} : {1'b1, b_m};

      a_ge_b   = (ea > eb) || ((ea == eb) && (sa >= sb));
      e_big    = a_ge_b ? ea : eb;
      e_sml    = a_ge_b ? eb : ea;
      s_big    = a_ge_b ? sa : sb;
      s_sml    = a_ge_b ? sb : sa;
      sign_big = a_ge_b ? a_s : b_s;
      sign_sml = a_ge_b ? b_s : a_s;
      eff_sub  = sign_big ^ sign_sml;
      diff     = e_big - e_sml;

      sml_wide52 = {s_sml, 2'b00, 26'b0};
      if (diff >= 9'd26) begin
        sml_shifted26 = 26'b0;
        sml_sticky    = 1'b1; // s_sml is nonzero
      end else begin
        sh52          = sml_wide52 >> diff[4:0];
        sml_shifted26 = sh52[51:26];
        sml_sticky    = |sh52[25:0];
      end

      big_ext28 = {1'b0, s_big, 3'b000};
      sml_ext28 = {1'b0, sml_shifted26, sml_sticky};
      sum28     = eff_sub ? (big_ext28 - sml_ext28) : (big_ext28 + sml_ext28);

      if (sum28 == 28'd0) begin
        // Exact cancellation in RNE always yields +0.0.
        res_data  = 32'h0000_0000;
        res_flags = 5'b00000;
      end else begin
        lz = lzc28(sum28);
        if (lz == 5'd0) begin
          // Carry into bit 27.
          norm_exp = e_big + 9'd1;
          sig24    = sum28[27:4];
          guard    = sum28[3];
          sticky   = |sum28[2:0];
          rup      = guard && (sig24[0] || sticky);
          inexact  = guard || sticky;
          sig25    = {1'b0, sig24} + {24'b0, rup};
          if (sig25[24]) begin
            res_exp  = norm_exp + 9'd1;
            res_mant = 23'h0;
          end else begin
            res_exp  = norm_exp;
            res_mant = sig25[22:0];
          end
          if (res_exp >= 9'd255) begin
            res_data  = {sign_big, 8'hFF, 23'h0};
            res_flags = 5'b00101; // OF | NX
          end else begin
            res_data  = {sign_big, res_exp[7:0], res_mant};
            res_flags = {4'b0000, inexact};
          end
        end else begin
          need_lshift = {4'b0, lz} - 9'd1;
          avail_exp   = e_big - 9'd1;
          if (need_lshift <= avail_exp) begin
            // Normalized finite result.
            norm_exp  = e_big - need_lshift;
            shifted27 = sum28[26:0] << need_lshift[4:0];
            sig24     = shifted27[26:3];
            guard     = shifted27[2];
            sticky    = |shifted27[1:0];
            rup       = guard && (sig24[0] || sticky);
            inexact   = guard || sticky;
            sig25     = {1'b0, sig24} + {24'b0, rup};
            if (sig25[24]) begin
              res_exp  = norm_exp + 9'd1;
              res_mant = 23'h0;
            end else begin
              res_exp  = norm_exp;
              res_mant = sig25[22:0];
            end
            if (res_exp >= 9'd255) begin
              res_data  = {sign_big, 8'hFF, 23'h0};
              res_flags = 5'b00101; // OF | NX
            end else begin
              res_data  = {sign_big, res_exp[7:0], res_mant};
              res_flags = {4'b0000, inexact};
            end
          end else begin
            // Subnormal result of FP32 addition/subtraction is always exact.
            shifted27 = sum28[26:0] << avail_exp[4:0];
            res_data  = {sign_big, 8'h00, shifted27[25:3]};
            res_flags = 5'b00000;
          end
        end
      end
    end

    _unused_fp32_add = &{1'b0, sig25[23], shifted27[26]};
    return {res_flags, res_data};
  endfunction

  // ==========================================================================
  // Stage 0 Registers (T -> T+1): Capture Raw Request
  // ==========================================================================
  logic        s0_valid;
  logic [3:0]  s0_tag;
  logic [31:0] s0_src0, s0_src1, s0_src2;
  logic [7:0]  s0_scale_a, s0_scale_b;
  logic [3:0]  s0_fmt_mode;
  logic        s0_zero_acc;
  logic        s0_exec_mask0;

  always_ff @(posedge clock) begin
    if (reset) begin
      s0_valid      <= 1'b0;
      s0_tag        <= 4'h0;
      s0_src0       <= 32'h0;
      s0_src1       <= 32'h0;
      s0_src2       <= 32'h0;
      s0_scale_a    <= 8'h0;
      s0_scale_b    <= 8'h0;
      s0_fmt_mode   <= 4'h0;
      s0_zero_acc   <= 1'b0;
      s0_exec_mask0 <= 1'b0;
    end else if (pipe_en) begin
      s0_valid <= requestIO_valid;
      if (requestIO_valid) begin
        s0_tag        <= requestIO_bits_tag;
        s0_src0       <= requestIO_bits_src_0;
        s0_src1       <= requestIO_bits_src_1;
        s0_src2       <= requestIO_bits_src_2;
        s0_scale_a    <= requestIO_bits_efmaScale[7:0];
        s0_scale_b    <= requestIO_bits_efmaScale[15:8];
        s0_fmt_mode   <= requestIO_bits_efmaScale[19:16];
        s0_zero_acc   <= requestIO_bits_efmaScale[20];
        s0_exec_mask0 <= requestIO_bits_executeMask[0];
      end
    end
  end

  // ==========================================================================
  // Stage 0 Combinational -> Stage 1 Registers (T+1 -> T+2):
  //   Decode Operands & Compute Element-wise Products
  // ==========================================================================
  logic        c1_invalid_mode;
  logic        c1_is_fp4;
  logic        c1_is_fp16_mode;
  logic        c1_scale_nan;
  logic signed [10:0] c1_scale_exp;

  // FP8 (4-way) element product outputs
  logic [7:0]  c1_fp8_psig  [0:3];
  logic [5:0]  c1_fp8_ksh   [0:3];
  logic        c1_fp8_psgn  [0:3];
  logic [3:0]  c1_fp8_pnan;
  logic [3:0]  c1_fp8_pnv;
  logic [3:0]  c1_fp8_ppinf;
  logic [3:0]  c1_fp8_pninf;
  logic [3:0]  c1_fp8_pnzero;

  // FP4 (8-way) exact integer sum outputs
  logic signed [11:0] c1_fp4_sum;
  logic        c1_fp4_all_nzero;

  // BF16 / FP16 (2-way) element product outputs
  logic [21:0] c1_f16_psig  [0:1];
  logic signed [10:0] c1_f16_pexp [0:1];
  logic        c1_f16_psgn  [0:1];
  logic [1:0]  c1_f16_pnan;
  logic [1:0]  c1_f16_pnv;
  logic [1:0]  c1_f16_ppinf;
  logic [1:0]  c1_f16_pninf;
  logic [1:0]  c1_f16_pzero;
  logic [1:0]  c1_f16_pnzero;

  always_comb begin
    logic        a_is_e5m2, b_is_e5m2, is_fp16_fmt;
    logic [7:0]  ba, bb;
    logic        sa8, sb8, az8, bz8, ainf8, binf8, anan8, bnan8, asnan8, bsnan8;
    logic [3:0]  asig4, bsig4;
    logic signed [5:0] aexp6, bexp6;
    logic signed [6:0] pexp7;

    logic [3:0]  na, nb, mag_a4, mag_b4;
    logic [7:0]  pmag8;
    logic        psgn4, pzero4;
    logic signed [11:0] pterm12;
    logic [7:0]  fp4_nzero_vec;

    logic [15:0] ha, hb;
    logic        sa16, sb16, az16, bz16, ainf16, binf16, anan16, bnan16, asnan16, bsnan16;
    logic [10:0] asig11, bsig11;
    logic signed [9:0] aexp10, bexp10;

    c1_invalid_mode = (s0_fmt_mode > 4'd6);
    c1_is_fp4       = (s0_fmt_mode == 4'd4);
    c1_is_fp16_mode = (s0_fmt_mode == 4'd5) || (s0_fmt_mode == 4'd6);
    c1_scale_nan    = (s0_scale_a == 8'hFF) || (s0_scale_b == 8'hFF);
    c1_scale_exp    = $signed({3'b000, s0_scale_a}) + $signed({3'b000, s0_scale_b}) - 11'sd254;

    a_is_e5m2   = s0_fmt_mode[1]; // modes 2, 3
    b_is_e5m2   = s0_fmt_mode[0]; // modes 1, 3
    is_fp16_fmt = (s0_fmt_mode == 4'd6);

    // ---- 4-way FP8 decode & multiply ----
    for (int i = 0; i < 4; i++) begin
      ba  = s0_src0[8*i +: 8];
      bb  = s0_src1[8*i +: 8];
      sa8 = ba[7];
      sb8 = bb[7];

      if (a_is_e5m2) begin
        az8    = (ba[6:2] == 5'h00) && (ba[1:0] == 2'b00);
        ainf8  = (ba[6:2] == 5'h1F) && (ba[1:0] == 2'b00);
        anan8  = (ba[6:2] == 5'h1F) && (ba[1:0] != 2'b00);
        asnan8 = anan8 && !ba[1];
        asig4  = (ba[6:2] == 5'h00) ? {2'b00, ba[1:0]} : {2'b01, ba[1:0]};
        aexp6  = (ba[6:2] == 5'h00) ? -6'sd16 : ($signed({1'b0, ba[6:2]}) - 6'sd17);
      end else begin
        az8    = (ba[6:3] == 4'h0) && (ba[2:0] == 3'h0);
        ainf8  = 1'b0;
        anan8  = (ba[6:3] == 4'hF) && (ba[2:0] == 3'h7);
        asnan8 = 1'b0; // E4M3 single NaN is quiet
        asig4  = (ba[6:3] == 4'h0) ? {1'b0, ba[2:0]} : {1'b1, ba[2:0]};
        aexp6  = (ba[6:3] == 4'h0) ? -6'sd9 : ($signed({2'b00, ba[6:3]}) - 6'sd10);
      end

      if (b_is_e5m2) begin
        bz8    = (bb[6:2] == 5'h00) && (bb[1:0] == 2'b00);
        binf8  = (bb[6:2] == 5'h1F) && (bb[1:0] == 2'b00);
        bnan8  = (bb[6:2] == 5'h1F) && (bb[1:0] != 2'b00);
        bsnan8 = bnan8 && !bb[1];
        bsig4  = (bb[6:2] == 5'h00) ? {2'b00, bb[1:0]} : {2'b01, bb[1:0]};
        bexp6  = (bb[6:2] == 5'h00) ? -6'sd16 : ($signed({1'b0, bb[6:2]}) - 6'sd17);
      end else begin
        bz8    = (bb[6:3] == 4'h0) && (bb[2:0] == 3'h0);
        binf8  = 1'b0;
        bnan8  = (bb[6:3] == 4'hF) && (bb[2:0] == 3'h7);
        bsnan8 = 1'b0;
        bsig4  = (bb[6:3] == 4'h0) ? {1'b0, bb[2:0]} : {1'b1, bb[2:0]};
        bexp6  = (bb[6:3] == 4'h0) ? -6'sd9 : ($signed({2'b00, bb[6:3]}) - 6'sd10);
      end

      c1_fp8_psgn[i]  = sa8 ^ sb8;
      c1_fp8_pnv[i]   = asnan8 || bsnan8 || (ainf8 && bz8) || (az8 && binf8);
      c1_fp8_pnan[i]  = anan8 || bnan8 || (ainf8 && bz8) || (az8 && binf8);
      c1_fp8_ppinf[i] = !c1_fp8_pnan[i] && (ainf8 || binf8) && !c1_fp8_psgn[i];
      c1_fp8_pninf[i] = !c1_fp8_pnan[i] && (ainf8 || binf8) &&  c1_fp8_psgn[i];
      c1_fp8_pnzero[i]= !c1_fp8_pnan[i] && !(ainf8 || binf8) && (az8 || bz8) && c1_fp8_psgn[i];

      pexp7 = $signed({aexp6[5], aexp6}) + $signed({bexp6[5], bexp6});
      if (c1_fp8_pnan[i] || ainf8 || binf8 || az8 || bz8) begin
        c1_fp8_psig[i] = 8'd0;
        c1_fp8_ksh[i]  = 6'd0;
      end else begin
        c1_fp8_psig[i] = {4'b0, asig4} * {4'b0, bsig4};
        c1_fp8_ksh[i]  = 6'(pexp7 + 7'sd32);
      end
    end

    // ---- 8-way FP4 E2M1 decode, multiply & exact sum ----
    c1_fp4_sum    = 12'sd0;
    fp4_nzero_vec = 8'h00;
    for (int i = 0; i < 8; i++) begin
      na      = s0_src0[4*i +: 4];
      nb      = s0_src1[4*i +: 4];
      mag_a4  = e2m1_mag2(na[2:0]);
      mag_b4  = e2m1_mag2(nb[2:0]);
      psgn4   = na[3] ^ nb[3];
      pzero4  = (na[2:0] == 3'b000) || (nb[2:0] == 3'b000);
      pmag8   = {4'b0, mag_a4} * {4'b0, mag_b4};
      pterm12 = psgn4 ? -$signed({4'b0000, pmag8}) : $signed({4'b0000, pmag8});
      c1_fp4_sum       = c1_fp4_sum + pterm12;
      fp4_nzero_vec[i] = pzero4 && psgn4;
    end
    c1_fp4_all_nzero = &fp4_nzero_vec;

    // ---- 2-way BF16 / FP16 decode & multiply ----
    for (int i = 0; i < 2; i++) begin
      ha   = s0_src0[16*i +: 16];
      hb   = s0_src1[16*i +: 16];
      sa16 = ha[15];
      sb16 = hb[15];

      if (is_fp16_fmt) begin
        az16    = (ha[14:10] == 5'h00) && (ha[9:0] == 10'h0);
        ainf16  = (ha[14:10] == 5'h1F) && (ha[9:0] == 10'h0);
        anan16  = (ha[14:10] == 5'h1F) && (ha[9:0] != 10'h0);
        asnan16 = anan16 && !ha[9];
        asig11  = (ha[14:10] == 5'h00) ? {1'b0, ha[9:0]} : {1'b1, ha[9:0]};
        aexp10  = (ha[14:10] == 5'h00) ? -10'sd14 : ($signed({5'b0, ha[14:10]}) - 10'sd15);

        bz16    = (hb[14:10] == 5'h00) && (hb[9:0] == 10'h0);
        binf16  = (hb[14:10] == 5'h1F) && (hb[9:0] == 10'h0);
        bnan16  = (hb[14:10] == 5'h1F) && (hb[9:0] != 10'h0);
        bsnan16 = bnan16 && !hb[9];
        bsig11  = (hb[14:10] == 5'h00) ? {1'b0, hb[9:0]} : {1'b1, hb[9:0]};
        bexp10  = (hb[14:10] == 5'h00) ? -10'sd14 : ($signed({5'b0, hb[14:10]}) - 10'sd15);
      end else begin
        // BF16: left-align 8-bit significand into 11 bits ({sig8, 3'b0}).
        az16    = (ha[14:7] == 8'h00) && (ha[6:0] == 7'h0);
        ainf16  = (ha[14:7] == 8'hFF) && (ha[6:0] == 7'h0);
        anan16  = (ha[14:7] == 8'hFF) && (ha[6:0] != 7'h0);
        asnan16 = anan16 && !ha[6];
        asig11  = (ha[14:7] == 8'h00) ? {1'b0, ha[6:0], 3'b000} : {1'b1, ha[6:0], 3'b000};
        aexp10  = (ha[14:7] == 8'h00) ? -10'sd126 : ($signed({2'b00, ha[14:7]}) - 10'sd127);

        bz16    = (hb[14:7] == 8'h00) && (hb[6:0] == 7'h0);
        binf16  = (hb[14:7] == 8'hFF) && (hb[6:0] == 7'h0);
        bnan16  = (hb[14:7] == 8'hFF) && (hb[6:0] != 7'h0);
        bsnan16 = bnan16 && !hb[6];
        bsig11  = (hb[14:7] == 8'h00) ? {1'b0, hb[6:0], 3'b000} : {1'b1, hb[6:0], 3'b000};
        bexp10  = (hb[14:7] == 8'h00) ? -10'sd126 : ($signed({2'b00, hb[14:7]}) - 10'sd127);
      end

      c1_f16_psgn[i]  = sa16 ^ sb16;
      c1_f16_pnv[i]   = asnan16 || bsnan16 || (ainf16 && bz16) || (az16 && binf16);
      c1_f16_pnan[i]  = anan16 || bnan16 || (ainf16 && bz16) || (az16 && binf16);
      c1_f16_ppinf[i] = !c1_f16_pnan[i] && (ainf16 || binf16) && !c1_f16_psgn[i];
      c1_f16_pninf[i] = !c1_f16_pnan[i] && (ainf16 || binf16) &&  c1_f16_psgn[i];
      c1_f16_pzero[i] = !c1_f16_pnan[i] && !(ainf16 || binf16) && (az16 || bz16);
      c1_f16_pnzero[i]= c1_f16_pzero[i] && c1_f16_psgn[i];

      if (c1_f16_pnan[i] || ainf16 || binf16 || az16 || bz16) begin
        c1_f16_psig[i] = 22'd0;
        c1_f16_pexp[i] = 11'sd0;
      end else begin
        c1_f16_psig[i] = {11'b0, asig11} * {11'b0, bsig11};
        c1_f16_pexp[i] = $signed({aexp10[9], aexp10}) + $signed({bexp10[9], bexp10});
      end
    end
  end

  // Stage 1 Registers
  logic        s1_valid;
  logic [3:0]  s1_tag;
  logic [31:0] s1_vd;
  logic        s1_zero_acc;
  logic        s1_exec_mask0;
  logic        s1_invalid_mode;
  logic        s1_is_fp4;
  logic        s1_is_fp16_mode;
  logic        s1_scale_nan;
  logic signed [10:0] s1_scale_exp;

  logic [7:0]  s1_fp8_psig  [0:3];
  logic [5:0]  s1_fp8_ksh   [0:3];
  logic        s1_fp8_psgn  [0:3];
  logic [3:0]  s1_fp8_pnan;
  logic [3:0]  s1_fp8_pnv;
  logic [3:0]  s1_fp8_ppinf;
  logic [3:0]  s1_fp8_pninf;
  logic [3:0]  s1_fp8_pnzero;

  logic signed [11:0] s1_fp4_sum;
  logic        s1_fp4_all_nzero;

  logic [21:0] s1_f16_psig  [0:1];
  logic signed [10:0] s1_f16_pexp [0:1];
  logic        s1_f16_psgn  [0:1];
  logic [1:0]  s1_f16_pnan;
  logic [1:0]  s1_f16_pnv;
  logic [1:0]  s1_f16_ppinf;
  logic [1:0]  s1_f16_pninf;
  logic [1:0]  s1_f16_pzero;
  logic [1:0]  s1_f16_pnzero;

  always_ff @(posedge clock) begin
    if (reset) begin
      s1_valid         <= 1'b0;
      s1_tag           <= 4'h0;
      s1_vd            <= 32'h0;
      s1_zero_acc      <= 1'b0;
      s1_exec_mask0    <= 1'b0;
      s1_invalid_mode  <= 1'b0;
      s1_is_fp4        <= 1'b0;
      s1_is_fp16_mode  <= 1'b0;
      s1_scale_nan     <= 1'b0;
      s1_scale_exp     <= 11'sd0;
      for (int i = 0; i < 4; i++) begin
        s1_fp8_psig[i] <= 8'd0;
        s1_fp8_ksh[i]  <= 6'd0;
        s1_fp8_psgn[i] <= 1'b0;
      end
      s1_fp8_pnan      <= 4'h0;
      s1_fp8_pnv       <= 4'h0;
      s1_fp8_ppinf     <= 4'h0;
      s1_fp8_pninf     <= 4'h0;
      s1_fp8_pnzero    <= 4'h0;
      s1_fp4_sum       <= 12'sd0;
      s1_fp4_all_nzero <= 1'b0;
      for (int i = 0; i < 2; i++) begin
        s1_f16_psig[i] <= 22'd0;
        s1_f16_pexp[i] <= 11'sd0;
        s1_f16_psgn[i] <= 1'b0;
      end
      s1_f16_pnan      <= 2'b00;
      s1_f16_pnv       <= 2'b00;
      s1_f16_ppinf     <= 2'b00;
      s1_f16_pninf     <= 2'b00;
      s1_f16_pzero     <= 2'b00;
      s1_f16_pnzero    <= 2'b00;
    end else if (pipe_en) begin
      s1_valid <= s0_valid;
      if (s0_valid) begin
        s1_tag           <= s0_tag;
        s1_vd            <= s0_src2;
        s1_zero_acc      <= s0_zero_acc;
        s1_exec_mask0    <= s0_exec_mask0;
        s1_invalid_mode  <= c1_invalid_mode;
        s1_is_fp4        <= c1_is_fp4;
        s1_is_fp16_mode  <= c1_is_fp16_mode;
        s1_scale_nan     <= c1_scale_nan;
        s1_scale_exp     <= c1_scale_exp;
        for (int i = 0; i < 4; i++) begin
          s1_fp8_psig[i] <= c1_fp8_psig[i];
          s1_fp8_ksh[i]  <= c1_fp8_ksh[i];
          s1_fp8_psgn[i] <= c1_fp8_psgn[i];
        end
        s1_fp8_pnan      <= c1_fp8_pnan;
        s1_fp8_pnv       <= c1_fp8_pnv;
        s1_fp8_ppinf     <= c1_fp8_ppinf;
        s1_fp8_pninf     <= c1_fp8_pninf;
        s1_fp8_pnzero    <= c1_fp8_pnzero;
        s1_fp4_sum       <= c1_fp4_sum;
        s1_fp4_all_nzero <= c1_fp4_all_nzero;
        for (int i = 0; i < 2; i++) begin
          s1_f16_psig[i] <= c1_f16_psig[i];
          s1_f16_pexp[i] <= c1_f16_pexp[i];
          s1_f16_psgn[i] <= c1_f16_psgn[i];
        end
        s1_f16_pnan      <= c1_f16_pnan;
        s1_f16_pnv       <= c1_f16_pnv;
        s1_f16_ppinf     <= c1_f16_ppinf;
        s1_f16_pninf     <= c1_f16_pninf;
        s1_f16_pzero     <= c1_f16_pzero;
        s1_f16_pnzero    <= c1_f16_pnzero;
      end
    end
  end

  // ==========================================================================
  // Stage 1 Combinational -> Stage 2 Registers (T+2 -> T+3):
  //   Exact 67-bit Kulisch Accumulation (FP8/FP4) &
  //   Exact 30-bit 2-Term Aligned Addition with Sticky (BF16/FP16)
  // ==========================================================================
  logic signed [66:0] c2_kulisch_sum;
  logic               c2_kulisch_all_nzero;
  logic [29:0]        c2_f16_sum30;
  logic               c2_f16_sum_sign;
  logic signed [10:0] c2_f16_sum_exp;
  logic               c2_dot_nan;
  logic               c2_dot_nv;
  logic               c2_dot_inf;
  logic               c2_dot_inf_sign;

  always_comb begin
    logic [66:0]        u_term;
    logic signed [66:0] s_term [0:3];
    logic signed [66:0] k_fp8, k_fp4;
    logic               any_nan, any_pinf, any_ninf, inf_conflict, any_nv;

    logic [4:0]         lz0, lz1;
    logic [21:0]        nsig0, nsig1, sig_big, sig_sml;
    logic signed [10:0] nexp0, nexp1, exp_big, exp_sml, diff11;
    logic               p0_ge_p1, sgn_big, sgn_sml, eff_sub;
    logic [55:0]        sml_wide56, sh56;
    logic [27:0]        sml_shifted28;
    logic               sml_sticky;
    logic [29:0]        big_ext30, sml_ext30;

    // ---- Kulisch 67-bit exact sum for FP8 & FP4 ----
    for (int i = 0; i < 4; i++) begin
      u_term    = {59'b0, s1_fp8_psig[i]} << s1_fp8_ksh[i];
      s_term[i] = s1_fp8_psgn[i] ? -$signed(u_term) : $signed(u_term);
    end
    k_fp8 = s_term[0] + s_term[1] + s_term[2] + s_term[3];
    k_fp4 = {{25{s1_fp4_sum[11]}}, s1_fp4_sum, 30'b0};

    c2_kulisch_sum       = s1_is_fp4 ? k_fp4 : k_fp8;
    c2_kulisch_all_nzero = s1_is_fp4 ? s1_fp4_all_nzero : (&s1_fp8_pnzero);

    // ---- 2-way BF16 / FP16 exact aligned sum ----
    lz0   = lzc22(s1_f16_psig[0]);
    lz1   = lzc22(s1_f16_psig[1]);
    nsig0 = s1_f16_psig[0] << lz0;
    nsig1 = s1_f16_psig[1] << lz1;
    nexp0 = s1_f16_pexp[0] + 11'sd1 - $signed({6'b0, lz0});
    nexp1 = s1_f16_pexp[1] + 11'sd1 - $signed({6'b0, lz1});

    p0_ge_p1      = (nexp0 > nexp1) || ((nexp0 == nexp1) && (nsig0 >= nsig1));
    exp_big       = p0_ge_p1 ? nexp0 : nexp1;
    exp_sml       = p0_ge_p1 ? nexp1 : nexp0;
    sig_big       = p0_ge_p1 ? nsig0 : nsig1;
    sig_sml       = p0_ge_p1 ? nsig1 : nsig0;
    sgn_big       = p0_ge_p1 ? s1_f16_psgn[0] : s1_f16_psgn[1];
    sgn_sml       = p0_ge_p1 ? s1_f16_psgn[1] : s1_f16_psgn[0];
    eff_sub       = sgn_big ^ sgn_sml;
    diff11        = exp_big - exp_sml;
    sml_wide56    = {sig_sml, 6'b000000, 28'b0};
    sh56          = 56'b0;
    sml_shifted28 = 28'b0;
    sml_sticky    = 1'b0;
    big_ext30     = 30'b0;
    sml_ext30     = 30'b0;

    if (s1_f16_pzero[0] && s1_f16_pzero[1]) begin
      c2_f16_sum30    = 30'd0;
      c2_f16_sum_sign = s1_f16_pnzero[0] && s1_f16_pnzero[1];
      c2_f16_sum_exp  = 11'sd0;
    end else if (s1_f16_pzero[0]) begin
      c2_f16_sum30    = {1'b0, nsig1, 7'b0};
      c2_f16_sum_sign = s1_f16_psgn[1];
      c2_f16_sum_exp  = nexp1;
    end else if (s1_f16_pzero[1]) begin
      c2_f16_sum30    = {1'b0, nsig0, 7'b0};
      c2_f16_sum_sign = s1_f16_psgn[0];
      c2_f16_sum_exp  = nexp0;
    end else begin
      if (diff11 >= 11'sd28) begin
        sml_shifted28 = 28'd0;
        sml_sticky    = 1'b1; // sig_sml is nonzero
      end else begin
        sh56          = sml_wide56 >> diff11[4:0];
        sml_shifted28 = sh56[55:28];
        sml_sticky    = |sh56[27:0];
      end
      big_ext30      = {1'b0, sig_big, 7'b0};
      sml_ext30      = {1'b0, sml_shifted28, sml_sticky};
      c2_f16_sum30   = eff_sub ? (big_ext30 - sml_ext30) : (big_ext30 + sml_ext30);
      c2_f16_sum_sign= (c2_f16_sum30 == 30'd0) ? 1'b0 : sgn_big;
      c2_f16_sum_exp = exp_big;
    end

    // ---- Aggregate special flags across active lanes ----
    if (s1_is_fp4) begin
      any_nan  = 1'b0;
      any_nv   = 1'b0;
      any_pinf = 1'b0;
      any_ninf = 1'b0;
    end else if (s1_is_fp16_mode) begin
      any_nan  = |s1_f16_pnan;
      any_nv   = |s1_f16_pnv;
      any_pinf = |s1_f16_ppinf;
      any_ninf = |s1_f16_pninf;
    end else begin
      any_nan  = |s1_fp8_pnan;
      any_nv   = |s1_fp8_pnv;
      any_pinf = |s1_fp8_ppinf;
      any_ninf = |s1_fp8_pninf;
    end

    inf_conflict    = any_pinf && any_ninf;
    c2_dot_nv       = any_nv || inf_conflict;
    c2_dot_nan      = any_nan || inf_conflict;
    c2_dot_inf      = !c2_dot_nan && (any_pinf || any_ninf);
    c2_dot_inf_sign = any_ninf;
  end

  // Stage 2 Registers
  logic               s2_valid;
  logic [3:0]         s2_tag;
  logic [31:0]        s2_vd;
  logic               s2_zero_acc;
  logic               s2_exec_mask0;
  logic               s2_invalid_mode;
  logic               s2_is_fp16_mode;
  logic               s2_scale_nan;
  logic signed [10:0] s2_scale_exp;
  logic signed [66:0] s2_kulisch_sum;
  logic               s2_kulisch_all_nzero;
  logic [29:0]        s2_f16_sum30;
  logic               s2_f16_sum_sign;
  logic signed [10:0] s2_f16_sum_exp;
  logic               s2_dot_nan;
  logic               s2_dot_nv;
  logic               s2_dot_inf;
  logic               s2_dot_inf_sign;

  always_ff @(posedge clock) begin
    if (reset) begin
      s2_valid             <= 1'b0;
      s2_tag               <= 4'h0;
      s2_vd                <= 32'h0;
      s2_zero_acc          <= 1'b0;
      s2_exec_mask0        <= 1'b0;
      s2_invalid_mode      <= 1'b0;
      s2_is_fp16_mode      <= 1'b0;
      s2_scale_nan         <= 1'b0;
      s2_scale_exp         <= 11'sd0;
      s2_kulisch_sum       <= 67'sd0;
      s2_kulisch_all_nzero <= 1'b0;
      s2_f16_sum30         <= 30'd0;
      s2_f16_sum_sign      <= 1'b0;
      s2_f16_sum_exp       <= 11'sd0;
      s2_dot_nan           <= 1'b0;
      s2_dot_nv            <= 1'b0;
      s2_dot_inf           <= 1'b0;
      s2_dot_inf_sign      <= 1'b0;
    end else if (pipe_en) begin
      s2_valid <= s1_valid;
      if (s1_valid) begin
        s2_tag               <= s1_tag;
        s2_vd                <= s1_vd;
        s2_zero_acc          <= s1_zero_acc;
        s2_exec_mask0        <= s1_exec_mask0;
        s2_invalid_mode      <= s1_invalid_mode;
        s2_is_fp16_mode      <= s1_is_fp16_mode;
        s2_scale_nan         <= s1_scale_nan;
        s2_scale_exp         <= s1_scale_exp;
        s2_kulisch_sum       <= c2_kulisch_sum;
        s2_kulisch_all_nzero <= c2_kulisch_all_nzero;
        s2_f16_sum30         <= c2_f16_sum30;
        s2_f16_sum_sign      <= c2_f16_sum_sign;
        s2_f16_sum_exp       <= c2_f16_sum_exp;
        s2_dot_nan           <= c2_dot_nan;
        s2_dot_nv            <= c2_dot_nv;
        s2_dot_inf           <= c2_dot_inf;
        s2_dot_inf_sign      <= c2_dot_inf_sign;
      end
    end
  end

  // ==========================================================================
  // Stage 2 Combinational -> Stage 3 Registers (T+3 -> T+4):
  //   Unified Normalization (LZC66 / LZC30) + Unbounded Scale Exponent Add
  // ==========================================================================
  logic               c3_dot_is_zero;
  logic               c3_dot_sign;
  logic signed [10:0] c3_scaled_exp;
  logic [23:0]        c3_sig24;
  logic               c3_guard;
  logic               c3_sticky;

  always_comb begin
    logic signed [66:0] k_abs;
    logic [65:0]        k_mag66, k_norm66;
    logic [6:0]         k_lz;
    logic [4:0]         f16_lz;
    logic [29:0]        f16_norm30;
    logic signed [10:0] dot_exp;
    logic               _unused_s3;

    k_abs      = s2_kulisch_sum[66] ? -s2_kulisch_sum : s2_kulisch_sum;
    k_mag66    = k_abs[65:0];
    _unused_s3 = k_abs[66];
    k_lz       = lzc66(k_mag66);
    k_norm66   = k_mag66 << k_lz;

    f16_lz     = lzc30(s2_f16_sum30);
    f16_norm30 = s2_f16_sum30 << f16_lz;

    if (s2_is_fp16_mode) begin
      if (s2_f16_sum30 == 30'd0) begin
        c3_dot_is_zero = 1'b1;
        c3_dot_sign    = s2_f16_sum_sign;
        dot_exp        = 11'sd0;
        c3_sig24       = 24'd0;
        c3_guard       = 1'b0;
        c3_sticky      = 1'b0;
      end else begin
        c3_dot_is_zero = 1'b0;
        c3_dot_sign    = s2_f16_sum_sign;
        dot_exp        = s2_f16_sum_exp + 11'sd1 - $signed({6'b0, f16_lz});
        c3_sig24       = f16_norm30[29:6];
        c3_guard       = f16_norm30[5];
        c3_sticky      = |f16_norm30[4:0];
      end
    end else begin
      if (s2_kulisch_sum == 67'sd0) begin
        c3_dot_is_zero = 1'b1;
        c3_dot_sign    = s2_kulisch_all_nzero;
        dot_exp        = 11'sd0;
        c3_sig24       = 24'd0;
        c3_guard       = 1'b0;
        c3_sticky      = 1'b0;
      end else begin
        c3_dot_is_zero = 1'b0;
        c3_dot_sign    = s2_kulisch_sum[66];
        dot_exp        = 11'sd33 - $signed({4'b0, k_lz});
        c3_sig24       = k_norm66[65:42];
        c3_guard       = k_norm66[41];
        c3_sticky      = |k_norm66[40:0];
      end
    end

    c3_scaled_exp = dot_exp + s2_scale_exp;
  end

  // Stage 3 Registers
  logic               s3_valid;
  logic [3:0]         s3_tag;
  logic [31:0]        s3_vd;
  logic               s3_zero_acc;
  logic               s3_exec_mask0;
  logic               s3_invalid_mode;
  logic               s3_scale_nan;
  logic               s3_dot_nan;
  logic               s3_dot_nv;
  logic               s3_dot_inf;
  logic               s3_dot_inf_sign;
  logic               s3_dot_is_zero;
  logic               s3_dot_sign;
  logic signed [10:0] s3_scaled_exp;
  logic [23:0]        s3_sig24;
  logic               s3_guard;
  logic               s3_sticky;

  always_ff @(posedge clock) begin
    if (reset) begin
      s3_valid        <= 1'b0;
      s3_tag          <= 4'h0;
      s3_vd           <= 32'h0;
      s3_zero_acc     <= 1'b0;
      s3_exec_mask0   <= 1'b0;
      s3_invalid_mode <= 1'b0;
      s3_scale_nan    <= 1'b0;
      s3_dot_nan      <= 1'b0;
      s3_dot_nv       <= 1'b0;
      s3_dot_inf      <= 1'b0;
      s3_dot_inf_sign <= 1'b0;
      s3_dot_is_zero  <= 1'b0;
      s3_dot_sign     <= 1'b0;
      s3_scaled_exp   <= 11'sd0;
      s3_sig24        <= 24'd0;
      s3_guard        <= 1'b0;
      s3_sticky       <= 1'b0;
    end else if (pipe_en) begin
      s3_valid <= s2_valid;
      if (s2_valid) begin
        s3_tag          <= s2_tag;
        s3_vd           <= s2_vd;
        s3_zero_acc     <= s2_zero_acc;
        s3_exec_mask0   <= s2_exec_mask0;
        s3_invalid_mode <= s2_invalid_mode;
        s3_scale_nan    <= s2_scale_nan;
        s3_dot_nan      <= s2_dot_nan;
        s3_dot_nv       <= s2_dot_nv;
        s3_dot_inf      <= s2_dot_inf;
        s3_dot_inf_sign <= s2_dot_inf_sign;
        s3_dot_is_zero  <= c3_dot_is_zero;
        s3_dot_sign     <= c3_dot_sign;
        s3_scaled_exp   <= c3_scaled_exp;
        s3_sig24        <= c3_sig24;
        s3_guard        <= c3_guard;
        s3_sticky       <= c3_sticky;
      end
    end
  end

  // ==========================================================================
  // Stage 3 Combinational -> Stage 4 Registers (T+4 -> T+5):
  //   IEEE-754 Binary32 RNE Pack (`scaled_dot_fp32`, tininess after rounding)
  // ==========================================================================
  logic [31:0] c4_scaled_dot;
  logic [4:0]  c4_scaled_flags;

  always_comb begin
    logic               rup, inexact;
    logic [24:0]        sig25;
    logic signed [10:0] final_exp, sub_shift;
    logic [22:0]        final_mant;
    logic [7:0]         biased_exp;

    logic [49:0]        sub_wide50, sub_sh50;
    logic [22:0]        sub_mant;
    logic               sub_guard, sub_sticky, sub_rup, sub_inexact, tiny_after_rnd;
    logic [23:0]        sub_mant_inc;
    logic               _unused_s4;

    rup            = 1'b0;
    inexact        = 1'b0;
    sig25          = 25'd0;
    final_exp      = 11'sd0;
    final_mant     = 23'd0;
    biased_exp     = 8'd0;
    sub_shift      = 11'sd0;
    sub_wide50     = 50'd0;
    sub_sh50       = 50'd0;
    sub_mant       = 23'd0;
    sub_guard      = 1'b0;
    sub_sticky     = 1'b0;
    sub_rup        = 1'b0;
    sub_inexact    = 1'b0;
    sub_mant_inc   = 24'd0;
    tiny_after_rnd = 1'b0;

    if (s3_invalid_mode) begin
      c4_scaled_dot   = FP32_QNAN;
      c4_scaled_flags = 5'b10000; // NV=1
    end else if (s3_dot_nan || s3_scale_nan) begin
      c4_scaled_dot   = FP32_QNAN;
      c4_scaled_flags = {s3_dot_nv, 4'b0000};
    end else if (s3_dot_inf) begin
      c4_scaled_dot   = {s3_dot_inf_sign, 8'hFF, 23'h0};
      c4_scaled_flags = 5'b00000;
    end else if (s3_dot_is_zero) begin
      c4_scaled_dot   = {s3_dot_sign, 31'h0};
      c4_scaled_flags = 5'b00000;
    end else if (s3_scaled_exp >= -11'sd126) begin
      // Normal (or overflow) regime.
      rup     = s3_guard && (s3_sig24[0] || s3_sticky);
      inexact = s3_guard || s3_sticky;
      sig25   = {1'b0, s3_sig24} + {24'b0, rup};
      if (sig25[24]) begin
        final_exp  = s3_scaled_exp + 11'sd1;
        final_mant = 23'h0;
      end else begin
        final_exp  = s3_scaled_exp;
        final_mant = sig25[22:0];
      end
      if (final_exp > 11'sd127) begin
        c4_scaled_dot   = {s3_dot_sign, 8'hFF, 23'h0};
        c4_scaled_flags = 5'b00101; // OF | NX
      end else begin
        biased_exp      = 8'(final_exp + 11'sd127);
        c4_scaled_dot   = {s3_dot_sign, biased_exp, final_mant};
        c4_scaled_flags = {4'b0000, inexact};
      end
    end else begin
      // Subnormal / underflow regime (`s3_scaled_exp < -126`).
      sub_shift  = -11'sd126 - s3_scaled_exp; // >= 1
      sub_wide50 = {s3_sig24, s3_guard, 25'b0};
      if (sub_shift >= 11'sd25) begin
        sub_mant   = 23'd0;
        sub_guard  = 1'b0;
        sub_sticky = 1'b1; // s3_sig24 != 0
      end else begin
        sub_sh50   = sub_wide50 >> sub_shift[4:0];
        sub_mant   = sub_sh50[48:26];
        sub_guard  = sub_sh50[25];
        sub_sticky = (|sub_sh50[24:0]) || s3_sticky;
      end

      sub_rup      = sub_guard && (sub_mant[0] || sub_sticky);
      sub_inexact  = sub_guard || sub_sticky;
      sub_mant_inc = {1'b0, sub_mant} + {23'b0, sub_rup};

      if (sub_mant_inc[23]) begin
        // Carried up to smallest normal 2^(-126).
        // Under IEEE-754 / RISC-V tininess AFTER rounding:
        // only possible when s3_scaled_exp == -127 and s3_sig24 == 24'hFFFFFF;
        // unbounded 24-bit RNE reaches 2^(-126) iff s3_guard == 1.
        tiny_after_rnd  = !s3_guard;
        c4_scaled_dot   = {s3_dot_sign, 8'h01, 23'h0};
        c4_scaled_flags = {3'b000, tiny_after_rnd && sub_inexact, sub_inexact};
      end else begin
        c4_scaled_dot   = {s3_dot_sign, 8'h00, sub_mant_inc[22:0]};
        c4_scaled_flags = {3'b000, sub_inexact, sub_inexact}; // UF | NX when inexact
      end
    end
    _unused_s4 = &{1'b0, sig25[23], sub_sh50[49]};
  end

  // Stage 4 Registers
  logic        s4_valid;
  logic [3:0]  s4_tag;
  logic [31:0] s4_vd;
  logic        s4_zero_acc;
  logic        s4_exec_mask0;
  logic        s4_invalid_mode;
  logic [31:0] s4_scaled_dot;
  logic [4:0]  s4_scaled_flags;

  always_ff @(posedge clock) begin
    if (reset) begin
      s4_valid        <= 1'b0;
      s4_tag          <= 4'h0;
      s4_vd           <= 32'h0;
      s4_zero_acc     <= 1'b0;
      s4_exec_mask0   <= 1'b0;
      s4_invalid_mode <= 1'b0;
      s4_scaled_dot   <= 32'h0;
      s4_scaled_flags <= 5'b0;
    end else if (pipe_en) begin
      s4_valid <= s3_valid;
      if (s3_valid) begin
        s4_tag          <= s3_tag;
        s4_vd           <= s3_vd;
        s4_zero_acc     <= s3_zero_acc;
        s4_exec_mask0   <= s3_exec_mask0;
        s4_invalid_mode <= s3_invalid_mode;
        s4_scaled_dot   <= c4_scaled_dot;
        s4_scaled_flags <= c4_scaled_flags;
      end
    end
  end

  // ==========================================================================
  // Stage 4 Combinational -> responseIO Output Registers (T+5):
  //   IEEE-754 Binary32 RNE Accumulate (`vd + scaled_dot_fp32`) & Flag Gating
  // ==========================================================================
  logic [36:0] c5_add_pack;
  logic [31:0] c5_final_data;
  logic [4:0]  c5_final_flags;

  always_comb begin
    c5_add_pack = fp32_add_rne(s4_vd, s4_scaled_dot);
    if (s4_invalid_mode || s4_zero_acc) begin
      c5_final_data  = s4_scaled_dot;
      c5_final_flags = s4_scaled_flags;
    end else begin
      c5_final_data  = c5_add_pack[31:0];
      c5_final_flags = s4_scaled_flags | c5_add_pack[36:32];
    end
  end

  always_ff @(posedge clock) begin
    if (reset) begin
      responseIO_valid               <= 1'b0;
      responseIO_bits_tag            <= 4'h0;
      responseIO_bits_data           <= 32'h0;
      responseIO_bits_exceptionFlags <= 5'b0;
    end else if (pipe_en) begin
      responseIO_valid <= s4_valid;
      if (s4_valid) begin
        responseIO_bits_tag            <= s4_tag;
        responseIO_bits_data           <= c5_final_data;
        responseIO_bits_exceptionFlags <= s4_exec_mask0 ? c5_final_flags : 5'b0;
      end
    end
  end

endmodule
