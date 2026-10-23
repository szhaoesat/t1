// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 FACT Lab
//
// LaneEfma.sv — hand-written body for the Chisel-declared FixedIOExtModule
// `org.chipsalliance.t1.rtl.LaneEfma` (interface in t1/src/LaneEfma.scala,
// instantiated from LaneEfmaVFU).
//
// It drives the vendored EFMA nonlinear IP (`nl_nonlinear`, FMT=1 -> FP32).
// Each accepted request supplies a complete configuration:
//   p = alpha' * vs2 + beta * log2(abs(vs1)) + gamma'
//   E-mode: y = (sign_passthru ? sign(vs1) : +1) * 2^p + c
//   L-mode: y = p + c
// CTRL[1]=mode (0:E, 1:L), CTRL[0]=sign_passthru; CTRL[31:2] reserved.
// ALPHA[26:0]/BETA[23:0]/GAMMA[15:0] are signed Q3.24/Q4.20/Q6.10;
// C is an IEEE FP32 additive term. SCALE is reserved (no arithmetic effect).
// Defaults: CTRL=1, ALPHA=24204406 (log2(e)), BETA=1<<20, GAMMA=C=SCALE=0
// preserve y = exp(vs2) * vs1, including the sign of vs1.
//
// Operand mapping (this is the part that is easy to get backwards): the T1 lane
// fills `src(0)` from the instruction's *vs1* field and `src(1)` from *vs2*
// (LaneStage1: `src := (vs1 read, vs2 read, vd read)`), so
//   src_0 = vs1 = multiplier -> nl.b,      src_1 = vs2 = exponent -> nl.a,
// exactly as wukong_rvv's rvv_backend_eml.sv drives the same IP
// (`.a(vs2_data)`, `.b(vs1_data)`).
//
// Timing: T1 assumes a *fixed* latency (`connectDecoupledWithShifter(latency)`)
// and VectorFunctionUnit.scala declares LaneEfmaParam(32, 6), so the response
// must be valid exactly 6 cycles after the accepting edge of requestIO:
//   T+1  : registered request drives the IP's in_valid (sources held in regs)
//   T+5  : IP out_valid (nl_nonlinear FP32 transaction latency = 4)
//   T+6  : registered response
// One request is in flight at a time, matching the fork's EFMA unit (`busy`).

module LaneEfma (
  input  logic        clock,
  input  logic        reset,                   // T1 reset: active HIGH
  output logic        requestIO_ready,
  input  logic        requestIO_valid,
  input  logic [3:0]  requestIO_bits_tag,
  input  logic [31:0] requestIO_bits_src_0,    // vs1: multiplier operand -> nl.b
  input  logic [31:0] requestIO_bits_src_1,    // vs2: exponent operand  -> nl.a
  input  logic [3:0]  requestIO_bits_opcode,
  input  logic [3:0]  requestIO_bits_mask,
  input  logic [31:0] requestIO_bits_efmaCtrl,
  input  logic [31:0] requestIO_bits_efmaAlpha,
  input  logic [31:0] requestIO_bits_efmaBeta,
  input  logic [31:0] requestIO_bits_efmaGamma,
  input  logic [31:0] requestIO_bits_efmaC,
  input  logic [31:0] requestIO_bits_efmaScale,
  input  logic        responseIO_ready,
  output logic        responseIO_valid,
  output logic [3:0]  responseIO_bits_tag,
  output logic [31:0] responseIO_bits_data
);
  import nl_config::*;

  // Hold the entire configuration with the operands. In particular, the IP
  // samples it a cycle after acceptance, so live CSR inputs must not drive it.
  logic [31:0] ctrl_q, alpha_q, beta_q, gamma_q, c_q, scale_q;
  nl_cfg_t cfg;
  assign cfg.alpha_prime   = $signed(alpha_q[ALPHA_W-1:0]);
  assign cfg.beta          = $signed(beta_q[BETA_W-1:0]);
  assign cfg.gamma_prime   = $signed(gamma_q[GAMMA_W-1:0]);
  assign cfg.mode          = ctrl_q[1];
  assign cfg.sign_passthru = ctrl_q[0];

  wire request_fire = requestIO_valid && requestIO_ready;

  logic        busy;             // request accepted / IP in flight / response pending
  logic        launch_d;         // one-cycle in_valid pulse, issued at T+1
  logic [31:0] src0_q, src1_q;   // captured at the accepting edge: src0_q = vs1, src1_q = vs2
  logic [3:0]  tag_q;

  assign requestIO_ready = ~busy && (!responseIO_valid || responseIO_ready);

  // ---- IP ------------------------------------------------------------------
  wire [31:0] ip_result;
  wire        ip_out_valid;

  nl_nonlinear #(.FMT(1)) u_efma (
    .clk       (clock),
    .rst_n     (~reset),
    .a         (src1_q),        // vs2: exponent operand (alpha' * vs2)
    .b         (src0_q),        // vs1: multiplier      (beta * log2(vs1))
    .c         (c_q),
    .cfg       (cfg),
    .in_valid  (launch_d),
    .in_ready  (),
    .result    (ip_result),
    .out_valid (ip_out_valid),
    .overflow  (),
    .underflow ()
  );

  // ---- request register (T -> T+1) and response register (T+5 -> T+6) -------
  always_ff @(posedge clock) begin
    if (reset) begin
      busy                 <= 1'b0;
      launch_d             <= 1'b0;
      src0_q               <= 32'h0;
      src1_q               <= 32'h0;
      tag_q                <= 4'h0;
      ctrl_q               <= 32'h0000_0001;
      alpha_q              <= 32'd24204406;
      beta_q               <= 32'h0010_0000;
      gamma_q              <= 32'h0;
      c_q                  <= 32'h0;
      scale_q              <= 32'h0;
      responseIO_valid     <= 1'b0;
      responseIO_bits_tag  <= 4'h0;
      responseIO_bits_data <= 32'h0;
    end else begin
      launch_d <= request_fire;          // T+1: the IP samples in_valid

      if (request_fire) begin
        src0_q <= requestIO_bits_src_0;
        src1_q <= requestIO_bits_src_1;
        ctrl_q  <= requestIO_bits_efmaCtrl;
        alpha_q <= requestIO_bits_efmaAlpha;
        beta_q  <= requestIO_bits_efmaBeta;
        gamma_q <= requestIO_bits_efmaGamma;
        c_q     <= requestIO_bits_efmaC;
        scale_q <= requestIO_bits_efmaScale;
        tag_q  <= requestIO_bits_tag;
        busy   <= 1'b1;
      end

      if (ip_out_valid) begin            // T+5: result available
        busy                 <= 1'b0;
        responseIO_valid     <= 1'b1;    // T+6: visible to T1
        responseIO_bits_tag  <= tag_q;
        responseIO_bits_data <= ip_result;
      end else if (responseIO_valid && responseIO_ready) begin
        responseIO_valid <= 1'b0;
      end
    end
  end

  // requestIO_bits_opcode / requestIO_bits_mask are unused on purpose: T1 decodes
  // EFMA with a single boolean field (`Decoder.efma`), so every request reaching
  // this VFU is the one custom instruction (`veml.vv`) and the op is fixed.
  // scale_q and ctrl_q[31:2] are retained as reserved configuration storage;
  // they deliberately do not select an undocumented scaling operation.

endmodule
