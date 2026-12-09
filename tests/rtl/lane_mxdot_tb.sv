// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 FACT Lab
//
// Standalone exhaustive self-checking Verilator testbench for LaneMxDot.sv.
//
// Build & run from the T1 source root:
//   python3 tests/rtl/gen_mxdot_vectors.py --out build/lane_mxdot_tb/vectors.hex
//   Command: verilator --binary --timing --assert -Wall --top-module lane_mxdot_tb \
//     --Mdir build/lane_mxdot_tb \
//     t1zaozi/vsrc/mxdot/LaneMxDot.sv tests/rtl/lane_mxdot_tb.sv
//   build/lane_mxdot_tb/Vlane_mxdot_tb +VECTORS=build/lane_mxdot_tb/vectors.hex

module lane_mxdot_tb;
  localparam logic [31:0] FP32_QNAN     = 32'h7FC0_0000;
  localparam logic [31:0] FP32_POS_INF  = 32'h7F80_0000;
  localparam logic [31:0] FP32_NEG_INF  = 32'hFF80_0000;
  localparam logic [31:0] FP32_POS_ZERO = 32'h0000_0000;
  localparam logic [31:0] FP32_NEG_ZERO = 32'h8000_0000;

  localparam logic [4:0] FLG_NONE = 5'b00000;
  localparam logic [4:0] FLG_NX   = 5'b00001;
  localparam logic [4:0] FLG_UF   = 5'b00010;
  localparam logic [4:0] FLG_OF   = 5'b00100;
  localparam logic [4:0] FLG_NV   = 5'b10000;

  // Clock & reset
  logic clock;
  initial begin
    clock = 1'b0;
    forever #5 clock = ~clock;
  end
  logic reset;

  // DUT ports
  logic        requestIO_valid;
  wire         requestIO_ready;
  logic [3:0]  requestIO_bits_tag;
  logic [31:0] requestIO_bits_src_0;
  logic [31:0] requestIO_bits_src_1;
  logic [31:0] requestIO_bits_src_2;
  logic [3:0]  requestIO_bits_opcode;
  logic [3:0]  requestIO_bits_mask;
  logic [3:0]  requestIO_bits_executeMask;
  logic [31:0] requestIO_bits_efmaScale;

  wire         responseIO_valid;
  logic        responseIO_ready;
  wire  [3:0]  responseIO_bits_tag;
  wire  [31:0] responseIO_bits_data;
  wire  [4:0]  responseIO_bits_exceptionFlags;

  LaneMxDot dut (
    .clock                         (clock),
    .reset                         (reset),
    .requestIO_valid               (requestIO_valid),
    .requestIO_ready               (requestIO_ready),
    .requestIO_bits_tag            (requestIO_bits_tag),
    .requestIO_bits_src_0          (requestIO_bits_src_0),
    .requestIO_bits_src_1          (requestIO_bits_src_1),
    .requestIO_bits_src_2          (requestIO_bits_src_2),
    .requestIO_bits_opcode         (requestIO_bits_opcode),
    .requestIO_bits_mask           (requestIO_bits_mask),
    .requestIO_bits_executeMask    (requestIO_bits_executeMask),
    .requestIO_bits_efmaScale      (requestIO_bits_efmaScale),
    .responseIO_valid              (responseIO_valid),
    .responseIO_ready              (responseIO_ready),
    .responseIO_bits_tag           (responseIO_bits_tag),
    .responseIO_bits_data          (responseIO_bits_data),
    .responseIO_bits_exceptionFlags(responseIO_bits_exceptionFlags)
  );

  int total_checked = 0;
  int total_failed  = 0;

  typedef struct packed {
    logic [3:0]  tag;
    logic [3:0]  exec_mask;
    logic [7:0]  exp_flags_pad;
    logic [31:0] src0;
    logic [31:0] src1;
    logic [31:0] src2;
    logic [31:0] efma_scale;
    logic [31:0] exp_data;
  } vec_t;

  function automatic logic [31:0] mk_scale(
    input logic [7:0] sa,
    input logic [7:0] sb,
    input logic [3:0] mode,
    input logic       zero_acc
  );
    return {11'h0, zero_acc, mode, sb, sa};
  endfunction

  task automatic check_result(
    input string       label,
    input logic [3:0]  exp_tag,
    input logic [31:0] exp_data,
    input logic [4:0]  exp_flags
  );
    total_checked++;
    if (responseIO_bits_tag !== exp_tag ||
        responseIO_bits_data !== exp_data ||
        responseIO_bits_exceptionFlags !== exp_flags) begin
      total_failed++;
      $display("FAIL [%s]: got tag=%0h data=%08h flags=%05b | exp tag=%0h data=%08h flags=%05b",
               label,
               responseIO_bits_tag, responseIO_bits_data, responseIO_bits_exceptionFlags,
               exp_tag, exp_data, exp_flags);
      if (total_failed >= 20) $fatal(1, "Too many failures, aborting.");
    end
  endtask

  // Isolated single-transaction test verifying exact 5-cycle fixed latency.
  task automatic run_isolated_latency_case(
    input string       name,
    input logic [3:0]  tag,
    input logic [31:0] s0, s1, s2, scale,
    input logic [3:0]  emask,
    input logic [31:0] exp_data,
    input logic [4:0]  exp_flags
  );
    @(negedge clock);
    if (requestIO_ready !== 1'b1 || responseIO_valid !== 1'b0)
      $fatal(1, "%s: idle precondition failed (ready=%b valid=%b)",
             name, requestIO_ready, responseIO_valid);

    requestIO_valid            = 1'b1;
    requestIO_bits_tag         = tag;
    requestIO_bits_src_0       = s0;
    requestIO_bits_src_1       = s1;
    requestIO_bits_src_2       = s2;
    requestIO_bits_opcode      = 4'hA;
    requestIO_bits_mask        = 4'h5;
    requestIO_bits_executeMask = emask;
    requestIO_bits_efmaScale   = scale;
    responseIO_ready           = 1'b0; // hold at output to inspect stall stability

    @(posedge clock); // Accepting edge T (captures into s0)
    #1;
    if (responseIO_valid !== 1'b0)
      $fatal(1, "%s: responseIO_valid asserted early at T+0", name);

    // T+1..T+5: poison idle inputs and check exact latency = 5 cycles.
    for (int cyc = 1; cyc <= 5; cyc++) begin
      @(negedge clock);
      requestIO_valid            = 1'b0;
      requestIO_bits_tag         = 4'hF;
      requestIO_bits_src_0       = 32'hDEAD_BEEF ^ cyc;
      requestIO_bits_src_1       = 32'hCAFE_BABE ^ cyc;
      requestIO_bits_src_2       = 32'h7F80_0001; // sNaN poison
      requestIO_bits_executeMask = 4'h0;
      requestIO_bits_efmaScale   = 32'h000F_FFFF;

      @(posedge clock);
      #1;
      if (responseIO_valid !== (cyc == 5))
        $fatal(1, "%s: fixed latency mismatch at T+%0d (valid=%b, exp=%b)",
               name, cyc, responseIO_valid, (cyc == 5));
    end

    check_result(name, tag, exp_data, exp_flags);

    // Verify backpressure holds response stable & deasserts requestIO_ready.
    for (int hold = 0; hold < 3; hold++) begin
      if (requestIO_ready !== 1'b0)
        $fatal(1, "%s: requestIO_ready did not drop under output stall", name);
      @(posedge clock);
      #1;
      if (responseIO_valid !== 1'b1 ||
          responseIO_bits_tag !== tag ||
          responseIO_bits_data !== exp_data ||
          responseIO_bits_exceptionFlags !== exp_flags)
        $fatal(1, "%s: response corrupted during backpressure hold %0d", name, hold);
    end

    // Retire response cleanly.
    @(negedge clock);
    responseIO_ready = 1'b1;
    @(posedge clock);
    #1;
    if (responseIO_valid !== 1'b0 || requestIO_ready !== 1'b1)
      $fatal(1, "%s: response failed to retire cleanly", name);
  endtask

  // Stream a queue of vectors through DUT with configurable stress mode:
  //   stress_mode = 0 : full II=1 back-to-back streaming (zero bubbles, ready=1)
  //   stress_mode = 1 : heavy backpressure & input bubbles (LFSR pseudo-random)
  task automatic run_stream(
    input string label,
    input vec_t  vecs[$],
    input int    stress_mode
  );
    int sent = 0;
    int rcvd = 0;
    int n_vecs = vecs.size();
    int cyc = 0;
    int first_resp_cyc = -1;
    logic [31:0] lfsr = 32'hACE1_1234;
    logic        want_send, want_ready;
    logic        stall_prev = 1'b0;
    logic [3:0]  prev_tag = 4'h0;
    logic [31:0] prev_data = 32'h0;
    logic [4:0]  prev_flags = 5'h0;

    @(negedge clock);
    requestIO_valid  = 1'b0;
    responseIO_ready = 1'b1;

    while (rcvd < n_vecs) begin
      lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

      if (stress_mode == 0) begin
        want_send  = (sent < n_vecs);
        want_ready = 1'b1;
      end else begin
        // Exercise bursty stalls (including multi-cycle stalls when full) and bubbles.
        want_send  = (sent < n_vecs) && (lfsr[2:0] != 3'b000);
        want_ready = (lfsr[5:3] != 3'b000) && (lfsr[7:6] != 2'b00);
      end

      @(negedge clock);
      responseIO_ready = want_ready;
      if (want_send) begin
        requestIO_valid            = 1'b1;
        requestIO_bits_tag         = vecs[sent].tag;
        requestIO_bits_src_0       = vecs[sent].src0;
        requestIO_bits_src_1       = vecs[sent].src1;
        requestIO_bits_src_2       = vecs[sent].src2;
        requestIO_bits_executeMask = vecs[sent].exec_mask;
        requestIO_bits_efmaScale   = vecs[sent].efma_scale;
      end else begin
        requestIO_valid = 1'b0;
      end

      // Sample pre-clock handshake decisions (combinational ready is valid here).
      #1;
      begin
        logic req_fire_now  = requestIO_valid && requestIO_ready;
        logic resp_fire_now = responseIO_valid && responseIO_ready;
        logic resp_stall_now= responseIO_valid && !responseIO_ready;

        // Verify exact ready contract: requestIO_ready == !responseIO_valid || responseIO_ready.
        if (requestIO_ready !== (!responseIO_valid || responseIO_ready))
          $fatal(1, "%s cyc=%0d: requestIO_ready contract violated", label, cyc);

        if (stall_prev) begin
          if (!responseIO_valid ||
              responseIO_bits_tag !== prev_tag ||
              responseIO_bits_data !== prev_data ||
              responseIO_bits_exceptionFlags !== prev_flags)
            $fatal(1, "%s cyc=%0d: stalled response changed before handshake", label, cyc);
        end

        if (resp_fire_now) begin
          if (first_resp_cyc < 0) first_resp_cyc = cyc;
          if (stress_mode == 0 && (cyc != 6 + rcvd))
            $fatal(1, "%s: II=1 streaming timing mismatch: rcvd=%0d at cyc=%0d (exp %0d)",
                   label, rcvd, cyc, 6 + rcvd);
          check_result($sformatf("%s[%0d]", label, rcvd),
                       vecs[rcvd].tag, vecs[rcvd].exp_data, vecs[rcvd].exp_flags_pad[4:0]);
          rcvd++;
        end

        if (req_fire_now) begin
          sent++;
        end

        stall_prev = resp_stall_now;
        prev_tag   = responseIO_bits_tag;
        prev_data  = responseIO_bits_data;
        prev_flags = responseIO_bits_exceptionFlags;
      end

      @(posedge clock);
      cyc++;
      if (cyc > (n_vecs * 12 + 200))
        $fatal(1, "%s: stream watchdog expired (sent=%0d rcvd=%0d/%0d)", label, sent, rcvd, n_vecs);
    end

    // Ensure no extra trailing valid pulses.
    @(negedge clock);
    requestIO_valid  = 1'b0;
    responseIO_ready = 1'b1;
    repeat (7) begin
      @(posedge clock);
      #1;
      if (responseIO_valid !== 1'b0)
        $fatal(1, "%s: unexpected trailing responseIO_valid", label);
    end
  endtask

  // Mid-flight synchronous reset test (flushing a completely full stalled pipeline).
  task automatic run_reset_flush_test();
    @(negedge clock);
    responseIO_ready = 1'b0; // Cause pipeline to fill completely and stall at output
    for (int k = 0; k < 6; k++) begin
      requestIO_valid            = 1'b1;
      requestIO_bits_tag         = 4'(k);
      requestIO_bits_src_0       = 32'h3838_3838;
      requestIO_bits_src_1       = 32'h3838_3838;
      requestIO_bits_src_2       = 32'h0;
      requestIO_bits_executeMask = 4'hF;
      requestIO_bits_efmaScale   = mk_scale(8'd127, 8'd127, 4'd0, 1'b1);
      @(posedge clock);
      @(negedge clock);
    end
    #1;
    if (responseIO_valid !== 1'b1 || requestIO_ready !== 1'b0)
      $fatal(1, "reset_flush: expected full stalled pipeline (valid=%b ready=%b)",
             responseIO_valid, requestIO_ready);

    // Assert synchronous active-high reset.
    reset           = 1'b1;
    requestIO_valid = 1'b0;
    responseIO_ready= 1'b1;
    repeat (2) @(posedge clock);
    @(negedge clock);
    reset = 1'b0;

    // Verify zero leaked completions for 10 cycles.
    repeat (10) begin
      @(posedge clock);
      #1;
      if (responseIO_valid !== 1'b0 || requestIO_ready !== 1'b1)
        $fatal(1, "reset_flush: leaked completion or stuck ready after reset");
    end

    // Post-reset sanity check.
    run_isolated_latency_case("post_reset_e2m1", 4'h9,
      32'h7777_7777, 32'h7777_7777, 32'h0, mk_scale(8'd127, 8'd127, 4'd4, 1'b1),
      4'h1, 32'h4390_0000, FLG_NONE);
  endtask

  initial begin
    string vec_path;
    int    fd, n_read;
    vec_t  loaded_vecs[$];
    vec_t  ii1_vecs[$];
    vec_t  v;

    // Initialize driven inputs and hold synchronous reset.
    reset                      = 1'b1;
    requestIO_valid            = 1'b0;
    requestIO_bits_tag         = 4'h0;
    requestIO_bits_src_0       = 32'h0;
    requestIO_bits_src_1       = 32'h0;
    requestIO_bits_src_2       = 32'h0;
    requestIO_bits_opcode      = 4'h0;
    requestIO_bits_mask        = 4'hF;
    requestIO_bits_executeMask = 4'hF;
    requestIO_bits_efmaScale   = 32'h0;
    responseIO_ready           = 1'b1;
    repeat (3) @(posedge clock);
    @(negedge clock);
    reset = 1'b0;

    // ------------------------------------------------------------------------
    // 1. Directed single-shot tests (exact 5-cycle latency + stall stability)
    // ------------------------------------------------------------------------
    // Mode 0: E4M3 x E4M3 (4 * 1.0 = 4.0)
    run_isolated_latency_case("m0_basic_4", 4'h1,
      32'h3838_3838, 32'h3838_3838, 32'h0, mk_scale(8'd127, 8'd127, 4'd0, 1'b1),
      4'h1, 32'h4080_0000, FLG_NONE);

    // Mode 0: E4M3 max finite (4 * 448 * 448 = 802816.0 = 0x49440000)
    run_isolated_latency_case("m0_max_448", 4'h2,
      32'h7E7E_7E7E, 32'h7E7E_7E7E, 32'h0, mk_scale(8'd127, 8'd127, 4'd0, 1'b1),
      4'h1, 32'h4944_0000, FLG_NONE);

    // Mode 0: E4M3 NaN (0x7F is quiet -> NV=0)
    run_isolated_latency_case("m0_e4m3_qnan", 4'h3,
      32'h0000_007F, 32'h0000_0038, 32'h0, mk_scale(8'd127, 8'd127, 4'd0, 1'b1),
      4'h1, FP32_QNAN, FLG_NONE);

    // Mode 0: E8M0 scale=255 -> NaN even when dot==0 (NV=0)
    run_isolated_latency_case("m0_scale_nan_zero_dot", 4'h4,
      32'h0000_0000, 32'h0000_0000, 32'h3F80_0000, mk_scale(8'd255, 8'd127, 4'd0, 1'b1),
      4'h1, FP32_QNAN, FLG_NONE);

    // Mode 1: E4M3 x E5M2: 0 * Inf -> qNaN + NV=1
    run_isolated_latency_case("m1_zero_times_inf", 4'h5,
      32'h0000_0000, 32'h0000_007C, 32'h0, mk_scale(8'd127, 8'd127, 4'd1, 1'b1),
      4'h1, FP32_QNAN, FLG_NV);

    // Mode 2: E5M2 x E4M3: +Inf + -Inf -> qNaN + NV=1
    run_isolated_latency_case("m2_inf_minus_inf", 4'h6,
      32'h0000_FC7C, 32'h0000_3838, 32'h0, mk_scale(8'd127, 8'd127, 4'd2, 1'b1),
      4'h1, FP32_QNAN, FLG_NV);

    // Mode 3: E5M2 x E5M2 exact 67-bit Kulisch cancellation: 57344^2 + 2^-32 - 57344^2 = 2^-32
    run_isolated_latency_case("m3_kulisch_67b_cancel", 4'h7,
      32'h00FB_017B, 32'h007B_017B, 32'h0, mk_scale(8'd127, 8'd127, 4'd3, 1'b1),
      4'h1, 32'h2F80_0000, FLG_NONE);

    // Mode 4: MXFP4 E2M1 x E2M1 max = 8 * 6 * 6 = 288.0 (0x43900000)
    run_isolated_latency_case("m4_e2m1_max", 4'h8,
      32'h7777_7777, 32'h7777_7777, 32'h0, mk_scale(8'd127, 8'd127, 4'd4, 1'b1),
      4'h1, 32'h4390_0000, FLG_NONE);

    // Mode 5: BF16 unbounded scaling: (2^-133)^2 * 2^+254 = 2^-12 (0x39800000)
    run_isolated_latency_case("m5_bf16_unbounded_scale", 4'h9,
      32'h0000_0001, 32'h0000_0001, 32'h0, mk_scale(8'd254, 8'd254, 4'd5, 1'b1),
      4'h1, 32'h3980_0000, FLG_NONE);

    // Mode 6: FP16 tininess AFTER rounding boundary A: 2^-126 - 2^-150 -> 0x00800000, UF|NX
    run_isolated_latency_case("m6_fp16_tiny_after_rnd_uf1", 4'hA,
      32'h8002_4000, 32'h3C00_3C00, 32'h0, mk_scale(8'd0, 8'd127, 4'd6, 1'b1),
      4'h1, 32'h0080_0000, FLG_UF | FLG_NX);

    // Mode 6: FP16 tininess AFTER rounding boundary B: 2^-126 - 2^-151 -> 0x00800000, NX only!
    run_isolated_latency_case("m6_fp16_tiny_after_rnd_uf0", 4'hB,
      32'h8001_4000, 32'h3C00_3C00, 32'h0, mk_scale(8'd0, 8'd127, 4'd6, 1'b1),
      4'h1, 32'h0080_0000, FLG_NX);

    // Mode 7..15: Reserved mode -> qNaN + NV=1 (and gated by executeMask[0])
    run_isolated_latency_case("m7_reserved_nv", 4'hC,
      32'h3838_3838, 32'h3838_3838, 32'h3F80_0000, mk_scale(8'd127, 8'd127, 4'd7, 1'b0),
      4'h1, FP32_QNAN, FLG_NV);
    run_isolated_latency_case("m15_reserved_masked", 4'hD,
      32'h3838_3838, 32'h3838_3838, 32'h3F80_0000, mk_scale(8'd127, 8'd127, 4'd15, 1'b0),
      4'hE, FP32_QNAN, FLG_NONE);

    // zero_acc=1 ignores vd=sNaN completely (no NV!)
    run_isolated_latency_case("zero_acc_ignores_vd_snan", 4'hE,
      32'h0000_0038, 32'h0000_0038, 32'h7F80_0001, mk_scale(8'd127, 8'd127, 4'd0, 1'b1),
      4'h1, 32'h3F80_0000, FLG_NONE);

    // zero_acc=0 with vd=sNaN raises NV=1
    run_isolated_latency_case("acc_vd_snan_raises_nv", 4'hF,
      32'h0000_0038, 32'h0000_0038, 32'h7F80_0001, mk_scale(8'd127, 8'd127, 4'd0, 1'b0),
      4'h1, FP32_QNAN, FLG_NV);

    // Overflow -> +Inf / -Inf with OF|NX, signed zeros
    run_isolated_latency_case("m0_overflow_pos_inf", 4'h1,
      32'h7E7E_7E7E, 32'h7E7E_7E7E, 32'h0, mk_scale(8'd254, 8'd254, 4'd0, 1'b1),
      4'h1, FP32_POS_INF, FLG_OF | FLG_NX);
    run_isolated_latency_case("m0_overflow_neg_inf", 4'h2,
      32'hFEFE_FEFE, 32'h7E7E_7E7E, 32'h0, mk_scale(8'd254, 8'd254, 4'd0, 1'b1),
      4'h1, FP32_NEG_INF, FLG_OF | FLG_NX);
    run_isolated_latency_case("m0_all_neg_zero", 4'h3,
      32'h8080_8080, 32'h0000_0000, FP32_NEG_ZERO, mk_scale(8'd127, 8'd127, 4'd0, 1'b0),
      4'h1, FP32_NEG_ZERO, FLG_NONE);
    run_isolated_latency_case("m0_cancel_pos_zero", 4'h4,
      32'h0000_B838, 32'h0000_3838, FP32_POS_ZERO, mk_scale(8'd127, 8'd127, 4'd0, 1'b1),
      4'h1, FP32_POS_ZERO, FLG_NONE);

    // ------------------------------------------------------------------------
    // 2. Full-speed II=1 streaming test (40 back-to-back transactions)
    // ------------------------------------------------------------------------
    for (int k = 0; k < 40; k++) begin
      v.tag           = 4'(k);
      v.exec_mask     = 4'h1;
      v.src0          = 32'h3838_3838; // 4x E4M3 1.0
      v.src1          = 32'h3838_3838; // 4x E4M3 1.0 -> dot = 4.0
      v.src2          = 32'h3F80_0000; // vd = 1.0
      v.efma_scale    = mk_scale(8'd127, 8'd127, 4'd0, k[0]);
      v.exp_data      = k[0] ? 32'h4080_0000 : 32'h40A0_0000; // 4.0 vs 5.0
      v.exp_flags_pad = 8'h00;
      ii1_vecs.push_back(v);
    end
    run_stream("ii1_burst", ii1_vecs, 0);

    // ------------------------------------------------------------------------
    // 3. Synchronous active-high reset flush of full stalled pipeline
    // ------------------------------------------------------------------------
    run_reset_flush_test();

    // ------------------------------------------------------------------------
    // 4. Exhaustive Python golden vectors (+VECTORS=<path>)
    //    Run BOTH at full II=1 speed AND under heavy random backpressure!
    // ------------------------------------------------------------------------
    if ($value$plusargs("VECTORS=%s", vec_path)) begin
      fd = $fopen(vec_path, "r");
      if (fd == 0) $fatal(1, "Failed to open vector file: %s", vec_path);
      while (!$feof(fd)) begin
        logic [175:0] raw;
        n_read = $fscanf(fd, "%h\n", raw);
        if (n_read == 1) begin
          v = vec_t'(raw);
          loaded_vecs.push_back(v);
        end
      end
      $fclose(fd);
      $display("Loaded %0d Python golden vectors from %s", loaded_vecs.size(), vec_path);

      // Pass A: Full II=1 streaming across all loaded vectors.
      run_stream("golden_ii1", loaded_vecs, 0);
      // Pass B: Heavy random backpressure + input bubble stress across all loaded vectors.
      run_stream("golden_stall", loaded_vecs, 1);
    end else begin
      $display("NOTE: +VECTORS not provided; ran built-in directed/II=1/stall/reset tests only.");
    end

    if (total_failed != 0)
      $fatal(1, "FAILED: %0d / %0d checks failed", total_failed, total_checked);

    $display("PASS: %0d total checks passed (0 failures) — all 7 modes + reserved, 5-cycle fixed latency, II=1, backpressure, reset.",
             total_checked);
    $finish;
  end

  // Global timeout watchdog.
  initial begin
    #20_000_000;
    $fatal(1, "LaneMxDot testbench timed out");
  end

endmodule
