// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 FACT Lab
// Standalone regression for the actual handwritten LaneEfma and nl_* datapath.
// Run from the T1 source root (the output directory stays inside the project):
// Command: verilator --binary --timing -Wno-fatal --top-module lane_efma_config_tb \
//   --Mdir build/lane_efma_config_tb \
//   t1zaozi/vsrc/efma/nl_params.sv t1zaozi/vsrc/efma/nl_config.sv \
//   t1zaozi/vsrc/efma/nl_{lzc,unpack,fp_to_fixed,lut_log2,fma_fixed,lut_exp2,pack_e,pack_l,fp_add,nonlinear}.sv \
//   t1zaozi/vsrc/efma/LaneEfma.sv tests/rtl/lane_efma_config_tb.sv
// build/lane_efma_config_tb/Vlane_efma_config_tb
module lane_efma_config_tb;
  timeunit 1ns;
  timeprecision 1ps;

  logic clock = 1'b0;
  always #5 clock = ~clock;
  logic reset = 1'b1;
  logic requestIO_valid = 1'b0;
  wire requestIO_ready;
  logic [3:0] requestIO_bits_tag = '0;
  logic [31:0] requestIO_bits_src_0 = '0;
  logic [31:0] requestIO_bits_src_1 = '0;
  logic [3:0] requestIO_bits_opcode = '0;
  logic [3:0] requestIO_bits_mask = 4'hf;
  logic [31:0] requestIO_bits_efmaCtrl = 32'd1;
  logic [31:0] requestIO_bits_efmaAlpha = 32'd24204406;
  logic [31:0] requestIO_bits_efmaBeta = 32'h0010_0000;
  logic [31:0] requestIO_bits_efmaGamma = '0;
  logic [31:0] requestIO_bits_efmaC = '0;
  logic [31:0] requestIO_bits_efmaScale = '0;
  logic responseIO_ready = 1'b0;
  wire responseIO_valid;
  wire [3:0] responseIO_bits_tag;
  wire [31:0] responseIO_bits_data;
  int cases_checked = 0;

  LaneEfma dut (.*);

  // Deliberately offer a different request before the accepted one launches
  // into nl_nonlinear. The original result must retain its operands and every
  // effective configuration field, even while valid remains high under stall.
  task automatic poison_inputs(input int cycle);
    requestIO_valid = 1'b1;
    requestIO_bits_tag = 4'hf;
    requestIO_bits_src_0 = 32'h4100_0000;
    requestIO_bits_src_1 = 32'hc100_0000;
    requestIO_bits_efmaCtrl = 32'd2 ^ (32'(cycle) << 8);
    requestIO_bits_efmaAlpha = 32'hff00_0000;
    requestIO_bits_efmaBeta = 32'h0020_0000;
    requestIO_bits_efmaGamma = 32'hffff_fc00;
    requestIO_bits_efmaC = 32'h4200_0000;
    requestIO_bits_efmaScale = 32'hbad0_0000 | 32'(cycle);
  endtask

  task automatic run_case(
    input string name,
    input logic [31:0] vs1, vs2,
    input logic [31:0] ctrl, alpha, beta, gamma, c, scale,
    input logic [31:0] expected
  );
    logic [3:0] tag;
    tag = 4'(cases_checked);
    @(negedge clock);
    if (requestIO_ready !== 1'b1 || responseIO_valid !== 1'b0)
      $fatal(1, "%s: previous transaction did not retire", name);
    requestIO_valid = 1'b1;
    requestIO_bits_tag = tag;
    requestIO_bits_src_0 = vs1;
    requestIO_bits_src_1 = vs2;
    requestIO_bits_efmaCtrl = ctrl;
    requestIO_bits_efmaAlpha = alpha;
    requestIO_bits_efmaBeta = beta;
    requestIO_bits_efmaGamma = gamma;
    requestIO_bits_efmaC = c;
    requestIO_bits_efmaScale = scale;
    responseIO_ready = 1'b0;
    @(posedge clock);
    #1;
    if (requestIO_ready !== 1'b0 || responseIO_valid !== 1'b0)
      $fatal(1, "%s: acceptance did not mark the unit busy", name);

    // T+1 poisons the live ports before the IP first samples the saved request.
    // The fixed six-cycle latency is part of the existing T1 VFU contract.
    for (int cycle = 1; cycle <= 6; cycle++) begin
      @(negedge clock);
      poison_inputs(cycle);
      @(posedge clock);
      #1;
      if (requestIO_ready !== 1'b0)
        $fatal(1, "%s: accepted an extra request at T+%0d", name, cycle);
      if (responseIO_valid !== (cycle == 6))
        $fatal(1, "%s: wrong fixed latency at T+%0d", name, cycle);
    end
    if (responseIO_bits_tag !== tag || responseIO_bits_data !== expected)
      $fatal(1, "%s: tag=%h data=%h; expected tag=%h data=%h",
             name, responseIO_bits_tag, responseIO_bits_data, tag, expected);

    // SCALE is reserved, so its arithmetic independence is checked by the
    // numerical cases; this also checks that its requested value was captured.
    if (dut.scale_q !== scale)
      $fatal(1, "%s: reserved scale did not stay with the accepted request", name);

    // A valid result must survive backpressure; a waiting request must not be
    // accepted until that result can be consumed. This catches overwrites that
    // a permanently-ready T1 integration cannot expose.
    for (int held = 0; held < 3; held++) begin
      @(negedge clock);
      poison_inputs(held + 7);
      @(posedge clock);
      #1;
      if (requestIO_ready !== 1'b0 || responseIO_valid !== 1'b1 ||
          responseIO_bits_tag !== tag || responseIO_bits_data !== expected)
        $fatal(1, "%s: result or ready changed under backpressure", name);
    end
    @(negedge clock);
    requestIO_valid = 1'b0;
    responseIO_ready = 1'b1;
    @(posedge clock);
    #1;
    if (responseIO_valid !== 1'b0 || requestIO_ready !== 1'b1)
      $fatal(1, "%s: result did not retire cleanly", name);
    cases_checked++;
  endtask

  initial begin
    repeat (3) @(posedge clock);
    @(negedge clock);
    reset = 1'b0;

    // Powers of two / integer logarithms have independent exact FP32 answers.
    // The nonzero natural-exp case additionally preserves the existing IP's
    // approximate 0x406c7325 result, as recorded by the tile's smoke_efma test.
    run_case("default exp(0)*2", 32'h40000000, 32'h00000000,
             1, 24204406, 32'h00100000, 0, 0, 0, 32'h40000000);
    run_case("default exp(2)*0.5", 32'h3f000000, 32'h40000000,
             1, 24204406, 32'h00100000, 0, 0, 0, 32'h406c7325);
    run_case("default negative multiplier", 32'hc0000000, 32'h00000000,
             1, 24204406, 32'h00100000, 0, 0, 0, 32'hc0000000);
    run_case("exp2 alpha=1 beta=0", 32'h40800000, 32'h3f800000,
             0, 32'h01000000, 0, 0, 0, 0, 32'h40000000);
    run_case("exp2 negative exponent", 32'h40000000, 32'hbf800000,
             0, 32'h01000000, 0, 0, 0, 0, 32'h3f000000);
    run_case("log2 alpha=0 beta=1", 32'h40800000, 32'h40400000,
             2, 0, 32'h00100000, 0, 0, 0, 32'h40000000);
    run_case("log2 half", 32'h3f000000, 32'h40400000,
             2, 0, 32'h00100000, 0, 0, 0, 32'hbf800000);
    run_case("beta two", 32'h40000000, 32'h3f800000,
             0, 0, 32'h00200000, 0, 0, 0, 32'h40800000);
    run_case("signed beta minus one", 32'h40800000, 32'h40000000,
             0, 0, 32'hfff00000, 0, 0, 0, 32'h3e800000);
    run_case("signed alpha minus one", 32'h40000000, 32'h40000000,
             0, 32'hff000000, 0, 0, 0, 0, 32'h3e800000);
    run_case("gamma inside exponent", 32'h40000000, 32'h3f800000,
             0, 32'h01000000, 0, 32'h00000400, 0, 0, 32'h40800000);
    run_case("signed gamma minus one", 32'h40000000, 32'h40000000,
             0, 32'h01000000, 0, 32'hfffffc00, 0, 0, 32'h40000000);
    run_case("additive c in E-mode", 32'h40000000, 32'h3f800000,
             0, 32'h01000000, 0, 0, 32'h3f800000, 0, 32'h40400000);
    run_case("additive c in L-mode", 32'h40800000, 32'h40400000,
             2, 0, 32'h00100000, 0, 32'h3f800000, 0, 32'h40400000);
    run_case("combined coefficients in L-mode", 32'h40800000, 32'h40800000,
             2, 32'h00800000, 32'h00200000, 32'hfffffc00, 32'h3f000000, 0, 32'h40b00000);
    run_case("sign passthrough disabled", 32'hc0000000, 32'h00000000,
             0, 24204406, 32'h00100000, 0, 0, 0, 32'h40000000);
    run_case("reserved ctrl and scale", 32'h40000000, 32'h40000000,
             32'h80000000, 32'h01000000, 0, 0, 0, 32'hdeadbeef, 32'h40800000);
    run_case("coefficient high bits ignored", 32'h40800000, 32'h3f800000,
             2, 32'hf1000000, 32'hab100000, 32'hdead0400, 0, 0, 32'h40800000);
    run_case("restore default", 32'h3f000000, 32'h40000000,
             1, 24204406, 32'h00100000, 0, 0, 0, 32'h406c7325);

    // Flush a saved request before its T+1 IP launch, then prove reset leaves
    // no late completion and permits a fresh request with a different config.
    @(negedge clock);
    requestIO_valid = 1'b1;
    requestIO_bits_efmaCtrl = 0;
    requestIO_bits_efmaAlpha = 32'h01000000;
    requestIO_bits_efmaBeta = 0;
    requestIO_bits_efmaGamma = 0;
    requestIO_bits_efmaC = 0;
    requestIO_bits_efmaScale = 32'h12345678;
    requestIO_bits_src_0 = 32'h3f800000;
    requestIO_bits_src_1 = 32'h40000000;
    @(posedge clock);
    @(negedge clock);
    reset = 1'b1;
    requestIO_valid = 1'b0;
    repeat (2) @(posedge clock);
    @(negedge clock);
    reset = 1'b0;
    repeat (8) begin
      @(posedge clock);
      #1;
      if (responseIO_valid !== 1'b0 || requestIO_ready !== 1'b1)
        $fatal(1, "reset leaked an in-flight completion or held ready low");
    end
    run_case("post-reset log2", 32'h40800000, 32'h40400000,
             2, 0, 32'h00100000, 0, 0, 0, 32'h40000000);
    repeat (8) begin
      @(posedge clock);
      #1;
      if (responseIO_valid !== 1'b0)
        $fatal(1, "duplicate completion after the final transaction");
    end
    $display("PASS: %0d EFMA configuration/capture cases, fixed latency, backpressure and reset", cases_checked);
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "EFMA configuration regression timed out");
  end
endmodule
