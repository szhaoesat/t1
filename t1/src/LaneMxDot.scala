// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 FACT Lab
//
// Packed multi-precision block-scaled dot-product VFU (`vmxdot.vv`) for T1.
//
// The datapath is hand-written SystemVerilog (`t1zaozi/vsrc/mxdot/LaneMxDot.sv`),
// matching the FixedIOExtModule pattern used by `LaneEfma`.  Only the interface
// and VFUModule wrapper are declared in Chisel here.

package org.chipsalliance.t1.rtl

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, Instance, Instantiate}
import chisel3.experimental.{SerializableModule, SerializableModuleParameter}
import chisel3.properties.{Path, Property}
import chisel3.util._
import org.chipsalliance.stdlib.GeneralOM
import org.chipsalliance.t1.rtl.decoder.{BoolField, Decoder}

object LaneMxDotParam {
  implicit def rw: upickle.default.ReadWriter[LaneMxDotParam] = upickle.default.macroRW
}

case class LaneMxDotParam(datapathWidth: Int, latency: Int) extends VFUParameter with SerializableModuleParameter {
  val inputBundle                 = new LaneMxDotRequest(datapathWidth)
  val decodeField: BoolField      = Decoder.mxdot
  val outputBundle                = new LaneMxDotResponse(datapathWidth)
  override val NeedSplit: Boolean = false
}

class LaneMxDotRequest(datapathWidth: Int) extends VFUPipeBundle {
  /** `src(0)` = vs1 (packed Operand A), `src(1)` = vs2 (packed Operand B),
    * `src(2)` = vd (FP32 accumulator C).
    * `efmaScale` carries CSR_EFMA_SCALE (0x7D5):
    *   [7:0]   scale_a (OCP MX E8M0)
    *   [15:8]  scale_b (OCP MX E8M0)
    *   [19:16] fmt_mode (0..6)
    *   [20]    zero_acc (0 = accumulate vd, 1 = overwrite)
    */
  val src:         Vec[UInt] = Vec(3, UInt(datapathWidth.W))
  val opcode:      UInt      = UInt(4.W)
  val mask:        UInt      = UInt((datapathWidth / 8).W)
  val executeMask: UInt      = UInt((datapathWidth / 8).W)
  val efmaScale:   UInt      = UInt(32.W)
}

class LaneMxDotResponse(datapathWidth: Int) extends VFUPipeBundle {
  val data:           UInt = UInt(datapathWidth.W)
  val exceptionFlags: UInt = UInt(5.W)
}

class LaneMxDotOM(parameter: LaneMxDotParam) extends GeneralOM[LaneMxDotParam, LaneMxDotVFU](parameter) {
  override def hasRetime: Boolean = true
}

// Public FixedIOExtModule stub: the interface the hand-written .sv provides.
class LaneMxDotInterface(parameter: LaneMxDotParam) extends Bundle {
  val clock:      Clock                          = Input(Clock())
  val reset:      Bool                           = Input(Bool())
  val requestIO:  DecoupledIO[LaneMxDotRequest]  = Flipped(Decoupled(new LaneMxDotRequest(parameter.datapathWidth)))
  val responseIO: DecoupledIO[LaneMxDotResponse] = Decoupled(new LaneMxDotResponse(parameter.datapathWidth))
}

class LaneMxDot(val parameter: LaneMxDotParam)
    extends FixedIOExtModule(new LaneMxDotInterface(parameter))
    with SerializableModule[LaneMxDotParam] {
  val paramDir = java.nio.file.Paths.get("zaozi-params")
  java.nio.file.Files.createDirectories(paramDir)
  java.nio.file.Files.write(
    paramDir.resolve("LaneMxDot.json"),
    upickle.default.write(parameter).getBytes(java.nio.charset.StandardCharsets.UTF_8)
  )
}

// Internal VFU wrapper for Lane consumption.
@instantiable
class LaneMxDotVFU(val parameter: LaneMxDotParam) extends VFUModule with SerializableModule[LaneMxDotParam] {
  val omInstance: Instance[LaneMxDotOM] = Instantiate(new LaneMxDotOM(parameter))
  omInstance.retimeIn.foreach(_ := Property(Path(clock)))

  val impl = Module(new LaneMxDot(parameter))
  impl.io.clock := clock
  impl.io.reset := reset.asBool

  impl.io.requestIO.valid := requestIO.valid
  requestIO.ready         := impl.io.requestIO.ready
  impl.io.requestIO.bits  := requestIO.bits.asTypeOf(impl.io.requestIO.bits)

  responseIO.valid         := impl.io.responseIO.valid
  impl.io.responseIO.ready := responseIO.ready
  responseIO.bits          := impl.io.responseIO.bits.asTypeOf(responseIO.bits)
}
