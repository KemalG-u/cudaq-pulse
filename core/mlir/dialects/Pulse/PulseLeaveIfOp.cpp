// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse.leave_if: generated on its own (PulseLeaveIfOp.*.inc), so the other
// ops' generated code is as it was before it.

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

using namespace mlir;

namespace pulse {

std::atomic<bool> detail::leaveIfVerified{false};

std::optional<int64_t> LeaveIfTiming::getStartCycles() const {
  return mlir::cast<LeaveIfOp>(op).getStartCycles();
}
std::optional<int64_t> LeaveIfTiming::getDurationCycles() const {
  return mlir::cast<LeaveIfOp>(op).getDurationCycles();
}
llvm::ArrayRef<int64_t> LeaveIfTiming::getPeriodCycles() const {
  return mlir::cast<LeaveIfOp>(op).getPeriodCycles();
}
void LeaveIfTiming::setStartCycles(std::optional<int64_t> start) const {
  mlir::cast<LeaveIfOp>(op).setStartCycles(start);
}
void LeaveIfTiming::setDurationCycles(std::optional<int64_t> duration) const {
  mlir::cast<LeaveIfOp>(op).setDurationCycles(duration);
}
void LeaveIfTiming::setPeriodCycles(llvm::ArrayRef<int64_t> periods) const {
  mlir::cast<LeaveIfOp>(op).setPeriodCycles(periods);
}

/// The types of the values a pulse.leave_if takes, written once: its
/// results have the same types. Nothing is written for a loop that carries
/// no value.
static ParseResult parseCarriedTypes(OpAsmParser &parser,
                                     SmallVectorImpl<Type> &values,
                                     SmallVectorImpl<Type> &kept) {
  if (failed(parser.parseOptionalColon()))
    return success();
  if (parser.parseTypeList(values))
    return failure();
  kept.assign(values.begin(), values.end());
  return success();
}

static void printCarriedTypes(OpAsmPrinter &p, Operation *, TypeRange values,
                              TypeRange) {
  if (values.empty())
    return;
  p << " : ";
  llvm::interleaveComma(values, p);
}

LogicalResult LeaveIfOp::verify() {
  detail::leaveIfVerified.store(true, std::memory_order_relaxed);
  Operation *op = getOperation();
  // The loop it leaves is the one whose body it stands in. Read by name:
  // the dialect does not depend on scf.
  Operation *loop = op->getParentOp();
  if (!loop || loop->getName().getStringRef() != "scf.for")
    return emitOpError("leaves the scf.for it stands directly in the body "
                       "of, and it is not directly in one");
  // One value per value the loop carries, of its type, each given back.
  if (getValues().size() != loop->getNumResults())
    return emitOpError("takes ")
           << getValues().size() << " value(s), and its loop carries "
           << loop->getNumResults()
           << "; it takes one for each value the loop carries, in their order";
  if (getKept().size() != getValues().size())
    return emitOpError("takes ")
           << getValues().size() << " value(s) and gives " << getKept().size()
           << "; it gives back each value it takes";
  for (unsigned index = 0, count = loop->getNumResults(); index < count;
       ++index) {
    Type carried = loop->getResult(index).getType();
    Type taken = getValues()[index].getType();
    if (taken != carried)
      return emitOpError("value ")
             << index << " is a " << taken << ", and its loop carries a "
             << carried << " there";
    if (getKept()[index].getType() != taken)
      return emitOpError("value ")
             << index << " is a " << taken << ", but its result is a "
             << getKept()[index].getType();
  }
  // A loop is left at one place.
  for (Operation &earlier : *op->getBlock()) {
    if (&earlier == op)
      break;
    if (isa<LeaveIfOp>(earlier))
      return emitOpError("is the second of its loop; a loop is left at one "
                         "place");
  }
  // Placed, it takes no time.
  if (getStartCycles().has_value() != getDurationCycles().has_value())
    return emitOpError("is placed with start_cycles and duration_cycles "
                       "together, or with neither");
  if (std::optional<int64_t> duration = getDurationCycles();
      duration && *duration != 0)
    return emitOpError("lasts ")
           << *duration << " cycles; leaving a loop takes no time";
  return success();
}

LogicalResult refuseLeaveIf(Operation *scope, StringRef who) {
  WalkResult found = scope->walk([&](LeaveIfOp leave) {
    leave.emitError("a loop that is left at run time (pulse.leave_if) is not "
                    "scheduled yet; ")
        << who << " cannot take it";
    return WalkResult::interrupt();
  });
  return failure(found.wasInterrupted());
}

} // namespace pulse

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.cpp.inc"
