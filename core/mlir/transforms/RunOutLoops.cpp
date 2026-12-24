// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse-run-out-loops: a loop that is left at run time (pulse.leave_if) as a
// loop that runs its whole budget, for a control system that cannot leave a
// counted loop early. The op becomes a bit the loop carries: false as the
// loop begins, set where the flag is set, and everything the loop does is
// under it. A round the loop has been left before does nothing; the round it
// is left in runs up to the op and no further. Each arm of an if ends where
// its other arm ends, so every round lasts what a whole round lasts and what
// follows the loop starts at one time, whatever the program measures.
//
//   %d9, %left9 = scf.for ... iter_args(%d = %d0, %left = %false) {
//     %d8, %left8 = scf.if %left -> (!pulse.drive_line, i1) {
//       scf.yield %d, %true                 // left in an earlier round
//     } else {
//       ...                                 // the round, up to the op
//       %d6, %left6 = scf.if %flag -> (!pulse.drive_line, i1) {
//         scf.yield %d1, %true              // left here: the op's operands
//       } else {
//         ...                               // the rest of the round
//         scf.yield %d5, %false
//       }
//       scf.yield %d6, %left6
//     }
//     scf.yield %d8, %left8
//   }
//
// The loop's results are those of the loop that is left: the op's operands
// where it is left, what the round yields where it is not.

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Pass/Pass.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"

namespace {

/// The arm `block` of an if, emptied of the terminator it was made with.
static mlir::Block *emptied(mlir::Block *block) {
  if (!block->empty())
    block->getTerminator()->erase();
  return block;
}

/// `leave`'s loop as one that runs every round: see the head of this file.
static void runOut(pulse::LeaveIfOp leave) {
  auto loop = mlir::cast<mlir::scf::ForOp>(leave->getParentOp());
  mlir::Location loc = loop.getLoc();
  mlir::OpBuilder builder(loop);
  auto bit = [&](bool value) -> mlir::Value {
    return mlir::arith::ConstantIntOp::create(builder, loc, value, 1);
  };
  const unsigned carried = loop.getNumResults();

  // What the op gives back is what it takes: nothing leaves the loop there.
  mlir::Value flag = leave.getFlag();
  llvm::SmallVector<mlir::Value> there(leave.getValues());
  for (unsigned at = 0; at < carried; ++at)
    leave.getResult(at).replaceAllUsesWith(there[at]);

  // The loop with one more value: the bit, false as the loop begins.
  llvm::SmallVector<mlir::Value> inits(loop.getInitArgs());
  inits.push_back(bit(false));
  auto kept =
      mlir::scf::ForOp::create(builder, loc, loop.getLowerBound(),
                               loop.getUpperBound(), loop.getStep(), inits);
  for (mlir::NamedAttribute attribute : loop->getAttrs())
    kept->setAttr(attribute.getName(), attribute.getValue());
  kept->setAttr(pulse::kRunOutAttr, mlir::UnitAttr::get(builder.getContext()));
  // And on the module: it leaves a loop at run time, which the controller
  // export does not carry (PulseModule::leaves_loops asks it).
  if (auto module = kept->getParentOfType<mlir::ModuleOp>())
    module->setAttr(pulse::kRunsOutLoopsAttr,
                    mlir::UnitAttr::get(builder.getContext()));
  mlir::Block *round = loop.getBody();
  mlir::Block *body = emptied(kept.getBody());
  // The round's counter and the values entering it are the new loop's, in
  // the round's ops and in what the op took as it entered the round.
  auto entering = [&](mlir::Value value) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (argument && argument.getOwner() == round)
      return mlir::Value(body->getArgument(argument.getArgNumber()));
    return value;
  };
  flag = entering(flag);
  for (mlir::Value &value : there)
    value = entering(value);
  for (mlir::BlockArgument argument : round->getArguments())
    argument.replaceAllUsesWith(body->getArgument(argument.getArgNumber()));
  mlir::Value left = kept.getRegionIterArgs()[carried];
  llvm::SmallVector<mlir::Type> types(loop.getResultTypes());
  types.push_back(builder.getI1Type());

  // Left in an earlier round: every value as it entered this one.
  builder.setInsertionPointToEnd(body);
  auto earlier = mlir::scf::IfOp::create(builder, loc, types, left,
                                         /*withElseRegion=*/true);
  {
    builder.setInsertionPointToEnd(emptied(earlier.thenBlock()));
    llvm::SmallVector<mlir::Value> unchanged(
        kept.getRegionIterArgs().take_front(carried));
    unchanged.push_back(bit(true));
    mlir::scf::YieldOp::create(builder, loc, unchanged);
  }
  // Else the round, up to the op.
  mlir::Block *running = emptied(earlier.elseBlock());
  running->getOperations().splice(running->end(), round->getOperations(),
                                  round->begin(), leave->getIterator());
  builder.setInsertionPointToEnd(running);
  auto here = mlir::scf::IfOp::create(builder, loc, types, flag,
                                      /*withElseRegion=*/true);
  {
    // Left here: the values as they are at the op.
    builder.setInsertionPointToEnd(emptied(here.thenBlock()));
    there.push_back(bit(true));
    mlir::scf::YieldOp::create(builder, loc, there);
  }
  {
    // Else the rest of the round.
    mlir::Block *rest = emptied(here.elseBlock());
    mlir::Operation *yield = round->getTerminator();
    rest->getOperations().splice(rest->end(), round->getOperations(),
                                 std::next(leave->getIterator()),
                                 yield->getIterator());
    builder.setInsertionPointToEnd(rest);
    llvm::SmallVector<mlir::Value> yielded(yield->getOperands());
    yielded.push_back(bit(false));
    mlir::scf::YieldOp::create(builder, loc, yielded);
  }
  builder.setInsertionPointToEnd(running);
  mlir::scf::YieldOp::create(builder, loc, here.getResults());
  builder.setInsertionPointToEnd(body);
  mlir::scf::YieldOp::create(builder, loc, earlier.getResults());

  for (unsigned at = 0; at < carried; ++at)
    loop.getResult(at).replaceAllUsesWith(kept.getResult(at));
  loop->erase();
}

/// Every loop of the function that is left at run time, as one that runs
/// its whole budget.
struct PulseRunOutLoopsPass
    : public mlir::PassWrapper<PulseRunOutLoopsPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseRunOutLoopsPass)

  llvm::StringRef getArgument() const override { return "pulse-run-out-loops"; }
  llvm::StringRef getDescription() const override {
    return "Run a loop that is left at run time for its whole budget: the "
           "rounds after it is left do nothing";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::scf::SCFDialect>();
  }
  void runOnOperation() override {
    llvm::SmallVector<pulse::LeaveIfOp> leaves;
    getOperation().walk(
        [&](pulse::LeaveIfOp leave) { leaves.push_back(leave); });
    for (pulse::LeaveIfOp leave : leaves)
      runOut(leave);
  }
};

// Registered where it is defined, as a source of each binary that runs it:
// the list of passes the other binaries share (registerPulsePasses) stays as
// it is.
mlir::PassRegistration<PulseRunOutLoopsPass> registration;

} // namespace

void pulse::runOutLeaveIf(mlir::Operation *leave) {
  runOut(mlir::cast<pulse::LeaveIfOp>(leave));
}
