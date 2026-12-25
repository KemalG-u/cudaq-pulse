// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Where a loop compiled with loop_exit="run_out" is left, for the walks that
// list it (the controller walk, the program tree). Apart from Timing.h, which
// most files include, so that they compile as they did.
//
// Include after Timing.h.

#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/Variant.h"

// Included once per variant (see Variant.h).
#if PULSE_COUPLED == 0
#ifdef CUDAQ_PULSE_ANALYSIS_RUN_OUT_LEAVE_H
#define CUDAQ_PULSE_RUN_OUT_LEAVE_SEEN
#else
#define CUDAQ_PULSE_ANALYSIS_RUN_OUT_LEAVE_H
#endif
#else
#ifdef CUDAQ_PULSE_ANALYSIS_RUN_OUT_LEAVE_COUPLED_H
#define CUDAQ_PULSE_RUN_OUT_LEAVE_SEEN
#else
#define CUDAQ_PULSE_ANALYSIS_RUN_OUT_LEAVE_COUPLED_H
#endif
#endif
#ifndef CUDAQ_PULSE_RUN_OUT_LEAVE_SEEN

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

namespace pulse {
PULSE_VARIANT_OPEN

// ── A loop run out (pulse-run-out-loops) ─────────────────────────────────
//
// A loop compiled with loop_exit="run_out" carries a bit that says it has
// been left (RunOutLoops.cpp): each round is an scf.if on the bit, whose
// else arm runs the round up to the place it is left and there an scf.if on
// the flag, one arm of which leaves (yields the bit set) and the other runs
// the rest of the round. The walks that list where a loop is left find that
// place here.

/// `op` as an `OpT`, or null: by the op's TypeID, so that the walks that
/// ask it do not call the op class's classof from code they rarely run
/// (it stays inlined where they walk every op).
template <typename OpT>
inline OpT runOutOpOf(mlir::Operation *op) {
  return op && op->getName().getTypeID() == mlir::TypeID::get<OpT>() ? OpT(op)
                                                                     : OpT();
}

/// Whether `branch` tests whether the loop run out around it has been
/// left: its then arm does nothing, its else arm is the round.
inline bool isRunOutGuard(mlir::scf::IfOp branch) {
  auto loop = runOutOpOf<mlir::scf::ForOp>(branch->getParentOp());
  if (!loop || !loop->hasAttr(kRunOutAttr)) [[likely]]
    return false;
  auto carried = loop.getRegionIterArgs();
  return !carried.empty() && branch.getCondition() == carried.back() &&
         !branch.getElseRegion().empty();
}

/// The arm of `branch` that runs the rest of the round, where `branch` is
/// the place a loop run out is left (0: its then arm, 1: its else arm), or
/// -1 where it is not.
inline int runOutRestArm(mlir::scf::IfOp branch) {
  auto guard = runOutOpOf<mlir::scf::IfOp>(branch->getParentOp());
  if (!guard || !isRunOutGuard(guard) ||
      branch->getBlock() != guard.elseBlock() ||
      branch->getNextNode() != guard.elseBlock()->getTerminator() ||
      branch.getElseRegion().empty() || branch->getNumResults() == 0)
    return -1;
  // The bit each arm yields last: set where it leaves.
  auto bit = [](mlir::Block *arm) -> int {
    mlir::Value last = arm->getTerminator()->getOperands().back();
    auto constant = last.getDefiningOp<mlir::arith::ConstantIntOp>();
    return constant ? static_cast<int>(constant.value() != 0) : -1;
  };
  int then = bit(branch.thenBlock()), other = bit(branch.elseBlock());
  if (then == 1 && other == 0)
    return 1;
  if (then == 0 && other == 1)
    return 0;
  return -1;
}

/// Where the round reaches `branch`, a place a loop run out is left, in
/// the round's first iteration: the latest end of the scheduled ops before
/// it in the round (none if one is not placed), and the periods of the
/// loops around it, as a pulse.leave_if's start and period_cycles.
inline std::pair<std::optional<int64_t>, llvm::ArrayRef<int64_t>>
runOutLeaveTiming(mlir::scf::IfOp branch) {
  // The ops of the round itself, not of a loop in it, which has periods
  // of its own.
  std::optional<int64_t> at = 0;
  llvm::ArrayRef<int64_t> periods;
  size_t depth = enclosingLoops(branch).size();
  for (mlir::Operation &before :
       llvm::make_range(branch->getBlock()->begin(), branch->getIterator()))
    before.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if (runOutOpOf<mlir::scf::ForOp>(op))
        return mlir::WalkResult::skip();
      if (!at || !hasStart(op))
        return mlir::WalkResult::advance();
      std::optional<int64_t> start = startCycles(op);
      std::optional<int64_t> duration = durationCycles(op);
      if (!duration) {
        at = std::nullopt;
        return mlir::WalkResult::interrupt();
      }
      if (periods.empty())
        periods = periodCycles(op).take_front(depth);
      at = std::max(*at, *start + *duration);
      return mlir::WalkResult::advance();
    });
  return {at, periods};
}

PULSE_VARIANT_CLOSE
} // namespace pulse

#endif // CUDAQ_PULSE_RUN_OUT_LEAVE_SEEN
#undef CUDAQ_PULSE_RUN_OUT_LEAVE_SEEN
