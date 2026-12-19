// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The calls of a function written in place for one schedule and folded back
// into calls once it is placed (ScheduleCalls.cpp: writeCallsInPlace,
// foldCallsInPlace). Shared by the schedule passes (ScheduleAlap.cpp).

#pragma once

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"

#include <cstdint>
#include <utility>

namespace pulse {

/// Each call written in place, in the order of a walk of the function:
/// what makes the call again, and how its operands and results come back
/// from its operations.
struct CallsInPlace {
  struct Result {
    /// The argument the function returns there as it took it, or -1.
    int64_t through = -1;
    /// Else the operation of its body (its place) and the result of it.
    int64_t op = -1;
    unsigned number = 0;
  };
  struct Call {
    /// The call, taken out of its block and its operands dropped, until it
    /// is put back; then the call put back, which a round taken out of a
    /// loop makes again as a copy.
    mlir::Operation *op = nullptr;
    /// Its number among the function's calls (in a walk of it): its
    /// operations and notes name it by its place among the calls written
    /// in place.
    unsigned number = 0;
    bool back = false;
    mlir::func::FuncOp function;
    /// For each argument of the function, the first operation of its body
    /// that takes it and the operand, or -1.
    llvm::SmallVector<std::pair<int64_t, unsigned>, 8> takenBy;
    /// The values the call took. One its operations do not take, and that
    /// no operation after it takes as it is handed on, is taken from here
    /// (where it still is the call's: see foldCallsInPlace).
    llvm::SmallVector<mlir::Value, 8> args;
    llvm::SmallVector<Result, 8> results;
    size_t size = 0;
    /// In a function that holds no region, the operations written in its
    /// place, in its function's order. Elsewhere each states its call and
    /// its place (pulse.call_part).
    llvm::SmallVector<mlir::Operation *, 8> ops;
  };
  llvm::SmallVector<Call, 0> calls;
  /// Whether the function holds no region: no operation written in place
  /// in it is copied or taken away until it is folded, and each call keeps
  /// its operations (Call::ops).
  bool inTable = false;
  /// Whether an operation states what a call handed on to it
  /// (pulse.call_through).
  bool noted = false;
  /// The calls of the function left as calls.
  size_t left = 0;

  CallsInPlace() = default;
  CallsInPlace(const CallsInPlace &) = delete;
  CallsInPlace &operator=(const CallsInPlace &) = delete;
  ~CallsInPlace() {
    for (Call &call : calls)
      if (call.op && !call.back)
        call.op->destroy();
  }
};

/// Writes each call of `function` whose function has no region and states
/// no readout numbers in place of the call, its operations unscheduled,
/// unless its number is in `kept`; under resource limits `limits` (drives,
/// readouts, switch penalty, feedback latency) a function with more pulses
/// at once than may run at once is taken as its copy under them (with
/// `uncertain`, the copy for the controllers of the call's lines). With
/// `wholeWhenTight`, a call in no region of a function whose operations fill
/// its lines with no gap, joined at both ends, is left to wrapCalls: placed
/// whole, it is placed as written in place. False when no call was written;
/// a failure, with an error, where a copy cannot be made.
mlir::FailureOr<bool> writeCallsInPlace(mlir::func::FuncOp function,
                                        llvm::ArrayRef<int64_t> limits,
                                        const llvm::DenseSet<unsigned> &kept,
                                        CallsInPlace &written, bool uncertain,
                                        bool wholeWhenTight = false);

/// On an operation that takes what a call written in place returned of an
/// argument as it took it: (the call's place in `calls`, the result, the
/// operand), three numbers for each.
constexpr llvm::StringLiteral kCallThroughAttr = "pulse.call_through";

/// Before `loop`'s last round is written out after it, or before `loop`,
/// whose rounds are all written out beside it, is taken out: what its yield
/// took of a call's argument handed on is taken next by what reads the
/// loop's result, which the notes go to (foldCallsInPlace finds the value
/// there). Its yield holds such notes.
void handNotesOn(mlir::scf::ForOp loop);

/// Once `function` is placed: each call written in place becomes a call
/// again, at the start of its first operation, stating the starts of its
/// operations (op_starts) where they are not its function's own. The
/// numbers of the calls that cannot be: their operations moved apart from
/// one another (by different periods in a loop), or were not found as
/// written.
llvm::SmallVector<unsigned> foldCallsInPlace(mlir::func::FuncOp function,
                                             CallsInPlace &written);

/// Whether the schedule passes place each call of `function` as one node of
/// its schedule, its function's operations placed in one pass where the call
/// is (ScheduleAlap.cpp): `function` holds no region, and each call would be
/// written in place (writeCallsInPlace) with no copy under `limits`, of a
/// function that takes lines, tones and f64 numbers and times a pulse or a
/// wait of its own.
bool callsPlacedAsNodes(mlir::func::FuncOp function,
                        llvm::ArrayRef<int64_t> limits);

/// A call placed as one node (callsPlacedAsNodes): `placed` has the start of
/// each operation of `callee`'s body that the passes placed, else -1, and
/// `lengths` the cycles of each. The call starts with its first operation
/// and states their starts (op_starts) where they are not the callee's own,
/// as foldCallsInPlace makes a call again from its operations in place.
void writeCallNode(mlir::Operation *call, mlir::func::FuncOp callee,
                   llvm::ArrayRef<int64_t> placed,
                   llvm::ArrayRef<int64_t> lengths);

/// Whether one call, `call`, would be placed as a node (callsPlacedAsNodes)
/// under `limits`.
bool callPlacedAsNode(mlir::Operation *call, llvm::ArrayRef<int64_t> limits);

/// On a call in a loop placed as one unit (ScheduleAlap.cpp): before its
/// first placement, that it has none yet; after it, the starts of its
/// function's operations there (kCallUnitStartsAttr: by their place in the
/// body, from the first, -1 for one not placed). Every round of the loop
/// then places the call as one unit with those offsets. Neither is left on
/// the call once it is placed (unwrapCall).
constexpr llvm::StringLiteral kCallUnitAttr = "pulse.call_unit";
constexpr llvm::StringLiteral kCallUnitStartsAttr = "pulse.call_unit_starts";
/// On a call placed as one unit whose rounds came apart: it is placed with
/// offsets common to them, as one unit, in every round.
constexpr llvm::StringLiteral kCallUnitFixedAttr = "pulse.call_unit_fixed";

/// The wrapper `block` of a call placed as one unit states, as its
/// footprint, its function's operations at `placed` (kCallUnitStartsAttr)
/// rather than at their own starts, measured with `writeShape` as wrapCalls
/// measures a footprint; where those are the function's own, the footprint
/// wrapCalls stated stays.
void shapeCallUnit(mlir::Operation *block, llvm::ArrayRef<int64_t> placed,
                   llvm::function_ref<void(mlir::Operation *)> writeShape);

} // namespace pulse
