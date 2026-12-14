// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop that states its period: `pulse.period_cycles` on an scf.for, a
// positive i64 in cycles of the program clock. Round k starts a period after
// round k - 1 and each op of the body repeats every period; a round may run
// on while the next starts on other lines, but no round holds a line longer
// than the period (ScheduleAlap.cpp). pulse-verify checks a scheduled one,
// and PulseModule::loop_timings() reads one round of each loop. What they
// ask of the attribute and of a scheduled loop is here, out of line, so that
// the code they inline is the code they ran before.
//
// A line's delay starts each of its operations that much later, every round
// alike, so it moves no round against the one before it and takes no time
// from one. A function the schedule passes placed
// (pulse.schedule_state<placed>) is read here with each operation back
// where they scheduled it.
//
// Compiled as the variant that knows the ops of a coupling line (Variant.h),
// which reads every module.

#define PULSE_COUPLED 1

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/CallTiming.h"
#include "cudaq-pulse/Analysis/LineDelay.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"

#include <optional>

namespace pulse {

/// The attribute on an scf.for that states its period.
static constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

namespace {

bool isLineOrTone(mlir::Type type);

/// How much later than the schedule passes shaped it the line delays moved
/// an op of a function: of a placed function, its line's delay; else 0. A
/// change of a tone's phase or frequency in a placed function stands on its
/// line's timeline, which starts the line's delay late (FrameChanges.cpp):
/// it is that delay late too. A call plays on each line and tone it takes
/// from where the first op of the function it runs on that argument starts
/// to where the last ends, each as the schedule passes shaped it: in the
/// copy a call on delayed lines runs (copiesForDelays), each less the delay
/// of the argument's line.
class Undelay {
public:
  Undelay() = default;
  Undelay(const Undelay &) = delete;
  Undelay &operator=(const Undelay &) = delete;

  /// For the function that holds `op`, once per function.
  void of(mlir::Operation *op) {
    auto function = op->getParentOfType<mlir::func::FuncOp>();
    if (function == seen)
      return;
    seen = function;
    lines.reset();
    clocks.reset();
    changesLate = false;
    if (!function || scheduleStateOf(function) != ScheduleState::Placed)
      return;
    clocks.emplace(function->getParentOfType<mlir::ModuleOp>());
    if (clocks->delayed()) {
      lines.emplace(*clocks);
      changesLate = movesAPulse(function);
    }
  }

  int64_t delay(mlir::Operation *op) {
    if (!lines)
      return 0;
    // A change the tone-changes pass placed before its line's delay is
    // over (nothing on the line before it) is not that late: no further
    // back than cycle 0.
    if (isChange(op))
      return changeDelay(op->getOperand(0), startCycles(op).value_or(0));
    return lines->of(op);
  }

  /// Where `call` plays on its `rank`-th line or tone argument, from its
  /// start: the first op of the function it runs on that argument (or on
  /// what an op made of it) starts, and the last ends. None where nothing
  /// timed plays on it there, or the function is not in the module.
  /// Whether `call` was placed as its operations written in place (not as
  /// a copy moved by its lines' delays): each operation at its own start,
  /// or the one the call states (op_starts), plays on the line the call
  /// takes there, that line's delay late, in a function the delays moved.
  bool placedInPlace(CallOp call, mlir::func::FuncOp callee) {
    return !call.getOpStarts().empty() ||
           (lines && !callee->hasAttr(kLineDelaysAttr));
  }
  bool placedInPlace(CallOp call) {
    auto callee = symbols.lookupNearestSymbolFrom<mlir::func::FuncOp>(
        call, call.getCalleeAttr());
    return callee && !callee.isExternal() && placedInPlace(call, callee);
  }

  /// Whether the function `call` runs is defined in the module.
  bool defined(CallOp call) {
    auto callee = symbols.lookupNearestSymbolFrom<mlir::func::FuncOp>(
        call, call.getCalleeAttr());
    return callee && !callee.isExternal();
  }

  std::optional<std::pair<int64_t, int64_t>> callSpan(CallOp call,
                                                      size_t rank) {
    auto callee = symbols.lookupNearestSymbolFrom<mlir::func::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee || callee.isExternal())
      return std::nullopt;
    mlir::Operation *key = placedInPlace(call, callee) ? call.getOperation()
                                                       : callee.getOperation();
    auto [found, made] = spans.try_emplace(key);
    if (made)
      found->second = key == callee.getOperation() ? spansOf(callee)
                                                   : spansOf(callee, call);
    if (rank >= found->second.size())
      return std::nullopt;
    return found->second[rank];
  }

private:
  static bool isChange(mlir::Operation *op) {
    return mlir::isa<ShiftPhaseOp, SetPhaseOp, ShiftFrequencyOp,
                     SetFrequencyOp>(op);
  }

  /// How late a change of `tone` at `start` is read: its line's delay, no
  /// further back than cycle 0, in a function the delays moved a pulse of.
  /// Where they moved none (only changes stand on delayed lines), the
  /// function is read as one they did not place, as the same operations
  /// written in place are.
  int64_t changeDelay(mlir::Value tone, int64_t start) {
    if (!changesLate)
      return 0;
    return std::min(ofTone(tone), std::max<int64_t>(start, 0));
  }

  /// Whether the delays moved an operation of `function` other than a
  /// change: its own, or one of a copy for delays a call of it runs.
  bool movesAPulse(mlir::func::FuncOp function) {
    bool moved = false;
    function.walk([&](mlir::Operation *op) {
      if (auto call = mlir::dyn_cast<CallOp>(op)) {
        auto callee = symbols.lookupNearestSymbolFrom<mlir::func::FuncOp>(
            call, call.getCalleeAttr());
        moved = callee && !callee.isExternal() &&
                (placedInPlace(call, callee) ? callMoves(call, callee)
                                             : copyMoves(callee));
      } else {
        moved = lines->of(op) != 0;
      }
      return moved ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
    });
    return moved;
  }

  /// Whether `call`, placed in place, plays an operation other than a
  /// change on a line it takes with a delay.
  bool callMoves(CallOp call, mlir::func::FuncOp callee) {
    llvm::DenseMap<mlir::Value, int64_t> late;
    for (mlir::BlockArgument argument : callee.getArguments())
      if (isLineOrTone(argument.getType()) &&
          argument.getArgNumber() < call.getArgs().size())
        late[argument] = ofTone(call.getArgs()[argument.getArgNumber()]);
    for (mlir::Operation &op : callee.getBody().front().without_terminator()) {
      if (!isChange(&op) && calls::startCycles(&op) &&
          op.getNumOperands() > 0 && late.lookup(op.getOperand(0)) != 0 &&
          isOneOf<DriveOp, ReadoutOp, ProbeOp, WaitOp>(&op))
        return true;
      // The n-th line or tone of a type an op gives is the version of the
      // n-th it takes of that type.
      llvm::DenseMap<mlir::Type, unsigned> given;
      for (mlir::Value result : op.getResults()) {
        if (!isLineOrTone(result.getType()))
          continue;
        unsigned nth = given[result.getType()]++;
        for (mlir::Value operand : op.getOperands())
          if (operand.getType() == result.getType() && nth-- == 0) {
            if (auto found = late.find(operand); found != late.end())
              late[result] = found->second;
            break;
          }
      }
    }
    return false;
  }

  /// Whether the copy for delays `callee` starts an operation other than a
  /// change later than the function it was made from.
  bool copyMoves(mlir::func::FuncOp callee) {
    auto [found, made] = moves.try_emplace(callee, false);
    if (!made || !callee->hasAttr(kLineDelaysAttr))
      return found->second;
    auto from =
        callee->getAttrOfType<mlir::FlatSymbolRefAttr>(kScheduledFromAttr);
    auto source =
        from ? symbols.lookupNearestSymbolFrom<mlir::func::FuncOp>(callee, from)
             : mlir::func::FuncOp();
    auto starts = [](mlir::func::FuncOp function) {
      llvm::SmallVector<int64_t> out;
      if (function && !function.isExternal())
        for (mlir::Operation &op :
             function.getBody().front().without_terminator())
          if (!isChange(&op))
            if (std::optional<int64_t> at = calls::startCycles(&op))
              out.push_back(*at);
      return out;
    };
    // Without the function it was made from, a copy is taken to move one.
    found->second = !source || starts(callee) != starts(source);
    return found->second;
  }

  /// The delay of the line `tone` was fetched with.
  int64_t ofTone(mlir::Value tone) {
    mlir::Operation *allocation = trace(tone);
    if (mlir::isa_and_nonnull<GetCouplingLineOp>(allocation))
      return couplingFact(allocation, "delay_cycles", 0);
    return lines->ofLine(tone);
  }

  /// Per line and tone argument of `callee`, in order, where its ops on it
  /// start first and end last, less the argument's delay in a copy made
  /// for delays.
  /// With `call`, placed in place (placedInPlace): each operation at its
  /// own start or the one the call states, less the delay of the line the
  /// call takes there (a tone change no further back than cycle 0, as
  /// delay() takes it).
  llvm::SmallVector<std::optional<std::pair<int64_t, int64_t>>, 4>
  spansOf(mlir::func::FuncOp callee, CallOp call = {}) {
    llvm::SmallVector<std::optional<std::pair<int64_t, int64_t>>, 4> out;
    auto delays =
        callee->getAttrOfType<mlir::DenseI64ArrayAttr>(kLineDelaysAttr);
    llvm::DenseMap<mlir::Operation *, int64_t> given;
    if (call) {
      llvm::ArrayRef<int64_t> starts = call.getOpStarts();
      for (mlir::Operation &op : callee.getBody().front().without_terminator())
        if (std::optional<int64_t> own = calls::startCycles(&op)) {
          size_t place = given.size();
          given[&op] = place < starts.size() ? starts[place] : *own;
        }
    }
    int64_t callStart = call ? call.getStartCycles().value_or(0) : 0;
    for (mlir::BlockArgument argument : callee.getArguments()) {
      if (!isLineOrTone(argument.getType()))
        continue;
      int64_t delay = delays && out.size() < delays.asArrayRef().size()
                          ? delays.asArrayRef()[out.size()]
                          : 0;
      if (call) {
        delay = 0;
        mlir::Value taken = argument.getArgNumber() < call.getArgs().size()
                                ? call.getArgs()[argument.getArgNumber()]
                                : mlir::Value();
        if (lines && taken)
          delay = ofTone(taken);
      }
      std::optional<std::pair<int64_t, int64_t>> span;
      llvm::SmallDenseSet<mlir::Value, 8> reached{argument};
      callee.walk([&](mlir::Operation *op) {
        if (llvm::none_of(op->getOperands(), [&](mlir::Value operand) {
              return reached.contains(operand);
            }))
          return;
        // The n-th line or tone of a type an op gives is the version of the
        // n-th it takes of that type (a drive's line and tone, a sync's
        // lines in order).
        for (mlir::Value result : op->getResults()) {
          if (!isLineOrTone(result.getType()))
            continue;
          unsigned nth = llvm::count_if(
              op->getResults().take_front(
                  mlir::cast<mlir::OpResult>(result).getResultNumber()),
              [&](mlir::Value other) {
                return other.getType() == result.getType();
              });
          for (mlir::Value operand : op->getOperands())
            if (operand.getType() == result.getType() && nth-- == 0) {
              if (reached.contains(operand))
                reached.insert(result);
              break;
            }
        }
        std::optional<int64_t> start = startCycles(op);
        int64_t late = delay;
        if (call) {
          auto stated = given.find(op);
          if (stated == given.end())
            return;
          start = stated->second;
          if (isChange(op))
            late =
                changesLate
                    ? std::min(late, std::max<int64_t>(callStart + *start, 0))
                    : 0;
        }
        if (!start)
          return;
        int64_t from = *start - late;
        int64_t to = from + durationCycles(op).value_or(0);
        span = span ? std::pair(std::min(span->first, from),
                                std::max(span->second, to))
                    : std::pair(from, to);
      });
      out.push_back(span);
    }
    return out;
  }

  AllocationTracer trace;
  mlir::SymbolTableCollection symbols;
  llvm::DenseMap<
      mlir::Operation *,
      llvm::SmallVector<std::optional<std::pair<int64_t, int64_t>>, 4>>
      spans;
  mlir::func::FuncOp seen;
  std::optional<ClockAttributes> clocks;
  std::optional<LineDelays> lines;
  /// Whether a change of the function is read its line's delay late.
  bool changesLate = false;
  llvm::DenseMap<mlir::Operation *, bool> moves;
};

/// One round of a scheduled loop: where its first op starts and its last
/// ends (its inner loops' rounds included), each op where the schedule
/// passes shaped it; for each line its ops play on, where its first op
/// there starts and its last ends, and the most cycles a line is held
/// (`held`); the period at the loop's level of its first op that has one;
/// and the first op whose period differs from `stated`.
struct Round {
  std::optional<int64_t> first, last, repeat;
  llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> lines;
  /// Where the round is done with each line and with each tone, apart (by
  /// the line a tone was fetched with, and whether it is the tone).
  llvm::DenseMap<std::pair<mlir::Operation *, int>, int64_t> done;
  int64_t held = 0;
  mlir::Operation *apart = nullptr;
  int64_t found = 0;
};

Round readRound(mlir::scf::ForOp loop, int64_t stated, Undelay &undelay,
                AllocationTracer &trace) {
  Round round;
  size_t level = enclosingLoops(loop).size();
  loop.getBody()->walk([&](mlir::Operation *op) {
    auto call = mlir::dyn_cast<CallOp>(op);
    std::optional<int64_t> start =
        call ? call.getStartCycles() : startCycles(op);
    std::optional<int64_t> cycles =
        call ? call.getDurationCycles() : durationCycles(op);
    if (!start || !cycles)
      return;
    llvm::ArrayRef<int64_t> periods =
        call ? call.getPeriodCycles() : periodCycles(op);
    if (level < periods.size()) {
      if (!round.repeat)
        round.repeat = periods[level];
      if (stated && periods[level] != stated &&
          (!round.apart || periods[level] > round.found)) {
        round.apart = op;
        round.found = periods[level];
      }
    }
    int64_t at = *start - (call ? 0 : undelay.delay(op));
    int64_t end = at + *cycles;
    // A call placed in place: from its first operation, its line's delay
    // less, to its last.
    if (call && undelay.placedInPlace(call)) [[unlikely]] {
      std::optional<int64_t> low, high;
      size_t count = 0;
      for (mlir::Value operand : op->getOperands())
        if (isLineOrTone(operand.getType()))
          if (auto span = undelay.callSpan(call, count++)) {
            low = low ? std::min(*low, span->first) : span->first;
            high = high ? std::max(*high, span->second) : span->second;
          }
      if (low) {
        at = *start + *low;
        end = *start + *high;
      }
    }
    auto loops = enclosingLoops(op);
    for (size_t inner = level + 1;
         inner < loops.size() && inner < periods.size(); ++inner)
      end += std::max<int64_t>(constantTripCount(loops[inner]).value_or(1) - 1,
                               0) *
             periods[inner];
    round.first = round.first ? std::min(*round.first, at) : at;
    round.last = round.last ? std::max(*round.last, end) : end;
    size_t rank = 0;
    for (mlir::Value operand : op->getOperands()) {
      if (!isLineOrTone(operand.getType()))
        continue;
      int64_t from = at, done = end;
      if (call) {
        if (auto span = undelay.callSpan(call, rank++)) {
          from = *start + span->first;
          done = *start + span->second;
        } else if (undelay.defined(call)) {
          // Nothing the call runs plays on it: as written in place, the
          // call does not hold it.
          continue;
        }
      }
      mlir::Operation *line = trace(operand);
      if (!line)
        continue;
      auto [extent, made] = round.lines.try_emplace(line, from, done);
      if (!made)
        extent->second = {std::min(extent->second.first, from),
                          std::max(extent->second.second, done)};
      auto [last, first] = round.done.try_emplace(
          {line, mlir::isa<ToneType>(operand.getType()) ? 1 : 0}, done);
      if (!first)
        last->second = std::max(last->second, done);
      round.held =
          std::max(round.held, extent->second.second - extent->second.first);
    }
  });
  return round;
}

bool isLineOrTone(mlir::Type type) {
  return mlir::isa<DriveLineType, ReadoutLineType, CouplingLineType, ToneType>(
      type);
}

/// Where `user`, an op the line `line` or its tone (`tone`) reaches, first
/// plays on it, as the schedule passes shaped it: its start, or of a call,
/// where the function it runs first plays on it. None where it has no
/// start (a loop, a branch, a yield).
std::optional<int64_t> firstOn(mlir::Operation *user, mlir::Operation *line,
                               bool tone, Undelay &undelay,
                               AllocationTracer &trace) {
  auto call = mlir::dyn_cast<CallOp>(user);
  std::optional<int64_t> start =
      call ? call.getStartCycles() : startCycles(user);
  if (!start || !call)
    return start ? std::optional(*start - undelay.delay(user)) : std::nullopt;
  std::optional<int64_t> first;
  size_t rank = 0;
  for (mlir::Value operand : call->getOperands()) {
    if (!isLineOrTone(operand.getType()))
      continue;
    std::optional<std::pair<int64_t, int64_t>> span =
        undelay.callSpan(call, rank++);
    if (mlir::isa<ToneType>(operand.getType()) != tone ||
        trace(operand) != line)
      continue;
    int64_t from = *start + (span ? span->first : 0);
    first = first ? std::min(*first, from) : from;
  }
  return first ? first : start;
}

} // namespace

/// Whether `stated`, the pulse.period_cycles of `op`, is a period: a positive
/// i64 on an scf.for. Fails, with an error at `op`, where it is not.
mlir::LogicalResult verifyStatedPeriod(mlir::Operation *op,
                                       mlir::Attribute stated) {
  if (!mlir::isa<mlir::scf::ForOp>(op))
    return op->emitOpError("states pulse.period_cycles, the period of a "
                           "loop; only an scf.for states one");
  auto period = llvm::dyn_cast<mlir::IntegerAttr>(stated);
  if (!period || !period.getType().isSignlessInteger(64) ||
      period.getInt() <= 0)
    return op->emitOpError("states pulse.period_cycles as ")
           << stated
           << "; a loop's period is a positive i64, in cycles of the program "
              "clock";
  return mlir::success();
}

/// `loop`, scheduled, keeps the period it states, if it states one: each op
/// in its body repeats every period, one round of the body spans no more,
/// and each line and tone the body uses leaves the loop no earlier than the
/// end of its last round, each op as the schedule passes shaped it (before
/// line delays). Fails, with an error at the loop, where it does not.
mlir::LogicalResult checkStatedPeriod(mlir::scf::ForOp loop) {
  mlir::Attribute attribute = loop->getDiscardableAttr(kStatedPeriodAttr);
  if (!attribute) [[likely]]
    return mlir::success();
  if (mlir::failed(verifyStatedPeriod(loop, attribute)))
    return mlir::failure();
  int64_t trips = constantTripCount(loop).value_or(0);
  if (trips < 1)
    return mlir::success();
  int64_t period = mlir::cast<mlir::IntegerAttr>(attribute).getInt();
  Undelay undelay;
  undelay.of(loop);
  AllocationTracer trace;
  Round round = readRound(loop, trips > 1 ? period : 0, undelay, trace);
  if (round.apart && round.found > period)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it needs " << round.found
           << " (" << round.found - period
           << " more); raise pulse.period_cycles or shorten the round";
  if (round.apart)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and its operations repeat every "
           << round.found;
  // A round may run on while the next starts, but not on a line the next
  // round plays on: each line's ops of one round end before its ops of the
  // next begin.
  if (trips > 1 && round.held > period)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it holds a line for "
           << round.held << " (" << round.held - period
           << " more); raise pulse.period_cycles or shorten the round";
  // Each line and tone the body uses leaves the loop once its last round
  // is done with it.
  mlir::Block *body = loop.getBody();
  for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (!isLineOrTone(argument.getType()) ||
        llvm::all_of(argument.getUsers(), [&](mlir::Operation *user) {
          return user == body->getTerminator();
        }))
      continue;
    mlir::Operation *line = trace(argument);
    bool tone = mlir::isa<ToneType>(argument.getType());
    auto done = line ? round.done.find({line, tone ? 1 : 0}) : round.done.end();
    if (done == round.done.end())
      continue;
    int64_t leaves = done->second + (trips - 1) * period;
    for (mlir::Operation *user : loop.getResult(index).getUsers()) {
      std::optional<int64_t> from = firstOn(user, line, tone, undelay, trace);
      if (from && *from < leaves)
        return loop.emitError("this loop states a period of ")
               << period << " cycles, and an operation on a line it uses "
               << "starts at cycle " << *from << ", before the loop's last "
               << "round is done with the line at " << leaves;
    }
  }
  return mlir::success();
}

/// One round of each scf.for of `module`, each before the loops in it: the
/// cycle its first op starts (-1: nothing in it runs), the least cycles
/// between round starts it needs (the most cycles one round holds a line:
/// rounds may overlap, but not on a line), and the cycles between the
/// starts of its rounds as scheduled (0: not known). Each op is read where
/// the schedule passes shaped it, before line delays.
void readLoopRounds(
    mlir::ModuleOp module,
    llvm::function_ref<void(mlir::scf::ForOp, int64_t, int64_t, int64_t)>
        each) {
  Undelay undelay;
  AllocationTracer trace;
  module->walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp loop) {
    undelay.of(loop);
    Round round = readRound(loop, 0, undelay, trace);
    each(loop, round.first.value_or(-1), round.held, round.repeat.value_or(0));
  });
}

} // namespace pulse
