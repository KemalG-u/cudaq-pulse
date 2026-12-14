// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Frame changes on the timeline of a scheduled program.
//
// The four frame changes (shift_phase, set_phase, shift_frequency and
// set_frequency) take no time. Once the program is scheduled each gets a
// place on its tone's timeline, as `start_cycles`, `duration_cycles` = 0 and
// `period_cycles` in loops: where it is made, as the frame accrues phase at
// its new frequency from there. That is where its tone is free, the end of
// the latest drive or readout on it, or, when later, where the program
// reaches it on the tone's line (its own line, else the line it last or
// next plays on), after the waits, pulses and syncs before it there, and
// after the readouts it depends on (in an arm of a branch on one, or with
// a value computed from one) once their outcomes are usable, where the
// schedule starts an op in such an arm: the feedback latency after the
// readout ends; never later than the drive or readout that
// plays with it. On lines with a delay each line's timeline starts its
// delay late: its first op, and the sync it reaches, that much after the
// schedule places them. So a frequency changed before a wait and changed back
// after it runs at the changed frequency through the wait. Where that time
// is not one pattern over the iterations of a loop (a change before the
// first pulse of an iteration on a tone the previous iteration played), the
// change is placed at the start of the next drive or readout that plays
// with it. Never before its line is ready: so `start_cycles` is the cycle
// the change takes effect at, in the export and the simulator alike (but a
// drive on another line that plays with it sooner holds it there). In a
// kept loop, where its line, or a tone the rounds carry, is free is read at
// the first, the second and the last round of each loop (a late round from
// the two before it), and the change takes the earliest start and periods
// that no round is before; where that cannot be read (rounds known only
// when the program runs), one pattern found from the line's ops, else the
// next op on the line, else the drive or readout that plays with it, else
// the program's end. A kept loop's round makes no change of a tone before
// the round before made its own (roundFloors). Where neither its tone nor
// its line says when it is free, a change is at the start of each
// iteration, or, where it depends on readouts, once they are in. The
// changes a kept loop makes in every round at one cycle, on a tone it does
// not play, are made once after it (mergeRoundsAtOneCycle). A change takes
// no time: no drive, readout, loop or program starts, ends or lasts
// otherwise for it.
//
// Where the program's timing can move while it runs (a wait whose length is
// an answer of a classical call, an answer waited for as long as it takes),
// what follows on that timeline is a segment of its own, which starts when
// that point is passed. A change written after such a point is made no
// earlier than its segment starts, however early its tone and its line are
// free: the controller reaches the change only then. So the time from the
// change to the drive or readout that plays with it is the same however
// long the wait or the answer takes, and so is the phase the tone gains in
// it; and the change has one time whether the loop around it is kept or
// written out.
//
// A change that a drive or readout plays with, later in the shot or in a
// later iteration of a loop, is folded by the export into that pulse's
// frame. Every change is kept, including one that no drive or readout
// plays with on some path: the program says it, so it is meant. The export
// gives each such execution as a frame update of its own, from what this
// pass decides on the code alone:
//
// - A change no drive or readout can play with is marked `pulse.unconsumed`
//   and is a frame update where it is made.
// - The changes a loop carries out of its last iteration to nothing that
//   plays with them are listed on the loop (`pulse.exit_updates`), and are
//   frame updates after it.
// - The changes made before a branch that one arm, and nothing after the
//   branch, plays with are listed on the other arm (`pulse.then_updates`,
//   `pulse.else_updates`, also for an if without an else), and are frame
//   updates at its start.
//
// The listed changes carry an id (`pulse.carried`), and every loop around
// one lists it (`pulse.carried_in`). A change pending on a path this does
// not follow exactly (one that a loop carries through a branch, or out of
// a loop whose iterations do not play its tone) is marked
// `pulse.unconsumed` instead: a frame update at each execution, which the
// pulse that plays with it on another path takes as well. A controller
// whose frames persist from one shot to the next declares it with the
// module's `pulse.persistent_frames`: then nothing is marked, and the
// export gives instead the frame each tone ends the shot in.
//
// A module another compiler scheduled has its frame changes placed already,
// and none of these marks: what it carries under their names is not read.
// `markFrameUpdates` sets the marks as the pass does, in place of those its
// frame changes, loops and branches carry, each change staying where it is
// written.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/thread.h"

#include <array>
#include <optional>

#if PULSE_COUPLED == 0
namespace pulse {
namespace coupled {
/// The phase and frequency changes of the tones of a module that holds a
/// coupling line: this file compiled as the variant that knows its ops
/// (Variant.h). Whether it changed the module. With `place` each change gets
/// its place, an outcome usable `latency` cycles after its readout ends;
/// either way the marks are set again from the code.
bool placeToneChanges(mlir::ModuleOp module, bool place, int64_t latency);
} // namespace coupled
} // namespace pulse
#endif

namespace pulse {
/// Whether a pulse.call has been verified in this process
/// (PulseCallOp.cpp), and what stands in for the placed calls of a copy of
/// a module (ScheduleCalls.cpp).
bool callsVerified();
mlir::FailureOr<bool> standInForCalls(mlir::ModuleOp standing);
} // namespace pulse

namespace {

#if PULSE_COUPLED
/// Whether `change` changes the drive tone of a qudit that the tone of a
/// coupling line follows (the decoder marks it, `pulse.followed`): it counts
/// for the pump from where it is placed, so a change where the tone has no
/// time of its own is placed where the program reaches it on the tone's
/// line.
bool followedChange(mlir::Operation *change) {
  return change->hasAttr(pulse::kFollowedAttr);
}
#endif

bool isFrameChange(mlir::Operation *op) {
  return mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                   pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op);
}

bool isPulse(mlir::Operation *op) {
  return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op);
}

// A drive, readout and probe take their line, waveform and tone in that
// order.
mlir::Value toneOf(mlir::Operation *pulse) { return pulse->getOperand(2); }

mlir::Value lineOf(mlir::Operation *pulse) { return pulse->getOperand(0); }

/// The iteration arg of the loop that `use` passes a value into, or null
/// when `use` is not an init arg of an `scf.for`.
mlir::Value enteredAs(mlir::OpOperand &use) {
  auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
  if (!loop || use.getOperandNumber() < loop.getNumControlOperands())
    return {};
  return loop.getRegionIterArg(use.getOperandNumber() -
                               loop.getNumControlOperands());
}

/// The first pulse that plays with `tone`, depth first through its uses in
/// order: a use `plays(use)` answers, and the value `onward(use)` gives (or
/// null) is followed. Each value's answer, null when none, is kept in
/// `known`. A tone changed many times is a chain as long as the program, so
/// the walk keeps its own stack rather than the thread's.
template <typename Plays, typename Onward>
mlir::Operation *
firstOnward(mlir::Value tone,
            llvm::DenseMap<mlir::Value, mlir::Operation *> &known, Plays plays,
            Onward onward) {
  if (auto found = known.find(tone); found != known.end())
    return found->second;
  struct Step {
    mlir::Value value;
    mlir::Value::use_iterator next;
  };
  llvm::SmallVector<Step, 8> stack{{tone, tone.use_begin()}};
  // What the value just finished answered, for the one that followed it.
  mlir::Operation *answer = nullptr;
  bool answered = false;
  while (true) {
    Step &step = stack.back();
    mlir::Operation *first = nullptr;
    bool deeper = false;
    if (!(answered && (first = answer))) {
      while (step.next != step.value.use_end()) {
        mlir::OpOperand &use = *step.next++;
        if (plays(use)) {
          first = use.getOwner();
          break;
        }
        mlir::Value next = onward(use);
        if (!next)
          continue;
        if (auto found = known.find(next); found != known.end()) {
          if ((first = found->second))
            break;
          continue;
        }
        stack.push_back({next, next.use_begin()});
        deeper = true;
        break;
      }
    }
    answered = false;
    if (deeper)
      continue;
    known[step.value] = first;
    stack.pop_back();
    if (stack.empty())
      return first;
    answer = first;
    answered = true;
  }
}

bool isLine(mlir::Value value) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::MoveLineType>(value.getType()) ||
         (pulse::kCoupled &&
          mlir::isa<pulse::CouplingLineType>(value.getType()));
}

/// A time in every iteration of the enclosing loops: `base` plus k_l times
/// `periods[l]`, outermost first.
struct Time {
  int64_t base = 0;
  llvm::SmallVector<int64_t, 2> periods;
};

/// Whether `a` is at or after `b` in every iteration, both with a period
/// for each of the same loops.
bool notBefore(const Time &a, const Time &b) {
  if (a.base < b.base)
    return false;
  for (auto [x, y] : llvm::zip_equal(a.periods, b.periods))
    if (x < y)
      return false;
  return true;
}

bool passesThrough(mlir::scf::ForOp loop, unsigned index);

/// Where the program makes each frame change on the line of its tone: the
/// version of that line current there, after the ops before the change on
/// it. The tone's line is its own, from `pulse.get_drive_line` or
/// `pulse.get_readout_line`; for a tone of its own (`pulse.tone`) it is the
/// line the tone last played on, else the one it next plays on.
///
/// With `segments`, for a module that can hold classical calls, also the
/// point that opens the segment each change is in by program order: the
/// latest wait whose length is an answer, or answer waited for as long as
/// it takes, before the change on the timeline of its tone.
class LinesAtChanges {
public:
  LinesAtChanges(mlir::func::FuncOp function, bool segments)
      : segments(segments) {
    if (segments) {
      mlir::MLIRContext *context = function->getContext();
      timeline = mlir::StringAttr::get(context, classical::kTimelineAttr);
      variable = mlir::StringAttr::get(context, "classical.variable");
      blocking = mlir::StringAttr::get(context, "classical.blocking");
    }
    for (mlir::Block &block : function.getBody())
      walk(block);
  }

  mlir::Value at(mlir::Operation *change) const { return lines.lookup(change); }

  /// The op that opens the segment `change` is in, or null in the first.
  mlir::Operation *opener(mlir::Operation *change) const {
    return openers.lookup(change);
  }

  /// Whether `change` is in another segment than the branch `site`, whose
  /// arms would list it at their start.
  bool crosses(mlir::Operation *change, mlir::Operation *site) {
    auto found = listed.find(site);
    if (found == listed.end())
      return false;
    return found->second.lookup(timelineOf(change)) != openers.lookup(change);
  }

private:
  pulse::AllocationTracer trace;
  /// The current version of each line, by its acquisition, and the earlier
  /// ones replaced, undone when a region is left.
  llvm::DenseMap<mlir::Operation *, mlir::Value> current;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> replaced;
  llvm::DenseMap<mlir::Operation *, mlir::Value> lines;
  bool segments;
  mlir::StringAttr timeline, variable, blocking;
  /// The latest op that opened a segment on each timeline, in program
  /// order, and the one before each change.
  llvm::SmallDenseMap<int64_t, mlir::Operation *, 2> opened;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> openers;
  /// What `opened` held where a branch starts, once a segment was opened.
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallDenseMap<int64_t, mlir::Operation *, 2>>
      listed;

  /// Whether `op` opens a segment: a scheduled wait whose length is an
  /// answer of a classical call, or answer waited for as long as it takes.
  bool opens(mlir::Operation *op) const {
    if (mlir::isa<pulse::WaitOp>(op))
      return op->getDiscardableAttr(variable) && pulse::hasStart(op);
    return mlir::isa<classical::WaitOp>(op) &&
           op->getDiscardableAttr(blocking) && pulse::hasStart(op);
  }

  /// The timeline `op` is on, as the listing of segments numbers it: its
  /// own, else that of the line or tone it takes.
  int64_t timelineOf(mlir::Operation *op) {
    if (op->getDiscardableAttr(timeline))
      return classical::intAttr(op, timeline);
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::MoveLineType>(operand.getType())) {
        mlir::Operation *allocation = trace(operand);
        return allocation ? classical::intAttr(allocation, timeline) : 0;
      }
    return 0;
  }

  void note(mlir::Value value) {
    if (!isLine(value))
      return;
    if (mlir::Operation *line = trace(value)) {
      mlir::Value &version = current[line];
      replaced.emplace_back(line, version);
      version = value;
    }
  }

  void walk(mlir::Block &block) {
    for (mlir::BlockArgument argument : block.getArguments())
      note(argument);
    for (mlir::Operation &op : block) {
      if (isFrameChange(&op)) {
        if (mlir::Operation *line = lineOfTone(&op))
          if (mlir::Value version = current.lookup(line))
            lines[&op] = version;
        if (!opened.empty())
          if (mlir::Operation *opener = opened.lookup(timelineOf(&op)))
            openers[&op] = opener;
        continue;
      }
      // One question at an op of a module without a classical function, as
      // before a branch could be in another segment than a change.
      if (segments) {
        if (opens(&op))
          opened[timelineOf(&op)] = &op;
        else if (!opened.empty() && mlir::isa<mlir::scf::IfOp>(op))
          listed[&op] = opened;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region) {
          size_t mark = replaced.size();
          walk(inner);
          while (replaced.size() > mark) {
            auto [line, version] = replaced.pop_back_val();
            current[line] = version;
          }
        }
      for (mlir::Value result : op.getResults())
        note(result);
    }
  }

  /// The acquisition of the line `change` is made on, or null.
  mlir::Operation *lineOfTone(mlir::Operation *change) {
    mlir::Value tone = change->getOperand(0);
    if (mlir::Operation *line = trace(tone))
      return line;
    // The last pulse before it, through the frame changes and the loops
    // that pass the tone on, as in the loops written out: a loop's result
    // is what its body yields, and the iteration arg of a loop that does
    // not drive the tone is the value the loop is entered with. Each
    // value's is found once: a tone of its own changed many times would
    // else be followed back to its start from every change on it.
    llvm::SmallVector<mlir::Value, 4> path;
    mlir::Operation *last = nullptr;
    for (mlir::Value value = tone;;) {
      if (auto found = pulsesBefore.find(value); found != pulsesBefore.end()) {
        last = found->second;
        break;
      }
      path.push_back(value);
      mlir::Operation *def = value.getDefiningOp();
      if (auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(def)) {
        value = loop.getBody()->getTerminator()->getOperand(
            mlir::cast<mlir::OpResult>(value).getResultNumber());
        continue;
      }
      if (!def) {
        auto argument = mlir::cast<mlir::BlockArgument>(value);
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (loop && argument.getArgNumber() > 0 &&
            passesThrough(loop, argument.getArgNumber() - 1)) {
          value = loop.getInitArgs()[argument.getArgNumber() - 1];
          continue;
        }
        break;
      }
      if (!isFrameChange(def)) {
        if (isPulse(def))
          last = def;
        break;
      }
      value = def->getOperand(0);
    }
    for (mlir::Value value : path)
      pulsesBefore[value] = last;
    if (last)
      return trace(lineOf(last));
    if (mlir::Operation *next = nextPulse(change->getResult(0)))
      return trace(lineOf(next));
    return nullptr;
  }

  /// The first pulse that plays with `tone`, through the frame changes and
  /// into the loops it is passed to. Each value's is found once, as the
  /// last pulse before a change.
  mlir::Operation *nextPulse(mlir::Value tone) {
    return firstOnward(
        tone, pulsesAfter,
        [](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isPulse(user) && toneOf(user) == use.get();
        },
        [](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isFrameChange(user) ? user->getResult(0) : enteredAs(use);
        });
  }

  /// The pulse each tone value was last played by before it, and the one
  /// that next plays with it, or null: what lineOfTone() found.
  llvm::DenseMap<mlir::Value, mlir::Operation *> pulsesBefore, pulsesAfter;
};

/// Whether iteration arg `index` of `loop` reaches the yield through frame
/// changes alone: no pulse in the body plays on that tone.
bool passesThrough(mlir::scf::ForOp loop, unsigned index) {
  mlir::Value value = loop.getBody()->getTerminator()->getOperand(index);
  while (mlir::Operation *def = value.getDefiningOp()) {
    if (!isFrameChange(def))
      return false;
    value = def->getOperand(0);
  }
  return value == loop.getRegionIterArg(index);
}

/// When the outcome of a readout is usable, as the schedule passes start an
/// op in a branch on it: `latency` cycles after the readout ends, or on
/// several controllers the reader's own latency and the time the outcome
/// takes to reach the controller of the line; and on a readout line with a
/// fine delay, that delay (the line's whole cycles of delay are in the
/// readout's place already). The module's control system is read at the
/// first readout a change depends on. An op on the change's line starts
/// there as the schedule passes place it: on its controller's grid, then
/// later by the line's delay.
class Outcomes {
public:
  Outcomes(mlir::ModuleOp module, int64_t latency)
      : module(module), latency(latency) {}

  /// The cycles from the end of `readout` as placed until its outcome is
  /// usable on the controller of `line` (null: on any), before the line's
  /// grid and delay (see `onLine`).
  LLVM_ATTRIBUTE_NOINLINE int64_t after(mlir::Operation *readout,
                                        mlir::Value line) {
    load();
    mlir::Value read = readout->getOperand(0);
    int64_t wait = latency;
    if (controllers->enabled()) {
      int64_t reader = controllers->of(read, trace);
      wait = controllers->own(reader) +
             controllers->extra(reader, line ? controllers->of(line, trace)
                                             : int64_t{-1});
    }
    if (clocks->readoutReady.empty())
      return wait;
    mlir::Operation *allocation = trace(read);
    int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
    auto of = [qudit](llvm::ArrayRef<int64_t> table) {
      return qudit >= 0 && qudit < static_cast<int64_t>(table.size())
                 ? table[qudit]
                 : 0;
    };
    return wait + of(clocks->readoutReady) - of(clocks->readoutDelay);
  }

  /// What `after` and `onLine` read of `line`: whether there is a line,
  /// the controller `after` takes it to be on, the grid `onLine` rounds up
  /// to, and the delay `onLine` adds after that. Lines of the same class
  /// give the same times.
  std::array<int64_t, 4> lineClass(mlir::Value line) {
    if (!line)
      return {0, 0, 0, 0};
    load();
    int64_t on = controllers->enabled() ? controllers->of(line, trace) : 0;
    int64_t step = grid->enabled() ? grid->of(line, trace) : 0;
    // onLine(line, floor) is floor rounded up to the grid, plus this.
    return {1, on, step, onLine(line, 0)};
  }

  /// Where an op on `line` scheduled no earlier than `floor` starts: the
  /// first instant of its controller's grid from `floor`, plus the line's
  /// delay. `floor` itself for a null line.
  LLVM_ATTRIBUTE_NOINLINE int64_t onLine(mlir::Value line, int64_t floor) {
    if (!line)
      return floor;
    load();
    if (grid->enabled())
      floor = pulse::LineGrid::roundUp(floor, grid->of(line, trace));
    if (!clocks->delayed())
      return floor;
    mlir::Operation *allocation = trace(line);
    if (!allocation)
      return floor;
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetCouplingLineOp>(allocation))
      return floor + pulse::couplingFact(allocation, "delay_cycles", 0);
#endif
    int64_t qudit = pulse::quditOf(allocation);
    const llvm::SmallVector<int64_t> &delays =
        mlir::isa<pulse::GetDriveLineOp>(allocation) ? clocks->driveDelay
                                                     : clocks->readoutDelay;
    return qudit >= 0 && qudit < static_cast<int64_t>(delays.size())
               ? floor + delays[qudit]
               : floor;
  }

  /// The delay of the line `line` is a version of, in program cycles: 0
  /// for an undelayed line or a value of no line. A version of a delayed
  /// line is free on that line's own timeline, which starts that much later
  /// (an op on it starts its delay after the schedule places it).
  int64_t delayOf(mlir::Value line) {
#if !PULSE_COUPLED
    if (!delayed())
      return 0;
#endif
#if PULSE_COUPLED
    if (mlir::Operation *allocation = trace(line);
        allocation && mlir::isa<pulse::GetCouplingLineOp>(allocation))
      return pulse::couplingFact(allocation, "delay_cycles", 0);
#endif
    if (!delayed())
      return 0;
    mlir::Operation *allocation = trace(line);
    if (!mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
            allocation))
      return 0;
    int64_t qudit = pulse::quditOf(allocation);
    const llvm::SmallVector<int64_t> &shifts =
        mlir::isa<pulse::GetDriveLineOp>(allocation) ? delays->first
                                                     : delays->second;
    return qudit >= 0 && qudit < static_cast<int64_t>(shifts.size())
               ? shifts[qudit]
               : 0;
  }

  /// Whether a drive or readout line of the module has a delay (a coupling
  /// line states its own), read once.
  bool delayed() {
    if (!delays) [[unlikely]] {
      delays.emplace();
      // The delays are read only where some line states one.
      pulse::ControlSystemAttr system =
          module ? pulse::controlSystemOf(module) : pulse::ControlSystemAttr();
      if (system && llvm::any_of(system.getLines(), [](pulse::LineAttr line) {
            return line.getDelayCycles() != 0;
          })) {
        const pulse::ClockAttributes stated(module);
        if (stated.delayed())
          *delays = {stated.driveDelay, stated.readoutDelay};
      }
    }
    return !delays->first.empty() || !delays->second.empty();
  }

private:
  void load() {
    if (clocks)
      return;
    clocks.emplace(module);
    controllers.emplace(*clocks);
    grid.emplace(*clocks);
  }

  mlir::ModuleOp module;
  int64_t latency;
  std::optional<pulse::ClockAttributes> clocks;
  std::optional<pulse::Controllers> controllers;
  std::optional<pulse::LineGrid> grid;
  /// delayOf's drive and readout delays by qudit, read once.
  std::optional<
      std::pair<llvm::SmallVector<int64_t>, llvm::SmallVector<int64_t>>>
      delays;
  pulse::AllocationTracer trace;
};

/// Where a change's first round of its innermost loop starts when it is
/// placed apart from the pattern of the others, if a pass says so; such a
/// change keeps its place.
constexpr llvm::StringLiteral kFirstStart = "pulse.first_start_cycles";

/// The names of the attributes the pass sets, interned once a run.
struct Names {
  explicit Names(mlir::MLIRContext *context)
      : unconsumed(mlir::StringAttr::get(context, "pulse.unconsumed")),
        carried(mlir::StringAttr::get(context, "pulse.carried")),
        carriedIn(mlir::StringAttr::get(context, "pulse.carried_in")),
        exitUpdates(mlir::StringAttr::get(context, "pulse.exit_updates")),
        thenUpdates(mlir::StringAttr::get(context, "pulse.then_updates")),
        elseUpdates(mlir::StringAttr::get(context, "pulse.else_updates")) {}

  /// The marks, which a run first removes.
  mlir::StringAttr unconsumed, carried, carriedIn, exitUpdates, thenUpdates,
      elseUpdates;
  std::array<mlir::StringAttr, 6> marks() const {
    return {unconsumed,  carried,     carriedIn,
            exitUpdates, thenUpdates, elseUpdates};
  }
};

/// The changes of a tone that the value `tone` carries first meets, in
/// program order: through the loops it enters, and on after a loop or
/// branch inside the block of `tone` that hands it on unchanged (a loop
/// whose changes were merged after it); none past a drive or readout.
void firstChanges(mlir::Value tone,
                  llvm::SmallVectorImpl<mlir::Operation *> &found,
                  mlir::Operation *scope = nullptr) {
  if (!scope)
    scope = tone.getParentBlock()->getParentOp();
  for (mlir::OpOperand &use : tone.getUses()) {
    mlir::Operation *user = use.getOwner();
    if (isFrameChange(user) && use.getOperandNumber() == 0) {
      if (!llvm::is_contained(found, user))
        found.push_back(user);
    } else if (mlir::Value entered = enteredAs(use)) {
      firstChanges(entered, found, scope);
    } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
      // Once for a branch both of whose arms hand it on.
      unsigned index = use.getOperandNumber();
      mlir::Operation *parent = user->getParentOp();
      auto branch = mlir::dyn_cast<mlir::scf::IfOp>(parent);
      if (branch && user->getParentRegion() == &branch.getElseRegion() &&
          branch.thenYield().getOperand(index) == tone)
        continue;
      if (parent != scope &&
          mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(parent))
        firstChanges(parent->getResult(index), found, scope);
    }
  }
}

/// The changes that last made the value `tone`: through the arms of a
/// branch and the last round of a loop; none past a drive or readout.
void lastChanges(mlir::Value tone,
                 llvm::SmallVectorImpl<mlir::Operation *> &found,
                 unsigned depth = 0, bool throughPulses = false) {
  mlir::Operation *def = tone.getDefiningOp();
  if (!def || depth > 64)
    return;
  unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
  if (isFrameChange(def)) {
    found.push_back(def);
  } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
    if (branch.getElseRegion().empty())
      return;
    lastChanges(branch.thenYield().getOperand(index), found, depth + 1,
                throughPulses);
    lastChanges(branch.elseYield().getOperand(index), found, depth + 1,
                throughPulses);
  } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
    lastChanges(loop.getBody()->getTerminator()->getOperand(index), found,
                depth + 1, throughPulses);
  } else if (throughPulses && isPulse(def) && index == 1) {
    // Through the pulse that plays the tone: a change kept later than it
    // is still the tone's last.
    lastChanges(toneOf(def), found, depth + 1, throughPulses);
  }
}

/// The changes that made the value `tone` last, as lastChanges finds them,
/// also through the loops it is carried into or only handed on by (their
/// first round's tone).
void changesBefore(mlir::Value tone,
                   llvm::SmallVectorImpl<mlir::Operation *> &found,
                   unsigned depth = 0) {
  if (depth > 64)
    return;
  if (auto carried = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        carried.getOwner()->getParentOp());
    if (loop && carried.getArgNumber() > 0)
      changesBefore(loop.getInitArgs()[carried.getArgNumber() - 1], found,
                    depth + 1);
    return;
  }
  mlir::Operation *def = tone.getDefiningOp();
  unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
  if (isFrameChange(def)) {
    found.push_back(def);
  } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
    if (branch.getElseRegion().empty())
      return;
    changesBefore(branch.thenYield().getOperand(index), found, depth + 1);
    changesBefore(branch.elseYield().getOperand(index), found, depth + 1);
  } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
    changesBefore(loop.getBody()->getTerminator()->getOperand(index), found,
                  depth + 1);
  }
}

/// A line version and the round of each loop around it (at most twelve), as
/// cyclesAt keeps what it found.
struct ReadyKey {
  void *value;
  std::array<int64_t, 12> rounds;
  unsigned size;
  bool operator==(const ReadyKey &other) const {
    return value == other.value && size == other.size &&
           std::equal(rounds.begin(), rounds.begin() + size,
                      other.rounds.begin());
  }
};

struct ReadyKeyInfo {
  static ReadyKey getEmptyKey() {
    return {llvm::DenseMapInfo<void *>::getEmptyKey(), {}, 0};
  }
  static ReadyKey getTombstoneKey() {
    return {llvm::DenseMapInfo<void *>::getTombstoneKey(), {}, 0};
  }
  static unsigned getHashValue(const ReadyKey &key) {
    uint64_t hash = reinterpret_cast<uintptr_t>(key.value) >> 4;
    for (unsigned i = 0; i < key.size; ++i)
      hash =
          (hash ^ static_cast<uint64_t>(key.rounds[i])) * 0x9E3779B97F4A7C15ULL;
    return static_cast<unsigned>(hash ^ (hash >> 32));
  }
  static bool isEqual(const ReadyKey &a, const ReadyKey &b) { return a == b; }
};

/// What a loop reading needs of a loop: the lines and the tones it takes
/// from outside and their places in those lists, the period of each loop
/// around it and its own, and the drives, readouts and waits in it that
/// the rounds around it move by other periods than theirs.
struct LoopShape {
  llvm::SmallVector<mlir::Value, 4> lines, tones;
  llvm::SmallDenseMap<mlir::Value, unsigned, 4> lineAt, toneAt;
  llvm::SmallVector<int64_t, 6> outer;
  int64_t period = 0;
  llvm::SmallVector<mlir::Operation *, 2> moved;
};

/// A loop read once for where the lines (or the versions of a tone) it
/// takes from outside are free (`loop` is the function where it is its
/// body, without a shape): the rounds of the loops around it move every op
/// in it by their periods, so its rounds find the same wherever those are,
/// less those rounds' periods, and what it finds is kept relative to them.
struct LoopReading {
  mlir::Operation *loop = nullptr;
  const LoopShape *shape = nullptr;
  /// Where each line (or tone version) it takes is free, less the rounds
  /// around the loop times their periods, then how much further each op it
  /// holds that they move by other periods is.
  llvm::SmallVector<std::optional<int64_t>, 4> inputs;
  llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 2> moved;
  /// Where a value of the loop's own body is free, by value and round,
  /// less the rounds around the loop times their periods.
  llvm::SmallDenseMap<std::pair<void *, int64_t>, std::optional<int64_t>, 16>
      found;
  /// The loops in its body, read at one of its rounds.
  llvm::SmallDenseMap<std::pair<mlir::Operation *, int64_t>, LoopReading *, 4>
      inner;
};

/// Loop readings, one for each loop and what it takes, and the shapes of
/// the loops.
struct LoopReadings {
  std::deque<LoopReading> store;
  std::map<std::pair<mlir::Operation *,
                     llvm::SmallVector<std::optional<int64_t>, 4>>,
           LoopReading *>
      byInputs;
  llvm::DenseMap<mlir::Operation *, LoopReading *> functions;
  std::map<mlir::Operation *, LoopShape> shapes;
  /// For a tone: the ops in each loop that the rounds around it move by
  /// other periods, of those the tone's versions come from.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *, 2>>
      moved;
  void clear() {
    store.clear();
    byInputs.clear();
    functions.clear();
    moved.clear();
  }
};

/// What reading the lines finds, at the rounds read: a line is where its
/// pulses, waits and syncs put it, whatever the places of the changes, so
/// one run of the pass keeps it for every function and for placing again
/// after the merge.
struct LineReadings {
  /// The loops read for lines.
  LoopReadings loops;
  /// cyclesAt's found values, by line version and round.
  llvm::DenseMap<ReadyKey, std::optional<int64_t>, ReadyKeyInfo> cycles;
};

class FramePlacement {
public:
#if PULSE_COUPLED
  /// Whether a drive at a coupling line's tone plays in the function: only
  /// then is a followed change placed as the rounds written out place it.
  bool pumped = false;
#endif
  FramePlacement(mlir::MLIRContext *context, const Names &names,
                 Outcomes &outcomes, LineReadings *readings = nullptr)
      : i64(mlir::IntegerType::get(context, 64)), context(context),
        names(names), outcomes(outcomes),
        lineReadings(readings ? *readings : ownReadings) {}

  /// Counts an op of the function, met in the order changes are placed:
  /// measured walks the values until its walks have gone through four
  /// times the ops met.
  void met() { ++ops; }
  void metAs(const FramePlacement &other) { ops = other.ops; }

  /// Whether a change in a loop was placed: only then can rounds be
  /// placed out of order (roundFloors).
  bool inLoops = false;

  /// Keeps `change` where it is placed, as this pass would have placed it.
  void keep(mlir::Operation *change) {
    inLoops |= !pulse::enclosingLoops(change).empty();
    placedNow.insert(change);
  }

  /// Places `change`, made where `line` (null if none) is the version of
  /// its tone's line, in the segment `opener` (null in the first) opens.
  void place(mlir::Operation *change, mlir::Value line,
             mlir::Operation *opener) {
    size_t depth = pulse::enclosingLoops(change).size();
    inLoops |= depth > 0;
#if PULSE_COUPLED
    if (pulse::kCoupled && pumped && followedChange(change))
      return placeFollowed(change, line, opener, depth);
#endif
    mlir::Operation *source = nullptr;
    // Where the program reaches the change on its tone's line, after the
    // waits, pulses and syncs before it there: no round makes it earlier.
    mlir::Operation *by = nullptr;
    bool fallback = false, unread = false;
    std::optional<Time> time = freeAt(change->getOperand(0));
    // A tone a kept loop's rounds carry: where it is free read at the
    // rounds that bound it, as its line is.
    std::optional<Time> reached;
    bool fromRounds = false;
    if (line && !(time && sameOp(line, change->getOperand(0)))) {
      reached = lineReady(change, line, depth, by, time);
      fromRounds = reached && readRounds;
      // Never from its tone alone: where its line is free is not
      // known, by the drive or readout that plays with it (in its round,
      // the next round, or after the loops), else once every op of the
      // program has ended.
      if (!reached) {
        by = change;
        unread = true;
        reached = nextPulse(change->getResult(0), depth);
        if (!reached && depth)
          reached = pulseAfter(change, depth);
        if (!reached)
          reached = Time{programEnd(change), {}};
        reached->periods.resize(depth, 0);
      }
    } else if (line) {
      by = line.getDefiningOp();
    }
    // A tone a kept loop's rounds carry: on its own line, which only that
    // line plays it on, and changed last in an earlier round, free no
    // later than the line (where the line was read); else read at the
    // rounds that bound it, as its line is.
    bool read = false, toneFromLine = false;
    if (!time && depth) {
      llvm::SmallVector<mlir::Operation *, 2> before;
      bool own = reached && !unread && ownTone(change->getOperand(0), line);
      if (own)
        changesBefore(change->getOperand(0), before);
      if (own && before.empty()) {
        time = reached;
        read = true;
        toneFromLine = true;
      } else {
        toneAt.clear();
        if ((time = sampledReady(change, change->getOperand(0), depth)))
          read = true;
      }
    }
    if (time) {
      source = read ? change : sourceOf(change->getOperand(0));
      time->periods.resize(depth, 0);
      if (afterLastChanges(change, *time, depth))
        source = change;
      mlir::Operation *readout = nullptr;
      if (std::optional<Time> known = measured(change, line, depth, readout)) {
        llvm::SmallVector<mlir::scf::ForOp> loops =
            pulse::enclosingLoops(change);
        if (later(*known, reached)) {
          reached = std::move(known);
          by = readout;
          fromRounds = false;
        } else if (!notBefore(*reached, *known) &&
                   !atOrAfter(*reached, *known, loops)) {
          // Neither in every round: the later of the two in each round.
          reached = atOrAfter(*known, *reached, loops)
                        ? std::move(*known)
                        : laterOfBoth(*reached, *known, loops);
          by = readout;
          fromRounds = false;
        }
      }
      // A place past the drive or readout that plays with the change in
      // some round (in its round, the next, or after the loops), or one
      // that makes a round's change before the round before's last, where
      // the line's or the tone's pattern was read from the rounds: another
      // no earlier than both at the rounds read, ordered, and no later than
      // that pulse.
      bool toneRead = read && !toneFromLine;
      if (depth && reached && (fromRounds || toneRead)) {
        llvm::SmallVector<mlir::scf::ForOp> loops =
            pulse::enclosingLoops(change);
        std::optional<Time> next = nextPulse(change->getResult(0), depth);
        if (!next)
          next = pulseAfter(change, depth);
        std::optional<Time> bound = atOrAfter(*time, *reached, loops) ? time
                                    : atOrAfter(*reached, *time, loops)
                                        ? reached
                                        : latestOf(*time, *reached);
        llvm::SmallVector<int64_t, 3> trips;
        for (mlir::scf::ForOp loop : loops)
          trips.push_back(tripsOf(loop).value_or(0));
        bool wrong = bound && ((next && !atOrAfter(*next, *bound, loops)) ||
                               !ordered(*bound, trips));
        // In two loops or more, a pattern read from the rounds can rise in
        // each loop by the most any loop's rounds rise, later than every
        // round needs. Where the pattern is later in the last round than
        // the line is there, one no later in any round is taken where there
        // is one (no earlier than the line and the tone at the rounds read,
        // and ordered).
        bool later = false;
        if (bound && !wrong && fromRounds && depth > 1 &&
            llvm::count_if(bound->periods, [](int64_t p) { return p != 0; }) >
                1 &&
            llvm::all_of(trips, [](int64_t count) { return count > 0; })) {
          size_t own = std::min(loopsAround(line), depth);
          llvm::SmallVector<int64_t, 6> last;
          int64_t at = bound->base;
          for (size_t l = 0; l < depth; ++l) {
            if (l < own)
              last.push_back(trips[l] - 1);
            at += bound->periods[l] * (trips[l] - 1);
          }
          // By loops where the line is in two or more and is read so, else
          // round by round.
          std::optional<int64_t> free;
          bool known = false;
          if (own > 1 && isLine(line)) {
            beginLoopReading(line);
            free = loopsAt(
                line, llvm::ArrayRef<mlir::scf::ForOp>(loops).take_front(own),
                last);
            known = !loopFailed;
            outOfStack = false;
          }
          if (!known) {
            budget = kReadyBudget;
            beginReading();
            outOfStack = false;
            free = cyclesAt(line, last);
            known = !outOfStack;
          }
          later = free && known && at > *free;
        }
        if (bound && (wrong || later))
          // A tone free where its line is (its own, not changed before)
          // adds nothing to the line.
          if (std::optional<Time> fit = fitUnder(
                  line, fromRounds, *reached, change->getOperand(0), toneRead,
                  toneFromLine ? Time{std::numeric_limits<int64_t>::min(), {}}
                               : *time,
                  depth, next, loops);
              fit && (wrong || (atOrAfter(*bound, *fit, loops) &&
                                !atOrAfter(*fit, *bound, loops)))) {
            reached = fit;
            time = std::move(fit);
          }
      }
      // Later than its tone is free, and no later than the drive or readout
      // that plays with it (on another line, it can be earlier).
      if (reached)
        bounded(change, *time, *reached, depth, source, by);
      // On lines of different delays the tone can be free only after the
      // drive or readout that plays with the change starts (its last pulse
      // on a line that plays later): the change is made by then.
      if (pulse::kCoupled || outcomes.delayed()) [[unlikely]]
        if (std::optional<Time> next = nextPulse(change->getResult(0), depth);
            next && later(*time, next)) {
          time = std::move(next);
          source = change;
        }
    } else if ((time = nextPulse(change->getResult(0), depth,
                                 /*intoLoops=*/false))) {
      // At the next drive or readout at its own depth: one in a loop
      // inside would hold the change past where the line reaches it.
      source = change;
    } else {
      // When its tone is free is no one pattern (a loop carries the tone
      // through a branch) and no pulse plays with the change: it is made
      // once the measurements it depends on are in, else at the start of
      // each iteration; never before its line reaches it.
      mlir::Operation *readout = nullptr;
      if ((time = measured(change, line, depth, readout)))
        source = readout;
      else
        time = Time{};
      time->periods.resize(depth, 0);
      if (afterLastChanges(change, *time, depth))
        source = change;
      fallback = true;
    }
    finish(change, std::move(*time), source, opener, depth, fallback, reached);
  }

  /// The most steps a reading may be expected to take, as stepsBefore
  /// counts them.
  static constexpr int64_t kReadingSteps = 1 << 14;

  /// The steps a reading can take in the nest of `loop`: for each of up to
  /// five of its rounds (the first four and the last), each op of its body
  /// and the steps of each loop in it.
  int64_t nestSteps(mlir::scf::ForOp loop) {
    if (auto found = nestMemo.find(loop.getOperation());
        found != nestMemo.end())
      return found->second;
    int64_t body = 0;
    loop.getBody()->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        body = std::min(body + nestSteps(inner), kReadingSteps + 1);
        return mlir::WalkResult::skip();
      }
      ++body;
      return mlir::WalkResult::advance();
    });
    int64_t own = std::clamp<int64_t>(tripsOf(loop).value_or(5), 1, 5);
    int64_t steps = std::min(own * body, kReadingSteps + 1);
    nestMemo[loop.getOperation()] = steps;
    return steps;
  }

  /// An estimate, before reading, of the steps a reading for `change` can
  /// take: the most of a nest of loops up to the outermost op around it, in
  /// its function.
  int64_t stepsBefore(mlir::Operation *change) {
    mlir::Operation *top = change;
    while (top->getParentOp() &&
           !mlir::isa<mlir::func::FuncOp>(top->getParentOp()))
      top = top->getParentOp();
    if (auto found = prefixMemo.find(top); found != prefixMemo.end())
      return found->second;
    // Once per block: the most up to each op.
    int64_t most = 0;
    for (mlir::Operation &op : *top->getBlock()) {
      op.walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp loop) {
        most = std::max(most, nestSteps(loop));
        return mlir::WalkResult::skip();
      });
      prefixMemo[&op] = most;
    }
    return prefixMemo[top];
  }
  llvm::DenseMap<mlir::Operation *, int64_t> nestMemo, prefixMemo;

  /// For a change right after a loop or branch: `time` raised to no earlier
  /// than the changes of its tone the loop's last round or the branch's
  /// arms made last (where a branch on a measurement carries the tone, its
  /// tone is read as free before them). Whether it was raised.
  bool afterLastChanges(mlir::Operation *change, Time &time, size_t depth) {
    mlir::Value tone = change->getOperand(0);
    if (!mlir::isa_and_nonnull<mlir::scf::ForOp, mlir::scf::IfOp>(
            tone.getDefiningOp()))
      return false;
    return raiseToChanges(tone, time, pulse::enclosingLoops(change));
  }

  /// `time`, in every round of `loops`, raised to no earlier than the
  /// changes that made `tone` last (as changesBefore finds them, at the
  /// last round of the loops they are in and `loops` are not). Whether it
  /// was raised.
  bool raiseToChanges(mlir::Value tone, Time &time,
                      llvm::ArrayRef<mlir::scf::ForOp> loops) {
    size_t depth = loops.size();
    // Also through a loop that only hands the tone on (its changes merged
    // after it) to the changes before it.
    llvm::SmallVector<mlir::Operation *, 2> tails;
    changesBefore(tone, tails);
    bool raised = false;
    for (mlir::Operation *tail : tails) {
      if (!placedNow.contains(tail) || !pulse::hasStart(tail))
        continue;
      Time last = timeOf(tail, 0);
      llvm::SmallVector<mlir::scf::ForOp> around = pulse::enclosingLoops(tail);
      // Only the loops around both keep their rounds; the tail's others
      // are at their last.
      size_t shared = 0;
      while (shared < depth && shared < around.size() &&
             around[shared] == loops[shared])
        ++shared;
      bool known = true;
      for (size_t l = shared; l < last.periods.size(); ++l) {
        std::optional<int64_t> trips =
            l < around.size() ? tripsOf(around[l]) : std::nullopt;
        if (!trips || *trips <= 0) {
          known = false;
          break;
        }
        last.base += last.periods[l] * (*trips - 1);
      }
      if (!known)
        continue;
      last.periods.resize(shared);
      last.periods.resize(depth, 0);
      if (atOrAfter(time, last, loops))
        continue;
      time = atOrAfter(last, time, loops) ? last : *latestOf(time, last);
      raised = true;
    }
    return raised;
  }

private:
  /// Sets the time of `change`, placed at `placed` from `source`, in each
  /// iteration of the `depth` loops around it. With `fallback`, when its
  /// tone is free is not known and no pulse at its depth plays with it:
  /// where its line reaches it (`reached`), else at the start of each
  /// iteration of a loop it does not depend on; never past the drive or
  /// readout that plays with it. In a loop whose rounds open segments, no
  /// earlier than the start of each round.
  void finish(mlir::Operation *change, Time placed, mlir::Operation *source,
              mlir::Operation *opener, size_t depth, bool fallback = false,
              const std::optional<Time> &reached = std::nullopt) {
    std::optional<Time> time = std::move(placed);
    time->periods.resize(depth, 0);
    if (fallback && reached) {
      bounded(change, *time, *reached, depth, source, source);
    } else if (depth) {
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
      for (size_t l = 0; l < depth; ++l) {
        // A loop that opens segments: a round's change is after the point
        // the round before opened, so no earlier than the round's start.
        bool opening = opensSegments(loops[l]);
        if (!fallback && !opening)
          continue;
        if (!opening &&
            (time->periods[l] != 0 || (source && loops[l]->isAncestor(source))))
          continue;
        if (std::optional<Time> first = firstIteration(loops[l])) {
          // At the start of each iteration: when the tone is free can be
          // later, and a change there could end after the loop.
          Time start = *first;
          start.periods.resize(l + 1);
          start.periods.resize(depth, 0);
          if (!fallback || opening) {
            // Never earlier than where it was.
            if (!notBefore(start, *time))
              start = *latestOf(start, time);
            std::optional<Time> next = nextPulse(change->getResult(0), depth);
            if (next && !notBefore(*next, start))
              continue;
          }
          time = std::move(start);
        }
      }
    }
    // No earlier than its segment starts, and never past the drive or
    // readout that plays with it.
    if (opener) {
      Time start = segmentStart(opener, change, depth);
      if (!notBefore(*time, start)) {
        start.base = std::max(start.base, time->base);
        for (size_t l = 0; l < depth; ++l)
          start.periods[l] = std::max(start.periods[l], time->periods[l]);
        std::optional<Time> next = nextPulse(change->getResult(0), depth);
        if (!next || notBefore(*next, start))
          time = std::move(start);
      }
    }
    // Spacing for an update bus holds a change back (`pulse.hold_cycles`),
    // never past the drive or readout that plays with it, nor past the
    // change of its tone the next round of its loop starts with.
    // (Both are discardable: a change without such attributes has neither.)
    mlir::IntegerAttr hold;
    if (!change->getRawDictionaryAttrs().empty()) {
      change->removeAttr("pulse.hold_stopped");
      hold = change->getAttrOfType<mlir::IntegerAttr>("pulse.hold_cycles");
    }
    if (hold) {
      Time held = *time;
      held.base += hold.getInt();
      std::optional<Time> next = nextPulse(change->getResult(0), depth);
      if (!next || notBefore(*next, held)) {
        if (beforeNextRound(change, held, depth))
          time = std::move(held);
        else
          // Bus spacing names it when it cannot settle.
          change->setAttr("pulse.hold_stopped",
                          mlir::UnitAttr::get(change->getContext()));
      }
    }
    // A loop that states its period repeats each op of its rounds by it:
    // so does a change in it, at the earliest such pattern no round of the
    // one it has is before.
    if (depth) {
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
      bool restated = false;
      for (size_t l = 0; l < depth; ++l) {
        auto stated =
            loops[l]->getAttrOfType<mlir::IntegerAttr>("pulse.period_cycles");
        if (!stated || time->periods[l] == stated.getInt())
          continue;
        int64_t period = stated.getInt();
        int64_t rounds = std::max<int64_t>(
            pulse::constantTripCount(loops[l]).value_or(1) - 1, 0);
        if (time->periods[l] > period)
          time->base += (time->periods[l] - period) * rounds;
        time->periods[l] = period;
        restated = true;
      }
      // There, as late as the drive or readout that plays with it, where
      // that has the same pattern: its line holds it no longer.
      if (restated)
        if (std::optional<Time> next = nextPulse(change->getResult(0), depth);
            next && next->periods == time->periods &&
            atOrAfter(*next, *time, loops))
          time = std::move(next);
    }
    pulse::setTiming(change, time->base, 0, time->periods);
    placedNow.insert(change);
  }

  /// Whether `loop` holds a scheduled wait whose length is an answer, or an
  /// answer waited for as long as it takes: a point that opens a segment
  /// (LinesAtChanges::opens). Each loop's is found once.
  bool opensSegments(mlir::scf::ForOp loop) {
    auto [it, inserted] = openingLoops.try_emplace(loop, false);
    if (inserted)
      it->second = loop.getBody()
                       ->walk([](mlir::Operation *op) {
                         bool opens =
                             mlir::isa<pulse::WaitOp>(op)
                                 ? op->hasAttr("classical.variable")
                                 : mlir::isa<classical::WaitOp>(op) &&
                                       op->hasAttr("classical.blocking");
                         return opens && pulse::hasStart(op)
                                    ? mlir::WalkResult::interrupt()
                                    : mlir::WalkResult::advance();
                       })
                       .wasInterrupted();
    return it->second;
  }

  /// Whether `time`, where `change` would be made, is no later than the
  /// changes of its tone that the next round of the loop it ends a round
  /// of starts with, where those are placed.
  bool beforeNextRound(mlir::Operation *change, const Time &time,
                       size_t depth) {
    if (!depth || !change->getResult(0).hasOneUse())
      return true;
    mlir::OpOperand &use = *change->getResult(0).getUses().begin();
    auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(use.getOwner());
    auto loop = yield ? mlir::dyn_cast<mlir::scf::ForOp>(yield->getParentOp())
                      : mlir::scf::ForOp();
    if (!loop || loop != pulse::enclosingLoops(change).back())
      return true;
    llvm::SmallVector<mlir::Operation *, 2> heads;
    firstChanges(loop.getRegionIterArg(use.getOperandNumber()), heads);
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    for (mlir::Operation *head : heads) {
      if (!placedNow.contains(head))
        continue;
      Time next = timeOf(head, 0);
      if (next.periods.size() < depth)
        continue;
      next.periods.resize(depth);
      next.base += next.periods.back();
      if (!atOrAfter(next, time, loops))
        return false;
    }
    return true;
  }

  /// Raises `time`, where `change` is made, to `reached`, where its line
  /// is ready, in each round of the `depth` loops around it: to the later
  /// of the two, but no later than the drive or readout that plays with it
  /// where that is no earlier than `time`. `source` becomes `by`, or the
  /// change.
  void bounded(mlir::Operation *change, Time &time, const Time &reached,
               size_t depth, mlir::Operation *&source, mlir::Operation *by) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    if (atOrAfter(time, reached, loops))
      return;
    // Where neither is the later in every round, the later of the two in
    // each part of the pattern: no round is before either.
    Time bound =
        atOrAfter(reached, time, loops) ? reached : *latestOf(time, reached);
    std::optional<Time> next = nextPulse(change->getResult(0), depth);
    if (next && !atOrAfter(*next, bound, loops) &&
        atOrAfter(*next, time, loops)) {
      // At the drive or readout that plays with it: no later. On its own
      // line that is after the ops before the change there; a drive on
      // another line can play with it before its line is ready.
      time = std::move(*next);
      source = change;
      return;
    }
    time = std::move(bound);
    source = by;
  }

  /// The cycle every timed op of the function around `change` has ended
  /// by, in the last round of each loop. Found once.
  int64_t programEnd(mlir::Operation *change) {
    if (end)
      return *end;
    end = 0;
    auto function = change->getParentOfType<mlir::func::FuncOp>();
    function.walk([&](mlir::Operation *op) {
      std::optional<int64_t> start = pulse::startCycles(op);
      if (!start || isFrameChange(op))
        return;
      int64_t at = *start + pulse::durationCycles(op).value_or(0);
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(op);
      for (size_t l = 0; l < periods.size() && l < loops.size(); ++l)
        at += std::max<int64_t>(
                  pulse::constantTripCount(loops[l]).value_or(1) - 1, 0) *
              periods[l];
      end = std::max(*end, at);
    });
    return *end;
  }

  /// Whether `tone` is the tone of the line `line` is a version of, and no
  /// pulse of the function plays it on another line: its pulses are then
  /// ops of that line, and it is free no later than the line.
  bool ownTone(mlir::Value tone, mlir::Value line) {
    if (!line)
      return false;
    mlir::Operation *allocation = tracer(tone);
    if (!allocation || allocation != tracer(line))
      return false;
    if (!elsewhere) {
      elsewhere.emplace();
      auto function = allocation->getParentOfType<mlir::func::FuncOp>();
      function.walk([&](mlir::Operation *op) {
        if (!isPulse(op))
          return;
        mlir::Operation *driven = tracer(toneOf(op));
        if (driven && driven != tracer(lineOf(op)))
          elsewhere->insert(driven);
      });
    }
    return !elsewhere->contains(allocation);
  }

  /// Whether line version `line` and `tone` come out of one drive or
  /// readout: the line is then free where the tone is.
  static bool sameOp(mlir::Value line, mlir::Value tone) {
    mlir::Operation *def = line.getDefiningOp();
    return def && def == tone.getDefiningOp() && isPulse(def);
  }

  /// Where the program reaches `change` on its tone's line, whose version
  /// there is `line`: where the ops before it on the line end, in every
  /// round of the `depth` loops around it. Where no one pattern gives that
  /// in every round, the earliest pattern no round is before; where it is
  /// not known, the start of the next op on the line. None if neither is
  /// known. `by` is the op that made the version.
  std::optional<Time> lineReady(mlir::Operation *change, mlir::Value line,
                                size_t depth, mlir::Operation *&by,
                                const std::optional<Time> &tone) {
    readRounds = false;
    by = line.getDefiningOp() ? line.getDefiningOp()
                              : line.getParentBlock()->getParentOp();
    if (consumedBefore(line, change)) {
      // A line a branch takes and does not give back (it is not used after
      // it) is free where it ends in the arms.
      std::optional<Free> free = endFrom(line, change->getBlock(), change);
      if (!free || !(free = deepened(std::move(*free), depth)))
        return std::nullopt;
      if (free->first)
        free->at = boundOver(
            free->at, *free->first,
            pulse::constantTripCount(pulse::enclosingLoops(change).back()));
      return std::move(free->at);
    }
    if (std::optional<Time> at = freeAt(line)) {
      at->periods.resize(depth, 0);
      by = sourceOf(line);
      return at;
    }
    // Where its tone is free no earlier than the next op on the line
    // starts, the line is free by then: reading it changes nothing (not so
    // on lines of different delays, nor where that op is a sync).
    if (tone && !outcomes.delayed()) {
      mlir::Operation *next = nullptr;
      if (std::optional<Time> at = lineNext(change, line, depth, next);
          at && !mlir::isa_and_nonnull<pulse::SyncOp>(next) &&
          atOrAfter(*tone, *at, pulse::enclosingLoops(change))) {
        by = next;
        return at;
      }
    }
    // Each version's is found once for the changes at one depth.
    auto [found, fresh] = readyOf.try_emplace(
        {line.getAsOpaquePointer(), depth},
        std::pair<std::optional<Time>, mlir::Operation *>{std::nullopt, by});
    std::optional<Time> ready;
    if (!fresh) {
      ready = found->second.first;
      if (ready)
        by = found->second.second;
    } else {
      ready = unrolledReady(change, line, depth);
      // The map may have grown while the line was read.
      readyOf[{line.getAsOpaquePointer(), depth}] = {ready, by};
    }
    if (ready) {
      readRounds = true;
      return ready;
    }
    return lineNext(change, line, depth, by);
  }

  /// Whether lineReady's last answer was read from the rounds of the
  /// line's own version (not from where a branch's arms end, nor from the
  /// next op on the line).
  bool readRounds = false;

  /// Whether `time`, a change's pattern in loops of `trips` rounds, makes
  /// each round's change no earlier than the round before's last: each
  /// loop's period no less than the rounds inside it take.
  static bool ordered(const Time &time, llvm::ArrayRef<int64_t> trips) {
    int64_t inside = 0;
    for (size_t l = time.periods.size(); l-- > 0;) {
      if (l >= trips.size())
        continue;
      // A loop of one round has no round after.
      if (trips[l] > 1 && time.periods[l] < inside)
        return false;
      inside += time.periods[l] * std::max<int64_t>(trips[l] - 1, 0);
    }
    return true;
  }

  /// A pattern no earlier than where `line` and `tone` are free at each
  /// round sampledRounds gives of the `depth` loops `loops`, ordered, and
  /// no later than `next` (if any) in any round: each one read from those
  /// rounds (`lineRead`, `toneRead`), else from its pattern (`linePattern`,
  /// `tonePattern`). Each loop's own period, the others none (the
  /// outermost first), then the periods of `next`. None if no such
  /// pattern, or the rounds are not read.
  std::optional<Time> fitUnder(mlir::Value line, bool lineRead,
                               const Time &linePattern, mlir::Value tone,
                               bool toneRead, const Time &tonePattern,
                               size_t depth, const std::optional<Time> &next,
                               llvm::ArrayRef<mlir::scf::ForOp> loops) {
    if (depth > 6)
      return std::nullopt;
    llvm::SmallVector<int64_t, 3> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = tripsOf(loop);
      if (!count || *count <= 0)
        return std::nullopt;
      trips.push_back(*count);
    }
    // Where a value read from the rounds is free, by the rounds of its own
    // loops.
    auto read = [&](mlir::Value value, size_t &own,
                    std::map<llvm::SmallVector<int64_t, 3>, int64_t> &at) {
      own = std::min(loopsAround(value), depth);
      outOfStack = false;
      std::optional<Corners> points = cornersOf(value, depth, own, trips);
      if (outOfStack || !points || points->empty())
        return false;
      for (auto &[rounds, free] : *points)
        at[llvm::SmallVector<int64_t, 3>(rounds.begin(),
                                         rounds.begin() + own)] = free;
      return true;
    };
    size_t lineOwn = 0, toneOwn = 0;
    std::map<llvm::SmallVector<int64_t, 3>, int64_t> lineFree, toneFree;
    if (lineRead && !read(line, lineOwn, lineFree))
      return std::nullopt;
    if (toneRead) {
      toneAt.clear();
      if (!read(tone, toneOwn, toneFree))
        return std::nullopt;
    }
    auto atRounds = [](const Time &time, llvm::ArrayRef<int64_t> rounds) {
      int64_t at = time.base;
      for (size_t l = 0; l < rounds.size() && l < time.periods.size(); ++l)
        at += rounds[l] * time.periods[l];
      return at;
    };
    auto freeIn =
        [&](bool wasRead, size_t own,
            const std::map<llvm::SmallVector<int64_t, 3>, int64_t> &found,
            const Time &pattern,
            llvm::ArrayRef<int64_t> rounds) -> std::optional<int64_t> {
      if (!wasRead)
        return atRounds(pattern, rounds);
      auto it = found.find(
          llvm::SmallVector<int64_t, 3>(rounds.begin(), rounds.begin() + own));
      if (it == found.end())
        return std::nullopt;
      return it->second;
    };
    // Both at each round sampledRounds gives, the first loop slowest.
    Corners points;
    llvm::SmallVector<int64_t, 3> at(depth, 0);
    while (true) {
      std::optional<int64_t> a =
          freeIn(lineRead, lineOwn, lineFree, linePattern, at);
      std::optional<int64_t> b =
          freeIn(toneRead, toneOwn, toneFree, tonePattern, at);
      if (!a || !b)
        return std::nullopt;
      points.push_back({at, std::max(*a, *b)});
      size_t level = depth;
      bool more = false;
      while (level > 0 && !more) {
        --level;
        llvm::SmallVector<int64_t, 3> rounds = sampledRounds(trips[level]);
        auto it = llvm::find(rounds, at[level]);
        if (++it != rounds.end()) {
          at[level] = *it;
          more = true;
        } else {
          at[level] = 0;
        }
      }
      if (!more)
        break;
    }
    auto fits = [&](const Time &time) {
      return (!next || atOrAfter(*next, time, loops)) && ordered(time, trips);
    };
    // Of the patterns below that fit, the one whose last round is
    // earliest (the first such): each loop's own rise, each loop's alone,
    // and the pulse's.
    std::optional<Time> best;
    std::optional<int64_t> bestLast;
    llvm::SmallVector<int64_t, 3> last;
    for (int64_t count : trips)
      last.push_back(count - 1);
    auto consider = [&](Time time) {
      if (!fits(time))
        return;
      int64_t at = atRounds(time, last);
      if (!bestLast || at < *bestLast) {
        bestLast = at;
        best = std::move(time);
      }
    };
    // Each loop's own rise: the most a round of it adds to its first round,
    // the other loops' rounds the same; from the start that keeps every
    // round read no earlier than both.
    {
      std::map<llvm::SmallVector<int64_t, 3>, int64_t> byRounds;
      for (auto &[rounds, free] : points)
        byRounds[rounds] = free;
      Time time{std::numeric_limits<int64_t>::min(),
                llvm::SmallVector<int64_t, 3>(depth, 0)};
      for (auto &[rounds, free] : points)
        for (size_t level = 0; level < depth; ++level)
          if (int64_t round = rounds[level]; round > 0) {
            llvm::SmallVector<int64_t, 3> first = rounds;
            first[level] = 0;
            int64_t rise = free - byRounds[first];
            time.periods[level] =
                std::max(time.periods[level],
                         rise > 0 ? (rise + round - 1) / round : int64_t{0});
          }
      for (auto &[rounds, free] : points)
        time.base =
            std::max(time.base, free - atRounds(Time{0, time.periods}, rounds));
      consider(std::move(time));
    }
    for (size_t level = 0; level < depth; ++level) {
      Time time{std::numeric_limits<int64_t>::min(),
                llvm::SmallVector<int64_t, 3>(depth, 0)};
      for (auto &[rounds, free] : points)
        if (rounds[level] == 0)
          time.base = std::max(time.base, free);
      for (auto &[rounds, free] : points)
        if (int64_t round = rounds[level]; round > 0)
          time.periods[level] = std::max(
              time.periods[level], (free - time.base + round - 1) / round);
      consider(std::move(time));
    }
    if (next) {
      Time time{std::numeric_limits<int64_t>::min(), next->periods};
      time.periods.resize(depth, 0);
      for (auto &[rounds, free] : points)
        time.base =
            std::max(time.base, free - atRounds(Time{0, time.periods}, rounds));
      consider(std::move(time));
    }
    return best;
  }

  /// lineReady for a version freeAt does not know: read at the rounds that
  /// bound it; else, in loops whose rounds are not known, one pattern over
  /// the rounds found from the line's ops without passing over a line being
  /// found.
  std::optional<Time> unrolledReady(mlir::Operation *change, mlir::Value line,
                                    size_t depth) {
    if (std::optional<Time> at = sampledReady(change, line, depth))
      return at;
    // Rounds known only when the program runs: one pattern found from the
    // line's ops, where that passed over no line being found.
    bool round = false;
    std::optional<Free> free = lineFree(line, round);
    if (free && !free->first && !round &&
        (free = deepened(std::move(*free), depth)))
      return std::move(free->at);
    return std::nullopt;
  }

  /// The rounds sampledReady reads a loop of `trips` at: the first four
  /// and the last. Where a line is free rises in each loop by one pattern
  /// after its fourth round (as cyclesAt reads it), or the latest of a few
  /// such: a pattern no earlier than it at these rounds of each loop is no
  /// earlier than it in any round.
  static llvm::SmallVector<int64_t, 3> sampledRounds(int64_t trips) {
    llvm::SmallVector<int64_t, 3> rounds;
    for (int64_t round = 0; round <= kNearRounds && round < trips; ++round)
      rounds.push_back(round);
    if (trips - 1 > kNearRounds)
      rounds.push_back(trips - 1);
    return rounds;
  }

  /// lineReady for a line whose version is not one pattern freeAt knows (a
  /// round's line that the round before left, or a sync of such lines): the
  /// cycle the line is free at, read at the rounds sampledRounds gives, and
  /// the earliest pattern no earlier than all of them. None in more than
  /// three loops, or one whose trips are not known.
  std::optional<Time> sampledReady(mlir::Operation *change, mlir::Value line,
                                   size_t depth) {
    // A reading expected to take more steps than kReadingSteps is not
    // begun: the change is held as where the line is not read.
    if (stepsBefore(change) > kReadingSteps)
      return std::nullopt;
    outOfStack = false;
    std::optional<Time> found = readSampled(change, line, depth);
    // A reading that took more stack than a thread may have to spare is
    // read again on a thread of a stack of its own (it emits nothing), where
    // LLVM runs threads; else it stays unread.
    if (outOfStack && llvm::llvm_is_multithreaded()) {
      outOfStack = false;
      stackBudget = kDeepStack - (16u << 20);
      llvm::thread reading(std::optional<unsigned>(kDeepStack),
                           [&] { found = readSampled(change, line, depth); });
      reading.join();
      stackBudget = kReadingStack;
      outOfStack = false;
    }
    return found;
  }

  std::optional<Time> readSampled(mlir::Operation *change, mlir::Value line,
                                  size_t depth) {
    // The loops inside the line's own do not move it: only its own are
    // read, up to six of them.
    size_t own = std::min(loopsAround(line), depth);
    if (own > 6)
      return std::nullopt;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    llvm::SmallVector<int64_t, 3> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = tripsOf(loop);
      if (!count || *count <= 0)
        return std::nullopt;
      trips.push_back(*count);
    }
    // By loops, in two or more: each loop read once for where what it
    // takes from outside is free, as the rounds around it move every op in
    // it by their periods; in one loop, or where that cannot be read so,
    // round by round.
    if (own > 1)
      if (std::optional<std::optional<Time>> byLoops =
              loopReady(line, depth, own, loops, trips))
        return *byLoops;
    return cornerReady(line, depth, own, trips);
  }

  /// sampledReady from the cycle the line is free at in each round
  /// sampledRounds gives of its `own` loops (of `trips` rounds).
  using Corners =
      std::vector<std::pair<llvm::SmallVector<int64_t, 3>, int64_t>>;

  /// Where `line` is free at each round sampledRounds gives of its `own`
  /// loops (of `trips` rounds): none if one is not known.
  std::optional<Corners> cornersOf(mlir::Value line, size_t depth, size_t own,
                                   llvm::ArrayRef<int64_t> trips) {
    Corners points;
    llvm::SmallVector<int64_t, 3> at(depth, 0);
    budget = kReadyBudget;
    beginReading();
    // The rounds in turn, the first loop slowest.
    while (true) {
      std::optional<int64_t> free =
          cyclesAt(line, llvm::ArrayRef<int64_t>(at).take_front(own));
      if (!free)
        return std::nullopt;
      points.push_back({at, *free});
      size_t level = own;
      while (level > 0) {
        --level;
        llvm::SmallVector<int64_t, 3> rounds = sampledRounds(trips[level]);
        auto it = llvm::find(rounds, at[level]);
        if (++it != rounds.end()) {
          at[level] = *it;
          break;
        }
        at[level] = 0;
        if (level == 0)
          return points;
      }
      if (own == 0)
        return points;
    }
  }

  std::optional<Time> cornerReady(mlir::Value line, size_t depth, size_t own,
                                  llvm::ArrayRef<int64_t> trips) {
    std::optional<Corners> found = cornersOf(line, depth, own, trips);
    if (!found || found->empty())
      return std::nullopt;
    Corners &points = *found;
    // Each loop's period from its rounds after the first (from both rounds
    // of a loop of two), the others at their second round where they have
    // one: the pattern the rounds keep once the line is in them.
    auto pointAt = [&](size_t level, int64_t round) {
      for (auto &[rounds, free] : points) {
        bool match = rounds[level] == round;
        for (size_t l = 0; l < own && match; ++l)
          match = l == level || rounds[l] == std::min<int64_t>(trips[l] - 1, 1);
        if (match)
          return free;
      }
      return int64_t{0};
    };
    Time time{0, llvm::SmallVector<int64_t, 3>(depth, 0)};
    for (size_t l = 0; l < own; ++l) {
      // From the round the rise is one pattern after to the last.
      int64_t rise = 0, rounds = 1, last = trips[l] - 1;
      if (last >= 1) {
        int64_t from = std::min<int64_t>(kNearRounds, last - 1);
        rise = pointAt(l, last) - pointAt(l, from);
        rounds = last - from;
      }
      time.periods[l] = rise > 0 ? (rise + rounds - 1) / rounds : 0;
    }
    // From the latest base any of them needs: no round is before it.
    time.base = std::numeric_limits<int64_t>::min();
    for (auto &[rounds, free] : points) {
      int64_t base = free;
      for (size_t l = 0; l < depth; ++l)
        base -= rounds[l] * time.periods[l];
      time.base = std::max(time.base, base);
    }
    return time;
  }

  /// `loop`'s constant trip count, found once.
  std::optional<int64_t> tripsOf(mlir::scf::ForOp loop) {
    auto [it, inserted] = tripCounts.try_emplace(loop);
    if (inserted)
      it->second = pulse::constantTripCount(loop);
    return it->second;
  }

  /// The number of loops around the block `value` is defined in.
  static size_t loopsAround(mlir::Value value) {
    mlir::Operation *parent = value.getParentBlock()->getParentOp();
    size_t count = pulse::enclosingLoops(parent).size();
    return mlir::isa<mlir::scf::ForOp>(parent) ? count + 1 : count;
  }

  /// The longest period at level `level` of the ops that what `loop`
  /// carries as iteration arg `index` is free after: those the value it
  /// yields comes from, through syncs, branches, the loops inside and the
  /// other values the rounds carry (and the changes placed so far). The
  /// most it can move from one round to the next. Each one's is found once.
  int64_t longestPeriod(mlir::scf::ForOp loop, unsigned index, size_t level) {
    auto [it, inserted] = periodsOf.try_emplace(
        {loop.getOperation(), index, static_cast<unsigned>(level)}, 0);
    if (!inserted)
      return it->second;
    int64_t most = 0;
    llvm::SmallVector<mlir::Value, 8> work{
        loop.getBody()->getTerminator()->getOperand(index)};
    llvm::DenseSet<mlir::Value> seen;
    auto period = [&](mlir::Operation *op) {
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
      if (periods.size() > level)
        most = std::max(most, periods[level]);
    };
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto inner = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!inner || argument.getArgNumber() == 0 || !loop->isAncestor(inner))
          continue;
        unsigned at = argument.getArgNumber() - 1;
        work.push_back(inner.getBody()->getTerminator()->getOperand(at));
        if (inner != loop)
          work.push_back(inner.getInitArgs()[at]);
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      if (!def || !loop->isAncestor(def))
        continue;
      unsigned result = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        work.push_back(inner.getBody()->getTerminator()->getOperand(result));
        work.push_back(inner.getInitArgs()[result]);
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        if (!branch.getElseRegion().empty()) {
          work.push_back(branch.thenYield().getOperand(result));
          work.push_back(branch.elseYield().getOperand(result));
        }
      } else if (mlir::isa<pulse::SyncOp>(def)) {
        llvm::append_range(work, def->getOperands());
      } else if (isFrameChange(def)) {
        if (placedNow.contains(def))
          period(def);
        work.push_back(def->getOperand(0));
      } else if (mlir::isa<simulation::ExpectationOp>(def)) {
        work.push_back(def->getOperand(result));
      } else {
        period(def);
      }
    }
    it->second = most;
    return most;
  }

  /// The cycle line version `value` is free at in round `rounds[l]` of
  /// each loop around it, as freeAt reads it: where the ops before it on
  /// the line end, a round's line is where the round before left it, and a
  /// loop's line where its last round left it. None if that is not known,
  /// or reading it took more than `budget` steps.
  std::optional<int64_t> cyclesAt(mlir::Value value,
                                  llvm::ArrayRef<int64_t> rounds) {
    if (budget-- <= 0)
      return std::nullopt;
    // Each step nests in the one that asked for it: a reading that has
    // taken stackBudget bytes of stack gives up, as one past its steps
    // does.
    if (deeperThanStack()) {
      budget = 0;
      return std::nullopt;
    }
    // A drive's, readout's or wait's: read from its place, kept nowhere.
    if (mlir::Operation *def = value.getDefiningOp();
        def && (isPulse(def) || mlir::isa<pulse::WaitOp>(def)))
      return readCycles(value, rounds);
    // Kept for a version in at most twelve loops.
    if (rounds.size() > 12)
      return readCycles(value, rounds);
    ReadyKey key{
        value.getAsOpaquePointer(), {}, static_cast<unsigned>(rounds.size())};
    std::copy(rounds.begin(), rounds.end(), key.rounds.begin());
    // A tone's reading can pass changes not placed yet: kept for one
    // reading only.
    auto &memo = isLine(value) ? lineReadings.cycles : toneAt;
    if (auto found = memo.find(key); found != memo.end())
      return found->second;
    std::optional<int64_t> cycles = readCycles(value, rounds);
    if (budget > 0)
      memo.try_emplace(key, cycles);
    return cycles;
  }

  std::optional<int64_t> readCycles(mlir::Value value,
                                    llvm::ArrayRef<int64_t> rounds) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *parent = argument.getOwner()->getParentOp();
      if (mlir::isa_and_nonnull<mlir::func::FuncOp>(parent))
        return 0;
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(parent);
      if (!loop || argument.getArgNumber() == 0 || rounds.empty())
        return std::nullopt;
      unsigned index = argument.getArgNumber() - 1;
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
      if (rounds.back() == 0 || yielded == value)
        return cyclesAt(loop.getInitArgs()[index], rounds.drop_back());
      // Past the first rounds, from the two before: in the rounds after the
      // first, where a line is free is the latest of patterns whose periods
      // are those of the loop's ops, so it rises by no more than the
      // longest of them a round, and by it each round once it has.
      if (int64_t k = rounds.back(); k > kNearRounds) {
        llvm::SmallVector<int64_t, 4> at(rounds.begin(), rounds.end());
        at.back() = kNearRounds - 1;
        std::optional<int64_t> second = cyclesAt(value, at);
        at.back() = kNearRounds;
        std::optional<int64_t> last = cyclesAt(value, at);
        if (!second || !last)
          return std::nullopt;
        int64_t most = longestPeriod(loop, index, rounds.size() - 1);
        int64_t rise = std::max(*last - *second, int64_t{0});
        return *last + std::max(rise, most) * (k - kNearRounds);
      }
      llvm::SmallVector<int64_t, 3> before(rounds.begin(), rounds.end());
      --before.back();
      return cyclesAt(yielded, before);
    }
    mlir::Operation *def = value.getDefiningOp();
#if PULSE_COUPLED
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(def))) {
#else
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def)) {
#endif
      if (!pulse::hasStart(def))
        return std::nullopt;
      Time time = timeOf(def, pulse::scheduledDuration(def).value_or(0));
      int64_t cycles = time.base;
      for (size_t l = 0; l < time.periods.size() && l < rounds.size(); ++l)
        cycles += rounds[l] * time.periods[l];
      return cycles;
    }
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = tripsOf(loop);
      if (!trips)
        return std::nullopt;
      if (*trips <= 0)
        return cyclesAt(loop.getInitArgs()[index], rounds);
      llvm::SmallVector<int64_t, 4> last(rounds.begin(), rounds.end());
      last.push_back(*trips - 1);
      return cyclesAt(loop.getBody()->getTerminator()->getOperand(index), last);
    }
    // Either arm: no earlier than the later of the two.
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<int64_t> then =
          cyclesAt(branch.thenYield().getOperand(index), rounds);
      std::optional<int64_t> otherwise =
          cyclesAt(branch.elseYield().getOperand(index), rounds);
      if (!then || !otherwise)
        return std::nullopt;
      return std::max(*then, *otherwise);
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<int64_t> latest;
      for (mlir::Value line : sync.getLines()) {
        std::optional<int64_t> cycles = cyclesAt(line, rounds);
        if (!cycles)
          return std::nullopt;
        int64_t at = *cycles - outcomes.delayOf(line);
        latest = latest ? std::max(*latest, at) : at;
      }
      if (latest)
        *latest += outcomes.delayOf(value);
      return latest;
    }
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::ToneOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(def)))
#else
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::ToneOp>(def))
#endif
      return isLine(value) ? outcomes.delayOf(value) : 0;
    if (mlir::isa<simulation::ExpectationOp>(def))
      return cyclesAt(def->getOperand(index), rounds);
    // A change of a tone: where this pass placed it; one not placed yet is
    // no earlier than its tone is free.
    if (isFrameChange(def)) {
      if (!placedNow.contains(def))
        return cyclesAt(def->getOperand(0), rounds);
      Time time = timeOf(def, 0);
      int64_t cycles = time.base;
      for (size_t l = 0; l < time.periods.size() && l < rounds.size(); ++l)
        cycles += rounds[l] * time.periods[l];
      // A first round placed apart starts where that says.
      if (auto first = def->getAttrOfType<mlir::IntegerAttr>(kFirstStart);
          first && !time.periods.empty() &&
          time.periods.size() <= rounds.size() &&
          rounds[time.periods.size() - 1] == 0)
        cycles += first.getInt() - time.base;
      return cycles;
    }
    return std::nullopt;
  }

  /// The period of `loop`'s rounds: of every op in it at its depth.
  int64_t periodOf(mlir::scf::ForOp loop) {
    size_t level = pulse::enclosingLoops(loop).size();
    std::optional<Time> first = firstIteration(loop);
    return first && first->periods.size() > level ? first->periods[level] : 0;
  }

  /// Whether an op at `time` moves by the periods `outer` in the rounds of
  /// the loops around it.
  static bool movesWith(const Time &time, llvm::ArrayRef<int64_t> outer) {
    for (size_t l = 0; l < outer.size(); ++l)
      if ((l < time.periods.size() ? time.periods[l] : 0) != outer[l])
        return false;
    return true;
  }

  /// `loop`'s shape: for lines, found once for the run of the pass (the
  /// merge moves only changes); for tones, once for this placement.
  const LoopShape &shapeOf(mlir::scf::ForOp loop) {
    auto [it, fresh] =
        (loopTone ? toneShapes : lineReadings.loops.shapes).try_emplace(loop);
    LoopShape &shape = it->second;
    if (!fresh)
      return shape;
    for (mlir::scf::ForOp outer : pulse::enclosingLoops(loop))
      shape.outer.push_back(periodOf(outer));
    shape.period = periodOf(loop);
    auto take = [&](mlir::Value value) {
      if (!loopTone && isLine(value) &&
          shape.lineAt.try_emplace(value, shape.lines.size()).second)
        shape.lines.push_back(value);
      if (loopTone && mlir::isa<pulse::ToneType>(value.getType()) &&
          shape.toneAt.try_emplace(value, shape.tones.size()).second)
        shape.tones.push_back(value);
    };
    for (mlir::Value init : loop.getInitArgs())
      take(init);
    mlir::Region &body = loop.getRegion();
    loop.getBody()->walk([&](mlir::Operation *op) {
      for (mlir::Value operand : op->getOperands())
        if (!body.isAncestor(operand.getParentRegion()))
          take(operand);
#if PULSE_COUPLED
      if ((isPulse(op) || mlir::isa<pulse::WaitOp>(op) ||
           (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(op))) &&
#else
      if ((isPulse(op) || mlir::isa<pulse::WaitOp>(op)) &&
#endif
          pulse::hasStart(op) && !movesWith(timeOf(op, 0), shape.outer))
        shape.moved.push_back(op);
    });
    return shape;
  }

  /// The loop (or function) whose own body defines `value`.
  static mlir::Operation *ownLoop(mlir::Value value) {
    mlir::Operation *op = value.getParentRegion()->getParentOp();
    while (op && !mlir::isa<mlir::scf::ForOp, mlir::func::FuncOp>(op))
      op = op->getParentOp();
    return op;
  }

  /// Where `op` (a drive, readout or wait at `time`; null for a line's
  /// start) is in round `round` of `reading`'s loop, relative to the rounds
  /// around it: they move it by their periods, or by what `reading` keeps
  /// for it. A line's start in a loop they move is read round by round.
  std::optional<int64_t> placeIn(LoopReading *reading, mlir::Operation *op,
                                 const Time &time, int64_t round) {
    if (!reading->shape)
      return time.base;
    const LoopShape &shape = *reading->shape;
    size_t level = shape.outer.size();
    int64_t at =
        time.base +
        (level < time.periods.size() ? time.periods[level] * round : 0);
    if (movesWith(time, shape.outer))
      return at;
    for (auto &[moved, by] : reading->moved)
      if (moved == op)
        return at + by;
    loopFailed = true;
    return std::nullopt;
  }

  /// The reading of the body of the function `value` is in.
  LoopReading *functionReading(mlir::Value value) {
    mlir::Operation *function = value.getParentRegion()->getParentOp();
    while (function && !mlir::isa<mlir::func::FuncOp>(function))
      function = function->getParentOp();
    if (!function) {
      loopFailed = true;
      return nullptr;
    }
    LoopReadings &readings = loopTone ? toneLoops : lineReadings.loops;
    auto [it, added] = readings.functions.try_emplace(function, nullptr);
    if (added) {
      readings.store.emplace_back();
      readings.store.back().loop = function;
      it->second = &readings.store.back();
    }
    return it->second;
  }

  /// The ops in `loop` that the rounds around it move by other periods
  /// (`shape` its shape): for a tone, of those its versions come from, with
  /// the changes placed so far.
  llvm::ArrayRef<mlir::Operation *> movedIn(mlir::scf::ForOp loop,
                                            const LoopShape &shape) {
    if (!loopTone)
      return shape.moved;
    auto [it, fresh] = toneLoops.moved.try_emplace(loop);
    if (fresh)
      loop.getBody()->walk([&](mlir::Operation *op) {
        if (llvm::none_of(op->getResults(), [&](mlir::Value result) {
              return loopTone->contains(result);
            }))
          return;
        if (llvm::is_contained(shape.moved, op) ||
            (isFrameChange(op) && placedNow.contains(op) &&
             pulse::hasStart(op) && !movesWith(timeOf(op, 0), shape.outer)))
          it->second.push_back(op);
      });
    return it->second;
  }

  /// The reading of `loop`, in the body of `reading`'s loop, at its round
  /// `round`; null where it cannot be read by loops.
  LoopReading *innerReading(LoopReading *reading, int64_t round,
                            mlir::scf::ForOp loop) {
    if (auto it = reading->inner.find({loop, round});
        it != reading->inner.end())
      return it->second;
    const LoopShape &shape = shapeOf(loop);
    int64_t period = reading->shape ? reading->shape->period : 0;
    llvm::SmallVector<std::optional<int64_t>, 4> inputs;
    for (mlir::Value value : loopTone ? shape.tones : shape.lines) {
      // A tone's other versions are not met: kept as none.
      if (loopTone && !loopTone->contains(value)) {
        inputs.push_back(std::nullopt);
        continue;
      }
      std::optional<int64_t> at = readLoop(reading, value, round);
      if (loopFailed)
        return nullptr;
      inputs.push_back(at ? std::optional<int64_t>(*at - period * round) : at);
    }
    // An op this loop's round moves by another period than the loop's is
    // that much further on, after what the rounds around moved it.
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 2> moved;
    for (mlir::Operation *op : movedIn(loop, shape)) {
      int64_t by = 0;
      for (auto &[known, before] : reading->moved)
        if (known == op)
          by = before;
      if (reading->shape) {
        size_t level = reading->shape->outer.size();
        llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
        by += ((level < periods.size() ? periods[level] : 0) - period) * round;
      }
      moved.push_back({op, by});
      inputs.push_back(by);
    }
    LoopReadings &readings = loopTone ? toneLoops : lineReadings.loops;
    auto [known, added] = readings.byInputs.try_emplace(
        {loop.getOperation(), std::move(inputs)}, nullptr);
    if (added) {
      readings.store.emplace_back();
      LoopReading &made = readings.store.back();
      made.loop = loop;
      made.shape = &shape;
      made.inputs = known->first.second;
      made.moved = std::move(moved);
      known->second = &made;
    }
    reading->inner[{loop, round}] = known->second;
    return known->second;
  }

  /// cyclesAt by loops: where `value` (a line version, or a version of the
  /// tone read), of the body of `reading`'s loop, is free at its round
  /// `round`, relative to the rounds around the loop.
  std::optional<int64_t> readLoop(LoopReading *reading, mlir::Value value,
                                  int64_t round) {
    if (loopFailed)
      return std::nullopt;
    // A line's reading meets only lines, a tone's only its versions.
    if (loopSteps-- <= 0 || deeperThanStack() ||
        (loopTone ? !loopTone->contains(value) : !isLine(value))) {
      loopFailed = true;
      return std::nullopt;
    }
    if (ownLoop(value) != reading->loop) {
      // Taken from outside the loop, where it is read.
      if (reading->shape) {
        auto &places =
            loopTone ? reading->shape->toneAt : reading->shape->lineAt;
        if (auto it = places.find(value); it != places.end())
          return reading->inputs[it->second];
      }
      loopFailed = true;
      return std::nullopt;
    }
    mlir::Operation *def = value.getDefiningOp();
#if PULSE_COUPLED
    if (def && (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
                (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(def)))) {
#else
    if (def && (isPulse(def) || mlir::isa<pulse::WaitOp>(def))) {
#endif
      if (!pulse::hasStart(def))
        return std::nullopt;
      return placeIn(reading, def,
                     timeOf(def, pulse::scheduledDuration(def).value_or(0)),
                     round);
    }
    std::pair<void *, int64_t> key{value.getAsOpaquePointer(), round};
    if (auto it = reading->found.find(key); it != reading->found.end())
      return it->second;
    std::optional<int64_t> at = readLoopOnce(reading, value, round);
    if (loopFailed)
      return std::nullopt;
    reading->found[key] = at;
    return at;
  }

  std::optional<int64_t> readLoopOnce(LoopReading *reading, mlir::Value value,
                                      int64_t round) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *parent = argument.getOwner()->getParentOp();
      if (mlir::isa_and_nonnull<mlir::func::FuncOp>(parent))
        return 0;
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(parent);
      if (!loop || argument.getArgNumber() == 0)
        return std::nullopt;
      unsigned index = argument.getArgNumber() - 1;
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
      if (round == 0 || yielded == value)
        return readLoop(reading, loop.getInitArgs()[index], round);
      if (round > kNearRounds) {
        std::optional<int64_t> second =
            readLoop(reading, value, kNearRounds - 1);
        std::optional<int64_t> last = readLoop(reading, value, kNearRounds);
        if (!second || !last)
          return std::nullopt;
        int64_t most = longestPeriod(loop, index, reading->shape->outer.size());
        int64_t rise = std::max(*last - *second, int64_t{0});
        return *last + std::max(rise, most) * (round - kNearRounds);
      }
      return readLoop(reading, yielded, round - 1);
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = tripsOf(loop);
      if (!trips)
        return std::nullopt;
      if (*trips <= 0)
        return readLoop(reading, loop.getInitArgs()[index], round);
      LoopReading *inner = innerReading(reading, round, loop);
      if (!inner)
        return std::nullopt;
      std::optional<int64_t> at =
          readLoop(inner, loop.getBody()->getTerminator()->getOperand(index),
                   *trips - 1);
      if (!at || !reading->shape)
        return at;
      return *at + reading->shape->period * round;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<int64_t> then =
          readLoop(reading, branch.thenYield().getOperand(index), round);
      std::optional<int64_t> otherwise =
          readLoop(reading, branch.elseYield().getOperand(index), round);
      if (!then || !otherwise)
        return std::nullopt;
      return std::max(*then, *otherwise);
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<int64_t> latest;
      for (mlir::Value line : sync.getLines()) {
        std::optional<int64_t> cycles = readLoop(reading, line, round);
        if (!cycles)
          return std::nullopt;
        int64_t at = *cycles - outcomes.delayOf(line);
        latest = latest ? std::max(*latest, at) : at;
      }
      if (latest)
        *latest += outcomes.delayOf(value);
      return latest;
    }
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(def)))
#else
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(def))
#endif
      return placeIn(reading, nullptr, Time{outcomes.delayOf(value), {}},
                     round);
    if (mlir::isa<pulse::ToneOp>(def))
      return placeIn(reading, nullptr, Time{0, {}}, round);
    if (mlir::isa<simulation::ExpectationOp>(def))
      return readLoop(reading, def->getOperand(index), round);
    // A change of a tone: where this pass placed it; one not placed yet is
    // no earlier than its tone is free.
    if (isFrameChange(def)) {
      if (!placedNow.contains(def))
        return readLoop(reading, def->getOperand(0), round);
      Time time = timeOf(def, 0);
      std::optional<int64_t> at = placeIn(reading, def, time, round);
      // A first round placed apart starts where that says: in this loop's
      // first round (one around it is read round by round).
      auto first = def->getAttrOfType<mlir::IntegerAttr>(kFirstStart);
      if (!at || !first || !reading->shape || time.periods.empty())
        return at;
      size_t level = reading->shape->outer.size();
      if (time.periods.size() > level + 1)
        return at;
      if (time.periods.size() - 1 < level) {
        loopFailed = true;
        return std::nullopt;
      }
      if (round == 0)
        *at += first.getInt() - time.base;
      return at;
    }
    return std::nullopt;
  }

  /// Where `value` is free at `rounds` of the loops `loops`
  /// around it, the outermost first (as cyclesAt reads it), from the
  /// readings of its function and of each of those loops. None where it is
  /// not known; sets loopFailed where it cannot be read by loops.
  std::optional<int64_t> loopsAt(mlir::Value value,
                                 llvm::ArrayRef<mlir::scf::ForOp> loops,
                                 llvm::ArrayRef<int64_t> rounds) {
    LoopReading *reading = functionReading(value);
    int64_t round = 0, shift = 0;
    for (size_t l = 0; reading && l < loops.size(); ++l) {
      if (l > 0)
        shift += shapeOf(loops[l - 1]).period * rounds[l - 1];
      reading = innerReading(reading, round, loops[l]);
      round = rounds[l];
    }
    if (!reading)
      return std::nullopt;
    if (ownLoop(value) != reading->loop) {
      loopFailed = true;
      return std::nullopt;
    }
    std::optional<int64_t> at = readLoop(reading, value, round);
    if (!at)
      return at;
    return *at + shift;
  }

  /// The versions of the tone version `tone` that reading it can meet: the
  /// ones it is made from, through changes, loops and branches.
  const llvm::DenseSet<mlir::Value> &versionsOf(mlir::Value tone) {
    auto [it, fresh] = toneVersions.try_emplace(tone);
    if (!fresh)
      return *it->second;
    it->second = std::make_unique<llvm::DenseSet<mlir::Value>>();
    llvm::DenseSet<mlir::Value> &found = *it->second;
    llvm::SmallVector<mlir::Value, 8> work{tone};
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!found.insert(value).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          continue;
        unsigned index = argument.getArgNumber() - 1;
        work.push_back(loop.getInitArgs()[index]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(index));
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        work.push_back(loop.getInitArgs()[index]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(index));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        if (!branch.getElseRegion().empty()) {
          work.push_back(branch.thenYield().getOperand(index));
          work.push_back(branch.elseYield().getOperand(index));
        }
      } else if (isFrameChange(def)) {
        work.push_back(def->getOperand(0));
      } else if (mlir::isa<simulation::ExpectationOp>(def)) {
        work.push_back(def->getOperand(index));
      }
    }
    return found;
  }

  /// Starts a loop reading of `value`.
  void beginLoopReading(mlir::Value value) {
    loopTone = isLine(value) ? nullptr : &versionsOf(value);
    if (loopTone)
      toneLoops.clear();
    loopFailed = false;
    loopSteps = kReadyBudget;
    outOfStack = false;
    beginReading();
  }

  /// cornerReady by loops, for a line or a tone: none where it cannot be
  /// read so (it is read round by round); else what cornerReady gives.
  std::optional<std::optional<Time>>
  loopReady(mlir::Value line, size_t depth, size_t own,
            llvm::ArrayRef<mlir::scf::ForOp> loops,
            llvm::ArrayRef<int64_t> trips) {
    beginLoopReading(line);
    auto failed = [&] {
      outOfStack = false;
      return loopFailed;
    };
    llvm::ArrayRef<mlir::scf::ForOp> around = loops.take_front(own);
    auto second = [&](size_t l) { return std::min<int64_t>(trips[l] - 1, 1); };
    // Each loop's period from its rounds after the first, the others at
    // their second round, as cornerReady reads it.
    Time time{0, llvm::SmallVector<int64_t, 3>(depth, 0)};
    llvm::SmallVector<int64_t, 6> at(own);
    for (size_t l = 0; l < own; ++l) {
      int64_t rise = 0, rounds = 1, last = trips[l] - 1;
      if (last >= 1) {
        int64_t from = std::min<int64_t>(kNearRounds, last - 1);
        for (size_t o = 0; o < own; ++o)
          at[o] = second(o);
        at[l] = last;
        std::optional<int64_t> high = loopsAt(line, around, at);
        at[l] = from;
        std::optional<int64_t> low = loopsAt(line, around, at);
        if (failed())
          return std::nullopt;
        if (!high || !low)
          return std::optional<Time>();
        rise = *high - *low;
        rounds = last - from;
      }
      time.periods[l] = rise > 0 ? (rise + rounds - 1) / rounds : 0;
    }
    // The latest base any round needs: each loop's reading gives the most
    // over its rounds and the rounds of the loops inside once.
    std::vector<llvm::SmallDenseMap<LoopReading *, std::optional<int64_t>, 4>>
        most(own);
    std::function<std::optional<int64_t>(LoopReading *, size_t)> best =
        [&](LoopReading *reading, size_t l) -> std::optional<int64_t> {
      if (auto it = most[l].find(reading); it != most[l].end())
        return it->second;
      std::optional<int64_t> top;
      for (int64_t round : sampledRounds(trips[l])) {
        std::optional<int64_t> at;
        if (l + 1 == own) {
          at = readLoop(reading, line, round);
          if (at)
            *at -= time.periods[l] * round;
        } else if (LoopReading *inner =
                       innerReading(reading, round, around[l + 1])) {
          at = best(inner, l + 1);
          if (at)
            *at += (reading->shape->period - time.periods[l]) * round;
        }
        if (loopFailed || !at)
          return std::nullopt;
        top = top ? std::max(*top, *at) : *at;
      }
      most[l][reading] = top;
      return top;
    };
    std::optional<int64_t> top;
    if (LoopReading *function = functionReading(line))
      if (LoopReading *first = innerReading(function, 0, around[0]))
        top = best(first, 0);
    if (failed())
      return std::nullopt;
    if (!top)
      return std::optional<Time>();
    time.base = *top;
    return std::optional<Time>(std::move(time));
  }

  /// Where the next op after `change` that takes `line`, its tone's line,
  /// or a line a sync after it meets, starts in each round of the `depth`
  /// loops around it: the line is free by then. None if a loop, a branch or
  /// nothing in its block takes them first. `by` is that op.
  std::optional<Time> lineNext(mlir::Operation *change, mlir::Value line,
                               size_t depth, mlir::Operation *&by) {
    mlir::Block *block = change->getBlock();
    mlir::Operation *from = change;
    llvm::SmallVector<mlir::Value, 4> lines{line};
    for (int steps = 0; steps < (1 << 16); ++steps) {
      mlir::Operation *next = nullptr;
      bool direct = false;
      for (mlir::Value value : lines)
        for (mlir::Operation *user : value.getUsers()) {
          mlir::Operation *top = block->findAncestorOpInBlock(*user);
          if (!top || top == from || !from->isBeforeInBlock(top))
            continue;
          if (!next || top->isBeforeInBlock(next)) {
            next = top;
            direct = top == user;
          } else if (top == next) {
            direct &= top == user;
          }
        }
      if (!next || !direct)
        return std::nullopt;
      if (auto sync = mlir::dyn_cast<pulse::SyncOp>(next)) {
        llvm::append_range(lines, sync.getResults());
        from = sync;
        continue;
      }
      if (!pulse::hasStart(next) || !pulse::durationCycles(next))
        return std::nullopt;
      Time time = timeOf(next, 0);
      time.periods.resize(depth, 0);
      by = next;
      return time;
    }
    return std::nullopt;
  }

  /// A pattern no earlier than `first` in round 0 of the innermost loop of
  /// `at` and than `at` in its other rounds (`trips` of them, if known): the
  /// line from round 0 to the last round where that holds, else the later
  /// of the two in each part.
  static Time boundOver(const Time &at, const Time &first,
                        std::optional<int64_t> trips) {
    Time bound = *latestOf(at, first);
    size_t inner = at.periods.size() - 1;
    if (!trips || *trips < 2 ||
        !std::equal(at.periods.begin(), at.periods.begin() + inner,
                    first.periods.begin()))
      return bound;
    int64_t rounds = *trips - 1;
    int64_t last = at.base + rounds * at.periods[inner];
    int64_t span = last - first.base;
    int64_t slope = span > 0 ? (span + rounds - 1) / rounds : 0;
    // Each is a line in the round: at the second round and the last.
    if (first.base + slope >= at.base + at.periods[inner] &&
        first.base + rounds * slope >= last) {
      Time fit = first;
      fit.periods[inner] = slope;
      return fit;
    }
    return bound;
  }

  /// Where a line is free, as a pattern over the loops around it (`at`),
  /// and in the first round of the innermost of them where that differs
  /// (`first`, its period there 0).
  struct Free {
    Time at;
    std::optional<Time> first;
  };

  static bool same(const Time &a, const Time &b) {
    return a.base == b.base && a.periods == b.periods;
  }

  /// `free` over `depth` loops, which take in its own: none if a deeper
  /// loop would take in a first round that differs.
  static std::optional<Free> deepened(Free free, size_t depth) {
    if (free.first && free.at.periods.size() != depth)
      return std::nullopt;
    free.at.periods.resize(depth, 0);
    return free;
  }

  /// Whether `a` is at or after `b` in each round of `loops` (outermost
  /// first) from round `from` of the innermost on: what the two differ by
  /// is least at a corner of the rounds.
  static bool atOrAfter(const Time &a, const Time &b,
                        llvm::ArrayRef<mlir::scf::ForOp> loops,
                        int64_t from = 0) {
    int64_t least = a.base - b.base;
    for (size_t l = 0; l < loops.size(); ++l) {
      int64_t by = a.periods[l] - b.periods[l];
      int64_t low = l + 1 == loops.size() ? from : 0;
      if (by >= 0) {
        least += by * low;
        continue;
      }
      std::optional<int64_t> trips = pulse::constantTripCount(loops[l]);
      if (!trips)
        return false;
      least += by * std::max<int64_t>(*trips - 1, low);
    }
    return least >= 0;
  }

  /// The later of `a` and `b` in each round of `loops` from round `from`
  /// of the innermost on; none if neither is.
  static std::optional<Time> latest(const std::optional<Time> &a, const Time &b,
                                    llvm::ArrayRef<mlir::scf::ForOp> loops,
                                    int64_t from = 0) {
    if (!a || atOrAfter(b, *a, loops, from))
      return b;
    if (atOrAfter(*a, b, loops, from))
      return a;
    return std::nullopt;
  }

  /// The latest of `frees`, all over `loops`: in the rounds after the
  /// first if one of them has a first round of its own, and in the first;
  /// none if no one of them is the latest in each.
  static std::optional<Free> latestOf(llvm::ArrayRef<Free> frees,
                                      llvm::ArrayRef<mlir::scf::ForOp> loops) {
    size_t depth = loops.size();
    bool firsts = llvm::any_of(
        frees, [](const Free &free) { return free.first.has_value(); });
    std::optional<Time> at, first;
    for (const Free &free : frees) {
      at = latest(at, free.at, loops, firsts ? 1 : 0);
      if (!at)
        return std::nullopt;
      if (!depth)
        continue;
      Time start = free.first ? *free.first : free.at;
      start.periods[depth - 1] = 0;
      first = latest(first, start, loops.drop_back());
      if (!first)
        return std::nullopt;
    }
    if (!at)
      return std::nullopt;
    Free free{*at, std::nullopt};
    if (depth) {
      Time start = *at;
      start.periods[depth - 1] = 0;
      if (!same(start, *first))
        free.first = first;
    }
    return free;
  }

  /// Where `line` is free, exactly, also where freeAt does not know: where
  /// the sync that gives it meets, where a kept loop's round was left by
  /// the round before, after a loop or a branch. None if that is not known.
  /// `round` is set when the way back reaches a line being found already:
  /// a line that a loop's rounds only sync, free where the round before
  /// met, so no later than the lines it meets in this round (leftBy
  /// checks the first round). Each value's is found once.
  std::optional<Free> lineFree(mlir::Value line, bool &round) {
    // freeAt takes a tone that a loop only changes as it was before the
    // loop; here it is where the last round changed it, as written out.
    if (!mlir::isa<mlir::BlockArgument>(line) &&
        !line.getDefiningOp<mlir::scf::ForOp>())
      if (std::optional<Time> at = freeAt(line))
        return Free{std::move(*at), std::nullopt};
    if (auto found = meets.find(line); found != meets.end()) {
      round |= found->second.second;
      return found->second.first;
    }
    if (!finding.insert(line).second) {
      round = true;
      return std::nullopt;
    }
    bool inner = false;
    std::optional<Free> free;
    if (auto sync = line.getDefiningOp<pulse::SyncOp>()) {
      if ((free = meetOf(sync, inner)))
        shift(*free, outcomes.delayOf(line));
    } else if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(line)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (loop && argument.getArgNumber() != 0) {
        unsigned index = argument.getArgNumber() - 1;
        // A tone the rounds only change: where the round before changed
        // it last, as a line they use.
        if (!passesThrough(loop, index) ||
            loop.getBody()->getTerminator()->getOperand(index) != line)
          free = leftBy(loop, index, inner);
        else if ((free = lineFree(loop.getInitArgs()[index], inner)))
          free = deepened(std::move(*free),
                          pulse::enclosingLoops(loop).size() + 1);
      }
    } else if (auto loop = line.getDefiningOp<mlir::scf::ForOp>()) {
      free = after(loop, mlir::cast<mlir::OpResult>(line).getResultNumber(),
                   inner);
    } else if (auto branch = line.getDefiningOp<mlir::scf::IfOp>()) {
      unsigned index = mlir::cast<mlir::OpResult>(line).getResultNumber();
      if (!branch.getElseRegion().empty()) {
        llvm::SmallVector<mlir::scf::ForOp> loops =
            pulse::enclosingLoops(branch);
        size_t depth = loops.size();
        // An arm that hands on what the round was given, the round before
        // left: no later than the other arm (as a sync's line).
        llvm::SmallVector<Free, 2> arms;
        bool known = true, passed = false;
        for (mlir::Value yielded : {branch.thenYield().getOperand(index),
                                    branch.elseYield().getOperand(index)}) {
          bool again = false;
          std::optional<Free> arm = lineFree(yielded, again);
          passed |= again;
          if (!arm) {
            known &= again;
            continue;
          }
          if (!(arm = deepened(std::move(*arm), depth))) {
            known = false;
            continue;
          }
          arms.push_back(std::move(*arm));
        }
        if (known) {
          inner |= passed;
          if (!arms.empty())
            free = latestOf(arms, loops);
        }
      }
    }
    finding.erase(line);
    // Found once, also where it passed over a line being found: else each
    // branch in a round would find what is before it again, twice.
    if (inner && !finding.empty())
      round = true;
    meets.try_emplace(line, free, inner);
    return free;
  }

  /// Where `sync` meets: the latest of where its lines are free; none if
  /// one of them is not known, or no one is the latest in every round.
  std::optional<Free> meetOf(pulse::SyncOp sync, bool &round) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(sync);
    size_t depth = loops.size();
    // `round` is set only where the meeting passes over a line being found
    // (or is not known for that alone); a line not known makes it not
    // known.
    llvm::SmallVector<Free, 4> frees;
    bool passed = false;
    for (mlir::Value line : sync.getLines()) {
      bool again = false;
      std::optional<Free> free = lineFree(line, again);
      passed |= again;
      if (!free) {
        if (!again)
          return std::nullopt;
        continue;
      }
      if (!(free = deepened(std::move(*free), depth)))
        return std::nullopt;
      // Each line reaches the sync its own delay late (freeAt's rule).
      shift(*free, -outcomes.delayOf(line));
      frees.push_back(std::move(*free));
    }
    round |= passed;
    if (frees.empty())
      return std::nullopt;
    return latestOf(frees, loops);
  }

  /// `free` `by` cycles later.
  static void shift(Free &free, int64_t by) {
    free.at.base += by;
    if (free.first)
      free.first->base += by;
  }

  /// Where the round before left line `index` of `loop`'s rounds: where
  /// the line a round yields is free, one period earlier; in the first
  /// round, where the line before the loop is free.
  std::optional<Free> leftBy(mlir::scf::ForOp loop, unsigned index,
                             bool &round) {
    size_t depth = pulse::enclosingLoops(loop).size() + 1;
    bool again = false;
    std::optional<Free> end =
        lineFree(loop.getBody()->getTerminator()->getOperand(index), again);
    if (!end) {
      round |= again;
      return std::nullopt;
    }
    if (!(end = deepened(std::move(*end), depth)) || end->first)
      return std::nullopt;
    Time at = end->at;
    at.base -= at.periods.back();
    bool also = false;
    std::optional<Free> before = lineFree(loop.getInitArgs()[index], also);
    if (!before || before->first)
      return std::nullopt;
    before->at.periods.resize(depth, 0);
    Time start = at;
    start.periods.back() = 0;
    // A line the rounds only sync: in a round its sync meets where the
    // other lines are free, which holds from the first round on only if
    // the line before the loop is free no later.
    if (again) {
      Time met = end->at;
      met.periods.back() = 0;
      if (!notBefore(met, before->at))
        return std::nullopt;
    }
    Free free{std::move(at), std::nullopt};
    if (!same(start, before->at))
      free.first = std::move(before->at);
    round |= again || also;
    return free;
  }

  /// Where line `index` that `loop` gives is free: where its last round
  /// leaves it.
  std::optional<Free> after(mlir::scf::ForOp loop, unsigned index,
                            bool &round) {
    size_t depth = pulse::enclosingLoops(loop).size();
    int64_t trips = pulse::constantTripCount(loop).value_or(0);
    mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
    if (trips == 0 || yielded == loop.getRegionIterArg(index)) {
      std::optional<Free> free = lineFree(loop.getInitArgs()[index], round);
      return free ? deepened(std::move(*free), depth) : std::nullopt;
    }
    std::optional<Free> end =
        lineFree(loop.getBody()->getTerminator()->getOperand(index), round);
    if (!end || !(end = deepened(std::move(*end), depth + 1)))
      return std::nullopt;
    Time at = trips == 1 && end->first ? *end->first : end->at;
    at.base += (trips - 1) * at.periods.back();
    at.periods.pop_back();
    return Free{std::move(at), std::nullopt};
  }

#if PULSE_COUPLED
  /// Places `change`, a change of a drive tone that a coupling line's tone
  /// follows, in a kept loop, where the rounds written out place it:
  /// where its line is free, or once the measurements it depends on are
  /// in, if later than its tone is free and no later than the pulse that
  /// plays with it. Where that is not one time in each round, the change
  /// is marked (pulse.unplaced, why): simulating a pump that follows it
  /// refuses the program.
  void placeFollowed(mlir::Operation *change, mlir::Value line,
                     mlir::Operation *opener, size_t depth) {
    const char *why = nullptr;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    std::optional<Time> time = freeAt(change->getOperand(0));
    mlir::Operation *source = nullptr;
    if (time) {
      time->periods.resize(depth, 0);
      source = sourceOf(change->getOperand(0));
    }
    // A tone a loop or branch gives: where it is free there.
    mlir::Value tone = change->getOperand(0);
    if (!time && mlir::isa_and_nonnull<mlir::scf::ForOp, mlir::scf::IfOp>(
                     tone.getDefiningOp())) {
      bool round = false;
      std::optional<Free> free = lineFree(tone, round);
      if (free)
        free = deepened(std::move(*free), depth);
      if (!free || free->first)
        why = "after a loop or branch on its tone whose end is not one "
              "known time";
      else
        time = std::move(free->at);
    }
    std::optional<Time> reached;
    mlir::Operation *by = nullptr;
    if (line) {
      bool round = false;
      // A line a branch takes and does not give back (it is not used
      // after it) is free where it ends in the arms.
      std::optional<Free> free = consumedBefore(line, change)
                                     ? endFrom(line, change->getBlock(), change)
                                     : lineFree(line, round);
      if (free)
        free = deepened(std::move(*free), depth);
      if (!free)
        why = line.getDefiningOp<pulse::SyncOp>()
                  ? "after a sync whose lines are not free at one time in "
                    "each round"
                  : "where its line is not free at one time in each round";
      else if (free->first)
        why = "where its line is free at another time in the first round "
              "than in the others";
      else
        reached = std::move(free->at);
      by = line.getDefiningOp() ? line.getDefiningOp()
                                : line.getParentBlock()->getParentOp();
    } else {
      why = "on no line";
    }
    mlir::Operation *readout = nullptr;
    if (!why)
      if (std::optional<Time> known = measured(change, line, depth, readout)) {
        std::optional<Time> both = latest(reached, *known, loops);
        if (!both)
          why = "after measurements that end before its line is free in "
                "some rounds and after it in others";
        else if (!same(*both, *reached)) {
          reached = std::move(both);
          by = readout;
        }
      }
    std::optional<Time> next = nextPulse(change->getResult(0), depth);
    if (!why) {
      if (!time ||
          (atOrAfter(*reached, *time, loops) && !same(*reached, *time))) {
        if (next && !atOrAfter(*next, *reached, loops))
          why = time ? nullptr
                     : "before a pulse on its tone that starts before its "
                       "line is free";
        else {
          time = reached;
          source = by;
        }
      } else if (!atOrAfter(*time, *reached, loops)) {
        why = "where its tone is free before its line in some rounds and "
              "after it in others";
      }
    }
    if (!why)
      for (int64_t period : time->periods)
        if (period == 0)
          why = "where its line is free at one time in every round (no op "
                "on it in the loop)";
    if (why) {
      std::string text;
      if (depth) {
        text = "in a kept loop";
        if (std::optional<int64_t> trips =
                pulse::constantTripCount(loops.back()))
          text += " of " + std::to_string(*trips) + " rounds";
        if (depth > 1)
          text += " (inside " + std::to_string(depth - 1) +
                  (depth == 2 ? " other loop)" : " other loops)");
        text += ", ";
        text += why;
        text += ", so it has no one place in each round that the rounds "
                "written out give it";
      } else {
        text = "after a loop or branch on its line whose end is not one "
               "known time, so where it is made is not known";
      }
      change->setAttr(pulse::kUnplacedAttr,
                      mlir::StringAttr::get(context, text));
      // A time for the passes that do not simulate a pump: where its tone
      // is free, else once the measurements it depends on are in, else at
      // the start of each round.
      if (!time) {
        mlir::Operation *readout = nullptr;
        time = measured(change, line, depth, readout);
        source = time ? readout : nullptr;
        if (!time)
          time = Time{};
      }
    } else if (change->hasAttr(pulse::kUnplacedAttr)) {
      change->removeAttr(pulse::kUnplacedAttr);
    }
    finish(change, std::move(*time), source, opener, depth);
  }

public:
  /// Checks `change`, a followed change made where `line` is, once every
  /// change is placed: in each round it must be where the rounds written
  /// out place it, else it is marked unplaced. The times it is compared
  /// with are found as the latest of affine functions of the rounds of the
  /// loops around it (`termsFor`), and the rounds where the rounds written
  /// out place it elsewhere as convex sets of rounds, each of which must
  /// hold no round (`holdsEverywhere`): in time that depends on the
  /// program, not on how many rounds it has. Few rounds are walked.
  void checkFollowed(mlir::Operation *change, mlir::Value line) {
    if (change->hasAttr(pulse::kUnplacedAttr))
      return;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    if (!line || consumedBefore(line, change))
      return;
    // Outside loops, a change after no loop or branch is placed as the
    // program written out places it.
    auto fromRegion = [](mlir::Value value) {
      return mlir::isa_and_nonnull<mlir::scf::ForOp, mlir::scf::IfOp>(
          value.getDefiningOp());
    };
    auto syncedFromRegion = [&](mlir::Value value) {
      auto sync = value.getDefiningOp<pulse::SyncOp>();
      return sync && llvm::any_of(sync.getLines(), fromRegion);
    };
    if (loops.empty() && !fromRegion(line) && !syncedFromRegion(line) &&
        !fromRegion(change->getOperand(0)))
      return;
    llvm::SmallVector<int64_t, 2> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = pulse::constantTripCount(loop);
      if (!count || *count < 1)
        return markUnplaced(change, loops);
      trips.push_back(*count);
    }
    mlir::Operation *readout = nullptr;
    Compared compared{change,
                      change->getOperand(0),
                      line,
                      loops,
                      trips,
                      measured(change, line, loops.size(), readout),
                      nextPulse(change->getResult(0), loops.size())};
    // Few rounds in all are walked as the rounds written out have them, as
    // long as the walk stays short; else the terms answer. Where neither
    // does, few rounds are walked in full and more are refused as not
    // known: no check walks more than kEvaluated rounds.
    int64_t all = 1;
    for (int64_t count : trips)
      all = std::min<int64_t>(all * count, kEvaluated + 1);
    std::optional<bool> holds;
    if (all <= kEvaluated)
      holds = holdsInShortWalks(compared);
    if (!holds)
      holds = holdsEverywhere(compared);
    if (!holds && all <= kEvaluated)
      holds = holdsInEachRound(compared);
    if (!holds)
      return markUnplaced(change, loops, /*known=*/false);
    if (!*holds)
      markUnplaced(change, loops);
  }

private:
  void markUnplaced(mlir::Operation *change,
                    llvm::ArrayRef<mlir::scf::ForOp> loops, bool known = true) {
    std::string text;
    if (!known && !loops.empty()) {
      text = "in a kept loop";
      if (std::optional<int64_t> trips = pulse::constantTripCount(loops.back()))
        text += " of " + std::to_string(*trips) + " rounds";
      text += ", where the check does not find where the rounds written out "
              "place it";
    } else if (loops.empty()) {
      text = "after a kept loop, where the rounds written out place it at "
             "another time";
    } else {
      text = "in a kept loop";
      if (std::optional<int64_t> trips = pulse::constantTripCount(loops.back()))
        text += " of " + std::to_string(*trips) + " rounds";
      text += ", where the rounds written out place it at other times in "
              "some rounds";
    }
    change->setAttr(pulse::kUnplacedAttr,
                    mlir::StringAttr::get(change->getContext(), text));
  }

  /// Where timed `op` starts, plus `offset`, in round `at` of the loops
  /// around it (outermost first).
  int64_t cyclesAt(mlir::Operation *op, int64_t offset,
                   llvm::ArrayRef<int64_t> at) const {
    Time time = timeOf(op, offset);
    int64_t cycles = time.base;
    for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
      cycles += time.periods[l] * at[l];
    return cycles;
  }

  /// A followed change and what it is compared with in each round of the
  /// loops around it: where its tone and its line are free, where its
  /// measurements are in and where its next pulse starts.
  struct Compared {
    mlir::Operation *change;
    mlir::Value tone, line;
    llvm::SmallVector<mlir::scf::ForOp> loops;
    llvm::SmallVector<int64_t, 2> trips;
    std::optional<Time> known, next;
  };

  /// Where the rounds written out place the change: where its tone is
  /// free, or later where its line is free or its measurements are in, if
  /// no later than the next pulse with its tone; whether that is `placed`.
  template <typename T>
  static bool writtenAt(T tone, T free, std::optional<T> known,
                        std::optional<T> next, T placed) {
    T reached = free;
    if (known)
      reached = std::max(reached, *known);
    T written = tone;
    if (reached > tone && (!next || *next >= reached))
      written = reached;
    return written == placed;
  }

  // --- The times compared, as the latest of affine functions of rounds.

  /// `constant` plus each loop's round times its coefficient (by loop).
  struct Affine {
    int64_t constant = 0;
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 2> rounds;
    bool operator==(const Affine &other) const {
      return constant == other.constant && rounds == other.rounds;
    }
    int64_t of(mlir::Operation *loop) const {
      for (auto [at, by] : rounds)
        if (at == loop)
          return by;
      return 0;
    }
    /// This plus `times` times `other`.
    Affine plus(const Affine &other, int64_t times = 1) const {
      Affine sum;
      sum.constant = constant + times * other.constant;
      auto a = rounds.begin(), b = other.rounds.begin();
      auto put = [&](mlir::Operation *loop, int64_t by) {
        if (by != 0)
          sum.rounds.push_back({loop, by});
      };
      while (a != rounds.end() || b != other.rounds.end()) {
        if (b == other.rounds.end() ||
            (a != rounds.end() && std::less<>()(a->first, b->first))) {
          put(a->first, a->second);
          ++a;
        } else if (a == rounds.end() || std::less<>()(b->first, a->first)) {
          put(b->first, times * b->second);
          ++b;
        } else {
          put(a->first, a->second + times * b->second);
          ++a, ++b;
        }
      }
      return sum;
    }
    /// With `by` in place of the round of `loop`.
    Affine substituted(mlir::Operation *loop, const Affine &by) const {
      int64_t times = of(loop);
      if (times == 0)
        return *this;
      Affine rest = *this;
      llvm::erase_if(rest.rounds,
                     [&](auto entry) { return entry.first == loop; });
      return rest.plus(by, times);
    }
  };

  /// Rounds where each of `atLeastZero` is at least 0 and each affine of
  /// `divided` is divided by its number; none if `never`.
  struct Guard {
    llvm::SmallVector<Affine, 2> atLeastZero;
    llvm::SmallVector<std::pair<Affine, int64_t>, 1> divided;
    bool never = false;
    bool operator==(const Guard &other) const {
      return never == other.never && atLeastZero == other.atLeastZero &&
             divided == other.divided;
    }
    void atLeast(const Affine &value) {
      if (value.rounds.empty())
        never |= value.constant < 0;
      else if (!llvm::is_contained(atLeastZero, value))
        atLeastZero.push_back(value);
    }
    void equal(const Affine &value) {
      atLeast(value);
      atLeast(Affine{}.plus(value, -1));
    }
    void divides(Affine value, int64_t by) {
      if (by <= 1)
        return;
      value.constant = ((value.constant % by) + by) % by;
      if (value.rounds.empty())
        never |= value.constant != 0;
      else if (!llvm::is_contained(divided, std::make_pair(value, by)))
        divided.push_back({value, by});
    }
    bool mentions(mlir::Operation *loop) const {
      for (const Affine &value : atLeastZero)
        if (value.of(loop))
          return true;
      for (const auto &[value, by] : divided)
        if (value.of(loop))
          return true;
      return false;
    }
    Guard substituted(mlir::Operation *loop, const Affine &by) const {
      Guard guard;
      guard.never = never;
      for (const Affine &value : atLeastZero)
        guard.atLeast(value.substituted(loop, by));
      for (const auto &[value, divisor] : divided)
        guard.divides(value.substituted(loop, by), divisor);
      return guard;
    }
    Guard both(const Guard &other) const {
      Guard guard = *this;
      guard.never |= other.never;
      for (const Affine &value : other.atLeastZero)
        guard.atLeast(value);
      for (const auto &[value, divisor] : other.divided)
        guard.divides(value, divisor);
      return guard;
    }
  };

  /// One of the times a value can be the latest of: `at` where `guard`
  /// holds; none at all (`None`, as no time is found there); or, in a
  /// kept loop's body, what the loop carries in by iter arg `arg`
  /// (`Carried`, until the loop's closed form takes its place).
  struct Term {
    enum class Kind : uint8_t { At, None, Carried };
    Kind kind = Kind::At;
    Guard guard;
    Affine at;
    mlir::Operation *loop = nullptr;
    unsigned arg = 0;
    Term substituted(mlir::Operation *round, const Affine &by) const {
      Term term = *this;
      term.guard = guard.substituted(round, by);
      term.at = at.substituted(round, by);
      return term;
    }
  };
  using Terms = std::vector<Term>;

  /// More terms than this in a value, or more steps in the walks of a
  /// loop's iter args: the terms give no answer.
  static constexpr size_t kTerms = 512;
  /// At most this many rounds in all of the loops around a change: the
  /// terms are evaluated in each round (cheaper than building the sets).
  static constexpr int64_t kEvaluated = 64;
  /// More cells than this, or a period over kPeriod, or a guard on more
  /// than one loop's round: the terms give no answer.
  static constexpr size_t kCells = 4096;
  static constexpr int64_t kPeriod = 64;
  static constexpr size_t kWalks = 4096;

  /// Per loop mentioned, the rounds [low, high] a guard's bounds on that
  /// loop's round alone leave, from 0 to its trip count; none if empty.
  struct Within {
    mlir::Operation *loop;
    int64_t low, high;
  };
  static std::optional<llvm::SmallVector<Within, 4>>
  spansOf(const Guard &guard) {
    llvm::SmallVector<Within, 4> spans;
    auto spanOf = [&](mlir::Operation *loop) -> Within & {
      for (Within &span : spans)
        if (span.loop == loop)
          return span;
      // A closed form is also asked of round `trips`, what the loop gives.
      int64_t trips =
          pulse::constantTripCount(mlir::cast<mlir::scf::ForOp>(loop))
              .value_or(std::numeric_limits<int32_t>::max());
      spans.push_back({loop, 0, trips});
      return spans.back();
    };
    if (guard.never)
      return std::nullopt;
    for (const Affine &value : guard.atLeastZero) {
      for (auto [loop, by] : value.rounds)
        spanOf(loop);
      if (value.rounds.size() != 1)
        continue;
      auto [loop, by] = value.rounds.front();
      Within &span = spanOf(loop);
      if (by > 0)
        span.low = std::max(span.low, ceilDivide(-value.constant, by));
      else
        span.high = std::min(span.high, floorDivide(value.constant, -by));
    }
    for (const auto &[value, by] : guard.divided)
      for (auto [loop, times] : value.rounds)
        spanOf(loop);
    for (const Within &span : spans)
      if (span.low > span.high)
        return std::nullopt;
    return spans;
  }

  /// Whether every round `spans` (of a guard `from`) leaves meets
  /// `guard`, as far as is seen without solving.
  static bool implies(const Guard &from, llvm::ArrayRef<Within> spans,
                      const Guard &guard) {
    if (guard.never)
      return false;
    auto spanOf = [&](mlir::Operation *loop) -> const Within * {
      for (const Within &span : spans)
        if (span.loop == loop)
          return &span;
      return nullptr;
    };
    for (const Affine &value : guard.atLeastZero) {
      if (llvm::is_contained(from.atLeastZero, value))
        continue;
      bool met = false;
      if (value.rounds.size() == 1) {
        auto [loop, by] = value.rounds.front();
        if (const Within *span = spanOf(loop))
          met = std::min(by * span->low, by * span->high) + value.constant >= 0;
      }
      for (const Affine &have : from.atLeastZero)
        met |= have.rounds == value.rounds && have.constant <= value.constant;
      if (!met)
        return false;
    }
    for (const auto &[value, by] : guard.divided) {
      if (llvm::is_contained(from.divided, std::make_pair(value, by)))
        continue;
      if (value.rounds.size() != 1)
        return false;
      auto [loop, times] = value.rounds.front();
      const Within *span = spanOf(loop);
      if (!span || span->low != span->high)
        return false;
      int64_t at = times * span->low + value.constant;
      if (((at % by) + by) % by != 0)
        return false;
    }
    return true;
  }

  /// Drops the terms that never hold and those another term holds wherever
  /// they do and is at least as late as in every round they hold.
  void tidy(Terms &terms) {
    llvm::SmallVector<std::optional<llvm::SmallVector<Within, 4>>, 8> spans;
    spans.reserve(terms.size());
    for (const Term &term : terms)
      spans.push_back(spansOf(term.guard));
    // Whether `other` makes `term` (with rounds `within`) redundant.
    auto covers = [&](const Term &other, const Term &term,
                      llvm::ArrayRef<Within> within) {
      if (other.kind != term.kind)
        return false;
      if (term.kind == Term::Kind::Carried &&
          (other.loop != term.loop || other.arg != term.arg))
        return false;
      if (term.kind == Term::Kind::At) {
        Affine gap = other.at.plus(term.at, -1);
        int64_t least = gap.constant;
        for (auto [loop, by] : gap.rounds) {
          const Within *span = nullptr;
          for (const Within &each : within)
            if (each.loop == loop)
              span = &each;
          if (span)
            least += std::min(by * span->low, by * span->high);
          else if (by < 0)
            return false;
        }
        if (least < 0)
          return false;
      }
      return other.guard == term.guard ||
             implies(term.guard, within, other.guard);
    };
    // Each term is dropped if one kept covers it, else kept in place of
    // those it covers: every term dropped is covered by one kept.
    Terms kept;
    llvm::SmallVector<size_t, 8> keptFrom;
    for (size_t i = 0; i < terms.size(); ++i) {
      if (!spans[i])
        continue;
      if (llvm::any_of(keptFrom, [&](size_t j) {
            return covers(terms[j], terms[i], *spans[i]);
          }))
        continue;
      llvm::erase_if(keptFrom, [&](size_t j) {
        return covers(terms[i], terms[j], *spans[j]);
      });
      keptFrom.push_back(i);
    }
    llvm::sort(keptFrom);
    for (size_t i : keptFrom)
      kept.push_back(std::move(terms[i]));
    if (kept.size() > kTerms)
      symbolicFailed = true;
    terms = std::move(kept);
  }

  static int64_t floorDivide(int64_t a, int64_t b) {
    int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
  }
  static int64_t ceilDivide(int64_t a, int64_t b) {
    return -floorDivide(-a, b);
  }

  /// When timed `op` starts plus `offset`, by the rounds of its loops.
  Affine cyclesOf(mlir::Operation *op, int64_t offset) const {
    Time time = timeOf(op, offset);
    llvm::SmallVector<mlir::scf::ForOp, 2> around = pulse::enclosingLoops(op);
    Affine at;
    at.constant = time.base;
    for (size_t l = 0; l < time.periods.size() && l < around.size(); ++l)
      at = at.plus(Affine{0, {{around[l].getOperation(), time.periods[l]}}});
    return at;
  }

  /// The terms of `value`, found without recursion; null once the terms
  /// give no answer.
  const Terms *termsFor(mlir::Value root) {
    std::vector<mlir::Value> stack{root};
    while (!stack.empty() && !symbolicFailed) {
      mlir::Value value = stack.back();
      if (termsOf.count(value)) {
        stack.pop_back();
        continue;
      }
      llvm::SmallVector<mlir::Value, 8> needs;
      std::optional<Terms> made = makeTerms(value, needs);
      if (!made) {
        for (mlir::Value need : needs)
          stack.push_back(need);
        continue;
      }
      stack.pop_back();
      tidy(*made);
      termsOf.try_emplace(value, std::move(*made));
    }
    if (symbolicFailed)
      return nullptr;
    return &termsOf.find(root)->second;
  }

  /// The terms of `value` from those of the values it is found from; none
  /// with those not yet found added to `needs`.
  std::optional<Terms> makeTerms(mlir::Value value,
                                 llvm::SmallVectorImpl<mlir::Value> &needs) {
    auto get = [&](mlir::Value from) -> const Terms * {
      auto it = termsOf.find(from);
      if (it != termsOf.end())
        return &it->second;
      needs.push_back(from);
      return nullptr;
    };
    Term none, zero;
    none.kind = Term::Kind::None;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *owner = argument.getOwner()->getParentOp();
      if (auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner)) {
        if (argument.getArgNumber() == 0)
          return Terms{none};
        Term carried;
        carried.kind = Term::Kind::Carried;
        carried.loop = loop;
        carried.arg = argument.getArgNumber() - 1;
        return Terms{carried};
      }
      if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
        return Terms{zero};
      return Terms{none};
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    auto all = [&](auto &&values) {
      Terms out;
      bool found = true;
      for (mlir::Value from : values)
        if (const Terms *terms = get(from))
          out.insert(out.end(), terms->begin(), terms->end());
        else
          found = false;
      return found ? std::optional<Terms>(std::move(out)) : std::nullopt;
    };
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return Terms{none};
      if (*trips == 0)
        return all(std::array<mlir::Value, 1>{loop.getInitArgs()[index]});
      bool found = all(loop.getBody()->getTerminator()->getOperands()) &&
                   all(loop.getInitArgs());
      if (!found)
        return std::nullopt;
      const std::vector<Terms> *closed = closedForm(loop);
      if (!closed)
        return Terms{};
      Terms out;
      for (const Term &term : (*closed)[index])
        out.push_back(term.substituted(loop, Affine{*trips, {}}));
      return out;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return Terms{none};
      return all(
          std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                     branch.elseYield().getOperand(index)});
    }
    if (isFrameChange(def) || isPulse(def) ||
        mlir::isa<pulse::WaitOp, pulse::DriveBasebandOp>(def)) {
      if (!pulse::hasStart(def))
        return Terms{none};
      Term at;
      at.at = cyclesOf(def, isFrameChange(def)
                                ? 0
                                : pulse::scheduledDuration(def).value_or(0));
      return Terms{at};
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<Terms> out = all(sync.getLines());
      if (out)
        out->push_back(zero);
      return out;
    }
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::GetCouplingLineOp, pulse::ToneOp>(def))
      return Terms{zero};
    return Terms{none};
  }

  /// What kept `loop` carries into its round k, by iter arg, as terms of k
  /// (and of the loops around it), from what its rounds give (`yields`):
  /// in round k, iter arg a holds what round k - 1 - L gave of iter arg c
  /// (not from the iter args) for every walk of L steps from c to a in the
  /// graph of what each iter arg is given from, the latest at the shortest
  /// walk (no time moves back from round to round); and the value c first
  /// holds, where a walk of exactly k steps leads from c to a (a set of
  /// lengths that ends in a period). Null if not found so.
  const std::vector<Terms> *closedForm(mlir::scf::ForOp loop) {
    auto [it, inserted] = closedForms.try_emplace(loop.getOperation());
    if (!inserted)
      return it->second ? &*it->second : nullptr;
    mlir::Operation *self = loop.getOperation();
    unsigned count = loop.getNumRegionIterArgs();
    mlir::Operation *yield = loop.getBody()->getTerminator();
    std::vector<llvm::SmallBitVector> edges(count, llvm::SmallBitVector(count));
    std::vector<Terms> own(count);
    bool known = true;
    for (unsigned a = 0; a < count && known; ++a)
      for (const Term &term : termsOf.find(yield->getOperand(a))->second) {
        if (term.kind == Term::Kind::Carried && term.loop == self) {
          known &= term.guard.atLeastZero.empty() &&
                   term.guard.divided.empty() && !term.guard.never;
          edges[term.arg].set(a);
          continue;
        }
        known &= !term.guard.mentions(self) &&
                 (term.kind != Term::Kind::At || term.at.of(self) >= 0);
        own[a].push_back(term);
      }
    // reach[L][c]: the iter args with a walk of L steps from c.
    std::vector<std::vector<llvm::SmallBitVector>> reach;
    std::map<std::vector<bool>, size_t> seen;
    std::vector<llvm::SmallBitVector> walk(count, llvm::SmallBitVector(count));
    for (unsigned c = 0; c < count; ++c)
      walk[c].set(c);
    size_t start = 0;
    while (known) {
      std::vector<bool> key;
      for (const auto &row : walk)
        for (unsigned a = 0; a < count; ++a)
          key.push_back(row.test(a));
      auto [found, added] = seen.try_emplace(key, reach.size());
      if (!added) {
        start = found->second;
        break;
      }
      if (reach.size() >= kWalks) {
        known = false;
        break;
      }
      reach.push_back(walk);
      std::vector<llvm::SmallBitVector> next(count,
                                             llvm::SmallBitVector(count));
      for (unsigned c = 0; c < count; ++c)
        for (unsigned x : walk[c].set_bits())
          next[c] |= edges[x];
      walk = std::move(next);
    }
    if (!known) {
      symbolicFailed = true;
      return nullptr;
    }
    size_t period = reach.size() - start;
    Affine round{0, {{self, 1}}};
    std::vector<Terms> closed(count);
    for (unsigned a = 0; a < count; ++a)
      for (unsigned c = 0; c < count; ++c) {
        for (size_t steps = 0; steps < reach.size(); ++steps) {
          if (!reach[steps][c].test(a))
            continue;
          Affine then = round;
          then.constant -= 1 + static_cast<int64_t>(steps);
          for (const Term &term : own[c]) {
            Term moved = term.substituted(self, then);
            moved.guard.atLeast(then);
            closed[a].push_back(std::move(moved));
          }
          break;
        }
        const Terms &first = termsOf.find(loop.getInitArgs()[c])->second;
        for (size_t steps = 0; steps < reach.size(); ++steps) {
          if (!reach[steps][c].test(a))
            continue;
          Guard when;
          Affine after = round;
          after.constant -= static_cast<int64_t>(steps);
          if (steps < start) {
            when.equal(after);
          } else {
            when.atLeast(after);
            when.divides(after, static_cast<int64_t>(period));
          }
          for (const Term &term : first) {
            Term held = term;
            held.guard = term.guard.both(when);
            closed[a].push_back(std::move(held));
          }
        }
      }
    for (Terms &terms : closed)
      tidy(terms);
    if (symbolicFailed)
      return nullptr;
    it = closedForms.find(self);
    it->second = std::move(closed);
    return &*it->second;
  }

  /// `terms` with what each kept loop carries in, by its closed form, in
  /// place of its iter args; none once the terms give no answer.
  std::optional<Terms> resolved(Terms terms) {
    Terms out;
    for (Term &term : terms) {
      if (term.kind != Term::Kind::Carried) {
        out.push_back(std::move(term));
        continue;
      }
      std::optional<Terms> carried = resolvedArg(term.loop, term.arg);
      if (!carried)
        return std::nullopt;
      for (const Term &inner : *carried) {
        Term held = inner;
        held.guard = inner.guard.both(term.guard);
        out.push_back(std::move(held));
      }
    }
    tidy(out);
    if (symbolicFailed)
      return std::nullopt;
    return out;
  }

  std::optional<Terms> resolvedArg(mlir::Operation *op, unsigned arg) {
    if (auto it = resolvedArgs.find({op, arg}); it != resolvedArgs.end())
      return it->second;
    auto loop = mlir::cast<mlir::scf::ForOp>(op);
    for (mlir::Value value : loop.getBody()->getTerminator()->getOperands())
      if (!termsFor(value))
        return std::nullopt;
    for (mlir::Value value : loop.getInitArgs())
      if (!termsFor(value))
        return std::nullopt;
    const std::vector<Terms> *closed = closedForm(loop);
    if (!closed)
      return std::nullopt;
    std::optional<Terms> out = resolved((*closed)[arg]);
    if (out)
      resolvedArgs.try_emplace({op, arg}, *out);
    return out;
  }

  /// Whether the change holds in every round, from the terms of its tone
  /// and line: evaluated in each round if there are few, else asked of the
  /// cells of rounds; none if the terms are not found or not of that form.
  std::optional<bool> holdsEverywhere(const Compared &compared) {
    using namespace mlir::presburger;
    std::optional<Terms> tone, line;
    if (const Terms *found = termsFor(compared.tone))
      tone = *found;
    if (const Terms *found = termsFor(compared.line))
      line = *found;
    if (!tone || !line)
      return std::nullopt;
    tone = resolved(std::move(*tone));
    line = resolved(std::move(*line));
    if (!tone || !line)
      return std::nullopt;
    unsigned dims = compared.loops.size();
    int64_t all = 1;
    for (int64_t count : compared.trips)
      all = std::min<int64_t>(all * count, kEvaluated + 1);
    if (all <= kEvaluated)
      return holdsInEachRound(compared, *tone, *line);
    PresburgerSpace space = PresburgerSpace::getSetSpace(dims);
    llvm::SmallVector<mlir::Operation *, 2> rounds;
    for (mlir::scf::ForOp loop : compared.loops)
      rounds.push_back(loop.getOperation());
    auto affineOf = [&](const Time &time) {
      Affine at;
      at.constant = time.base;
      for (size_t l = 0; l < time.periods.size() && l < dims; ++l)
        at = at.plus(Affine{0, {{rounds[l], time.periods[l]}}});
      return at;
    };
    Affine placed = affineOf(timeOf(compared.change, 0));
    // Every guard bounds or takes a residue of one loop's round (closed
    // forms only shift a loop's own round or fix it). So the rounds split
    // into cells, per loop an interval between the bounds' boundaries and
    // a residue modulo the periods, where every guard holds or fails as a
    // whole; in a cell the times are affine and the latest of them is
    // asked of each term in turn, so every region checked is convex.
    auto dimOf = [&](mlir::Operation *loop) -> std::optional<unsigned> {
      auto at = llvm::find(rounds, loop);
      if (at == rounds.end())
        return std::nullopt;
      return at - rounds.begin();
    };
    std::vector<std::vector<int64_t>> bounds(dims);
    std::vector<int64_t> periods(dims, 1);
    for (unsigned d = 0; d < dims; ++d)
      bounds[d] = {0, compared.trips[d]};
    bool simple = true;
    auto single = [&](const Affine &value) -> std::optional<unsigned> {
      if (value.rounds.size() != 1)
        return std::nullopt;
      return dimOf(value.rounds.front().first);
    };
    for (const Terms *terms : {&*tone, &*line})
      for (const Term &term : *terms) {
        for (const Affine &value : term.guard.atLeastZero) {
          std::optional<unsigned> d = single(value);
          if (!d) {
            simple = false;
            continue;
          }
          // by k + c >= 0: true from (or up to) -c / by.
          int64_t by = value.rounds.front().second, c = value.constant;
          int64_t edge = by > 0 ? ceilDivide(-c, by) : floorDivide(c, -by) + 1;
          bounds[*d].push_back(
              std::clamp<int64_t>(edge, 0, compared.trips[*d]));
        }
        for (const auto &[value, by] : term.guard.divided) {
          std::optional<unsigned> d = single(value);
          if (!d) {
            simple = false;
            continue;
          }
          periods[*d] = std::lcm(periods[*d], by);
          if (periods[*d] > kPeriod)
            simple = false;
        }
        for (auto [loop, by] : term.at.rounds)
          if (!dimOf(loop))
            simple = false;
      }
    if (!simple)
      return std::nullopt;
    for (unsigned d = 0; d < dims; ++d) {
      llvm::sort(bounds[d]);
      bounds[d].erase(std::unique(bounds[d].begin(), bounds[d].end()),
                      bounds[d].end());
    }
    // A cell: per loop the rounds [low, high], with the given residue
    // modulo the loop's period, or any (-1).
    struct Span {
      int64_t low, high, residue;
    };
    llvm::SmallVector<Span, 4> cell(dims);
    for (unsigned d = 0; d < dims; ++d)
      cell[d] = {0, compared.trips[d] - 1, periods[d] > 1 ? -1 : 0};
    // Whether `guard` holds in every round of the cell (true), in none
    // (false), or in some: then `split` is the loop to split the cell on,
    // by its residue (`byResidue`) or its bounds.
    std::optional<unsigned> split;
    bool byResidue = false;
    auto holdsIn = [&](const Guard &guard) -> std::optional<bool> {
      if (guard.never)
        return false;
      std::optional<unsigned> mixed;
      bool residues = false;
      for (const Affine &value : guard.atLeastZero) {
        unsigned d = *single(value);
        int64_t by = value.rounds.front().second;
        bool low = by * cell[d].low + value.constant >= 0,
             high = by * cell[d].high + value.constant >= 0;
        if (!low && !high)
          return false;
        if (low != high && !mixed)
          mixed = d;
      }
      for (const auto &[value, by] : guard.divided) {
        unsigned d = *single(value);
        int64_t residue = cell[d].low == cell[d].high ? cell[d].low % periods[d]
                                                      : cell[d].residue;
        if (residue < 0) {
          if (!mixed)
            mixed = d, residues = true;
          continue;
        }
        int64_t at = value.rounds.front().second * residue + value.constant;
        if (((at % by) + by) % by != 0)
          return false;
      }
      if (mixed) {
        if (!split)
          split = mixed, byResidue = residues;
        return std::nullopt;
      }
      return true;
    };
    // The cell's rounds and each of `atLeast` at least 0: empty?
    auto empty = [&](llvm::ArrayRef<Affine> atLeast) {
      IntegerPolyhedron poly(space);
      llvm::SmallVector<unsigned, 4> quotients(dims, 0);
      for (unsigned d = 0; d < dims; ++d)
        if (periods[d] > 1 && cell[d].residue >= 0) {
          llvm::SmallVector<int64_t, 8> dividend(poly.getNumCols(), 0);
          dividend[d] = 1;
          dividend.back() = -cell[d].residue;
          quotients[d] = poly.addLocalFloorDiv(dividend, periods[d]);
        }
      unsigned width = poly.getNumCols();
      auto row = [&](const Affine &value) {
        llvm::SmallVector<int64_t, 8> out(width, 0);
        out.back() = value.constant;
        for (auto [loop, by] : value.rounds)
          out[*dimOf(loop)] = by;
        return out;
      };
      for (unsigned d = 0; d < dims; ++d) {
        llvm::SmallVector<int64_t, 8> low(width, 0), high(width, 0);
        low[d] = 1;
        low.back() = -cell[d].low;
        high[d] = -1;
        high.back() = cell[d].high;
        poly.addInequality(low);
        poly.addInequality(high);
        if (periods[d] > 1 && cell[d].residue >= 0) {
          llvm::SmallVector<int64_t, 8> eq(width, 0);
          eq[d] = 1;
          eq[quotients[d]] = -periods[d];
          eq.back() = -cell[d].residue;
          poly.addEquality(eq);
        }
      }
      for (const Affine &value : atLeast)
        poly.addInequality(row(value));
      return poly.isIntegerEmpty();
    };
    // Whether `a` is at least `b` in every round of the cell (at its
    // corners; both affine).
    auto noEarlier = [&](const Affine &a, const Affine &b) {
      Affine gap = a.plus(b, -1);
      int64_t least = gap.constant;
      for (auto [loop, by] : gap.rounds) {
        const Span &span = cell[*dimOf(loop)];
        least += std::min(by * span.low, by * span.high);
      }
      return least >= 0;
    };
    // The terms of `terms` holding in the cell, none dominated; none if a
    // "no time" holds there; an empty list if no term holds.
    auto active =
        [&](const Terms &terms) -> std::optional<std::vector<Affine>> {
      std::vector<Affine> out;
      for (const Term &term : terms) {
        std::optional<bool> holds = holdsIn(term.guard);
        if (!holds)
          return std::nullopt;
        if (!*holds)
          continue;
        if (term.kind != Term::Kind::At)
          return std::nullopt;
        out.push_back(term.at);
      }
      std::vector<Affine> kept;
      for (size_t i = 0; i < out.size(); ++i) {
        bool dominated = false;
        for (size_t j = 0; j < out.size() && !dominated; ++j)
          dominated = j != i && noEarlier(out[j], out[i]) &&
                      (!noEarlier(out[i], out[j]) || j < i);
        if (!dominated)
          kept.push_back(out[i]);
      }
      return kept;
    };
    auto minus = [](const Affine &a, const Affine &b, int64_t by = 0) {
      Affine gap = a.plus(b, -1);
      gap.constant -= by;
      return gap;
    };
    std::optional<Affine> next =
        compared.next ? std::optional<Affine>(affineOf(*compared.next))
                      : std::nullopt;
    std::optional<Affine> known =
        compared.known ? std::optional<Affine>(affineOf(*compared.known))
                       : std::nullopt;
    // Whether some round of the cell is placed otherwise; none if a
    // guard holds in some of its rounds only (`split` set).
    auto otherwise = [&]() -> std::optional<bool> {
      split.reset();
      std::optional<std::vector<Affine>> tones = active(*tone);
      if (split)
        return std::nullopt;
      std::optional<std::vector<Affine>> lines = active(*line);
      if (split)
        return std::nullopt;
      if (!tones || !lines || tones->empty() || lines->empty())
        return true;
      std::vector<Affine> reached = *lines;
      if (known)
        reached.push_back(*known);
      for (size_t a = 0; a < tones->size(); ++a)
        for (size_t r = 0; r < reached.size(); ++r) {
          const Affine &t = (*tones)[a], &p = reached[r];
          // Where t is the latest tone term and p the latest reached.
          llvm::SmallVector<Affine, 16> where;
          for (size_t b = 0; b < tones->size(); ++b)
            if (b != a)
              where.push_back(minus(t, (*tones)[b]));
          for (size_t s = 0; s < reached.size(); ++s)
            if (s != r)
              where.push_back(minus(p, reached[s]));
          if (empty(where))
            continue;
          auto with = [&](std::initializer_list<Affine> more) {
            llvm::SmallVector<Affine, 16> all(where.begin(), where.end());
            all.append(more.begin(), more.end());
            return !empty(all);
          };
          // Written at p (p later than t, no later than next): p is not
          // placed; written at t: t is not placed.
          bool bad =
              (next ? with({minus(p, t, 1), minus(*next, p),
                            minus(p, placed, 1)}) ||
                          with({minus(p, t, 1), minus(*next, p),
                                minus(placed, p, 1)})
                    : with({minus(p, t, 1), minus(p, placed, 1)}) ||
                          with({minus(p, t, 1), minus(placed, p, 1)})) ||
              with({minus(t, p), minus(t, placed, 1)}) ||
              with({minus(t, p), minus(placed, t, 1)}) ||
              (next && (with({minus(p, *next, 1), minus(t, placed, 1)}) ||
                        with({minus(p, *next, 1), minus(placed, t, 1)})));
          if (bad)
            return true;
        }
      return false;
    };
    // The cells, split only on the loops a guard holds in part of: as
    // many as the ways the terms' guards change, not their product.
    size_t visited = 0;
    bool tooMany = false;
    std::function<bool()> each = [&]() -> bool {
      if (++visited > kCells) {
        tooMany = true;
        return false;
      }
      std::optional<bool> bad = otherwise();
      if (bad)
        return !*bad;
      unsigned d = *split;
      Span whole = cell[d];
      bool holds = true;
      if (byResidue) {
        for (int64_t residue = 0; residue < periods[d] && holds; ++residue) {
          int64_t first =
              whole.low +
              ((residue - whole.low) % periods[d] + periods[d]) % periods[d];
          if (first > whole.high)
            continue;
          cell[d] = {whole.low, whole.high, residue};
          holds = each();
        }
      } else {
        auto from = llvm::upper_bound(bounds[d], whole.low);
        int64_t low = whole.low;
        for (; holds && low <= whole.high; ++from) {
          int64_t high = from == bounds[d].end()
                             ? whole.high
                             : std::min(whole.high, *from - 1);
          cell[d] = {low, high, whole.residue};
          holds = each();
          low = high + 1;
          if (from == bounds[d].end())
            break;
        }
      }
      cell[d] = whole;
      return holds;
    };
    bool holds = each();
    if (tooMany)
      return std::nullopt;
    return holds;
  }

  /// Whether the change holds in every round, by `tone`'s and `line`'s
  /// terms evaluated in each.
  bool holdsInEachRound(const Compared &compared, const Terms &tone,
                        const Terms &line) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    llvm::SmallVector<mlir::Operation *, 2> loops;
    for (mlir::scf::ForOp loop : compared.loops)
      loops.push_back(loop.getOperation());
    auto value = [&](const Affine &affine) {
      int64_t sum = affine.constant;
      for (auto [loop, by] : affine.rounds)
        sum += by * at[llvm::find(loops, loop) - loops.begin()];
      return sum;
    };
    auto holds = [&](const Guard &guard) {
      if (guard.never)
        return false;
      for (const Affine &affine : guard.atLeastZero)
        if (value(affine) < 0)
          return false;
      for (const auto &[affine, by] : guard.divided)
        if (value(affine) % by != 0)
          return false;
      return true;
    };
    // The latest time of `terms` in round `at`; none if none or not known.
    auto latest = [&](const Terms &terms) -> std::optional<int64_t> {
      std::optional<int64_t> found;
      for (const Term &term : terms) {
        if (!holds(term.guard))
          continue;
        if (term.kind != Term::Kind::At)
          return std::nullopt;
        int64_t time = value(term.at);
        found = found ? std::max(*found, time) : time;
      }
      return found;
    };
    auto timed = [&](const std::optional<Time> &time) {
      return time ? std::optional<int64_t>(cyclesFrom(*time, at))
                  : std::nullopt;
    };
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> toneFree = latest(tone), lineFree = latest(line);
        return toneFree && lineFree &&
               writtenAt<int64_t>(*toneFree, *lineFree, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    return each(0);
  }

  static int64_t cyclesFrom(const Time &time, llvm::ArrayRef<int64_t> at) {
    int64_t cycles = time.base;
    for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
      cycles += time.periods[l] * at[l];
    return cycles;
  }

  /// Whether the change holds in every round, walking back from each
  /// round as the rounds written out have it; none if a walk goes through
  /// more than kDeepest branches or syncs, or takes more than kSteps steps.
  std::optional<bool> holdsInShortWalks(const Compared &compared) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    bool aborted = false;
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> tone = shortAt(compared.tone, at, 0, aborted);
        std::optional<int64_t> free = shortAt(compared.line, at, 0, aborted);
        if (aborted || !tone || !free)
          return false;
        auto timed = [&](const std::optional<Time> &time) {
          return time ? std::optional<int64_t>(cyclesFrom(*time, at))
                      : std::nullopt;
        };
        return writtenAt<int64_t>(*tone, *free, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    bool holds = each(0);
    if (aborted)
      return std::nullopt;
    return holds;
  }

  static constexpr int kDeepest = 64;
  static constexpr int kSteps = 4096;

  /// Where tone or line version `value` is free in round `at`, as valueAt
  /// finds it, by a walk that recurses at branches and syncs only; none
  /// with `aborted` set past kDeepest of them or kSteps steps (and nothing
  /// found by that walk kept).
  std::optional<int64_t> shortAt(mlir::Value value,
                                 llvm::ArrayRef<int64_t> round, int depth,
                                 bool &aborted) {
    if (aborted)
      return std::nullopt;
    if (depth > kDeepest) {
      aborted = true;
      return std::nullopt;
    }
    std::vector<int64_t> at(
        round.begin(), round.begin() + std::min(round.size(), levelOf(value)));
    Key key{value.getAsOpaquePointer(), at};
    if (auto found = shortValues.find(key); found != shortValues.end())
      return found->second;
    if (tooDeep.count(key)) {
      aborted = true;
      return std::nullopt;
    }
    std::optional<int64_t> result;
    bool done = false;
    for (int steps = 0; steps < kSteps && !done; ++steps) {
      at.resize(std::min(at.size(), levelOf(value)));
      if (at.size() != levelOf(value)) {
        done = true;
        break;
      }
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        mlir::Operation *owner = argument.getOwner()->getParentOp();
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner);
        if (!loop) {
          if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
            result = 0;
          done = true;
          break;
        }
        if (argument.getArgNumber() == 0) {
          done = true;
          break;
        }
        unsigned index = argument.getArgNumber() - 1;
        if (at.back() == 0) {
          at.pop_back();
          value = loop.getInitArgs()[index];
        } else {
          --at.back();
          value = loop.getBody()->getTerminator()->getOperand(index);
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (!trips) {
          done = true;
          break;
        }
        if (*trips == 0) {
          value = loop.getInitArgs()[index];
        } else {
          at.push_back(*trips - 1);
          value = loop.getBody()->getTerminator()->getOperand(index);
        }
        continue;
      }
      // A branch is free where both arms are; a sync, where all its lines
      // are. One not known makes it not known.
      auto latest = [&](auto &&values, int64_t from) {
        for (mlir::Value source : values) {
          std::optional<int64_t> found =
              shortAt(source, at, depth + 1, aborted);
          if (aborted || !found)
            return std::optional<int64_t>();
          from = std::max(from, *found);
        }
        return std::optional<int64_t>(from);
      };
      done = true;
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        if (!branch.getElseRegion().empty())
          result = latest(
              std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                         branch.elseYield().getOperand(index)},
              std::numeric_limits<int64_t>::min());
      } else if (isFrameChange(def)) {
        if (pulse::hasStart(def))
          result = cyclesAt(def, 0, at);
      } else if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
                 mlir::isa<pulse::DriveBasebandOp>(def)) {
        if (pulse::hasStart(def))
          result = cyclesAt(def, pulse::scheduledDuration(def).value_or(0), at);
      } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
        result = latest(sync.getLines(), 0);
      } else if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                           pulse::GetCouplingLineOp, pulse::ToneOp>(def)) {
        result = 0;
      }
    }
    if (!done)
      aborted = true;
    if (aborted) {
      // A later walk through here gives up at once.
      tooDeep.insert(std::move(key));
      return std::nullopt;
    }
    shortValues.emplace(std::move(key), result);
    return result;
  }

  /// Whether the change holds in every round, round by round.
  bool holdsInEachRound(const Compared &compared) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    auto evaluate = [&](const Time &time) {
      int64_t cycles = time.base;
      for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
        cycles += time.periods[l] * at[l];
      return cycles;
    };
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> tone = valueAt(compared.tone, at);
        std::optional<int64_t> free = valueAt(compared.line, at);
        if (!tone || !free)
          return false;
        auto timed = [&](const std::optional<Time> &time) {
          return time ? std::optional<int64_t>(evaluate(*time)) : std::nullopt;
        };
        return writtenAt<int64_t>(*tone, *free, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    return each(0);
  }

  // --- Round by round: each value in each round, found once.

  /// A value and the round of each loop around it, outermost first.
  using Key = std::pair<const void *, std::vector<int64_t>>;

  /// What valueAt finds next: `value` in round `at`.
  struct Task {
    mlir::Value value;
    std::vector<int64_t> at;
  };

  /// The loops around `value`'s definition (for a loop's iter arg, that
  /// loop too).
  static size_t levelOf(mlir::Value value) {
    size_t level = 0;
    for (mlir::Operation *op = value.getParentRegion()->getParentOp(); op;
         op = op->getParentOp())
      level += mlir::isa<mlir::scf::ForOp>(op);
    return level;
  }

  /// Where tone or line version `value` is free in round `at` of the loops
  /// around it, as the rounds written out have it: the end of the op that
  /// gave it; none if not known. Each value is found once in each round, in
  /// steps of its own (so a walk of any length runs in no deeper a stack).
  std::optional<int64_t> valueAt(mlir::Value value,
                                 llvm::ArrayRef<int64_t> at) {
    std::vector<int64_t> round(
        at.begin(), at.begin() + std::min(at.size(), levelOf(value)));
    Key key{value.getAsOpaquePointer(), round};
    if (auto found = valuesAt.find(key); found != valuesAt.end())
      return found->second;
    std::vector<Task> tasks{Task{value, std::move(round)}};
    run(tasks);
    return valuesAt.at(key);
  }

  /// Runs `tasks` and the tasks they need, last first.
  void run(std::vector<Task> &tasks) {
    while (!tasks.empty()) {
      Task task = tasks.back();
      if (find(task, tasks))
        tasks.pop_back();
    }
  }

  /// valueAt's answer for `value` in round `at`, if found; else null, with
  /// a task to find it added to `tasks`.
  const std::optional<int64_t> *
  found(mlir::Value value, std::vector<int64_t> at, std::vector<Task> &tasks) {
    at.resize(std::min(at.size(), levelOf(value)));
    auto it = valuesAt.find(Key{value.getAsOpaquePointer(), at});
    if (it != valuesAt.end())
      return &it->second;
    tasks.push_back(Task{value, std::move(at)});
    return nullptr;
  }

  /// Finds task's value in its round: true once found, else false with what
  /// it needs added to `tasks`.
  bool find(const Task &task, std::vector<Task> &tasks) {
    Key key{task.value.getAsOpaquePointer(), task.at};
    if (valuesAt.count(key))
      return true;
    std::optional<int64_t> result;
    if (!step(task.value, task.at, tasks, result))
      return false;
    valuesAt.emplace(std::move(key), result);
    return true;
  }

  /// One step of the walk from `value` in round `at`: true with `result`
  /// set when what it needs is found, else false with that added to
  /// `tasks`.
  bool step(mlir::Value value, const std::vector<int64_t> &at,
            std::vector<Task> &tasks, std::optional<int64_t> &result) {
    if (at.size() != levelOf(value))
      return true;
    auto take = [&](mlir::Value from, std::vector<int64_t> round) {
      const std::optional<int64_t> *found =
          this->found(from, std::move(round), tasks);
      if (found)
        result = *found;
      return found != nullptr;
    };
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *owner = argument.getOwner()->getParentOp();
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner);
      if (!loop) {
        if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
          result = 0;
        return true;
      }
      if (argument.getArgNumber() == 0)
        return true;
      unsigned index = argument.getArgNumber() - 1;
      std::vector<int64_t> outer(at.begin(), at.end() - 1);
      if (at.back() == 0)
        return take(loop.getInitArgs()[index], std::move(outer));
      outer.push_back(at.back() - 1);
      return take(loop.getBody()->getTerminator()->getOperand(index),
                  std::move(outer));
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return true;
      if (*trips == 0)
        return take(loop.getInitArgs()[index], at);
      std::vector<int64_t> last = at;
      last.push_back(*trips - 1);
      return take(loop.getBody()->getTerminator()->getOperand(index),
                  std::move(last));
    }
    // A branch is free where both arms are; a sync, where all its lines
    // are. One not known makes it not known.
    auto latest = [&](auto &&values, int64_t from) {
      bool all = true;
      for (mlir::Value source : values) {
        const std::optional<int64_t> *found = this->found(source, at, tasks);
        if (!found) {
          all = false;
        } else if (!*found) {
          result.reset();
          return true;
        } else {
          from = std::max(from, **found);
        }
      }
      if (all)
        result = from;
      return all;
    };
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return true;
      return latest(
          std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                     branch.elseYield().getOperand(index)},
          std::numeric_limits<int64_t>::min());
    }
    if (isFrameChange(def)) {
      if (pulse::hasStart(def))
        result = cyclesAt(def, 0, at);
      return true;
    }
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
        mlir::isa<pulse::DriveBasebandOp>(def)) {
      if (pulse::hasStart(def))
        result = cyclesAt(def, pulse::scheduledDuration(def).value_or(0), at);
      return true;
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def))
      return latest(sync.getLines(), 0);
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::GetCouplingLineOp, pulse::ToneOp>(def))
      result = 0;
    return true;
  }

#endif

  /// Whether an op before `change` takes `line`, inside a loop or branch
  /// or not: `line` is then not the version current at `change`.
  static bool consumedBefore(mlir::Value line, mlir::Operation *change) {
    for (mlir::Operation *user : line.getUsers())
      if (mlir::Operation *top =
              change->getBlock()->findAncestorOpInBlock(*user))
        if (top != change && top->isBeforeInBlock(change))
          return true;
    return false;
  }

  /// Where line version `line` is free once the ops of `block` (before
  /// `before`, if given) that take it are done, through the arms of a
  /// branch that does not give it back; none if not known.
  std::optional<Free> endFrom(mlir::Value line, mlir::Block *block,
                              mlir::Operation *before) {
    for (int steps = 0; steps < 1 << 20; ++steps) {
      mlir::Operation *taker = nullptr, *user = nullptr;
      for (mlir::Operation *candidate : line.getUsers()) {
        mlir::Operation *top = block->findAncestorOpInBlock(*candidate);
        if (!top || top == before ||
            (before && !top->isBeforeInBlock(before)) ||
            mlir::isa<mlir::scf::YieldOp>(top))
          continue;
        taker = top;
        user = candidate;
        break;
      }
      bool round = false;
      if (!taker)
        return lineFree(line, round);
      mlir::Value next;
      for (mlir::Value result : taker->getResults()) {
        mlir::Value back = result;
        while ((back = pulse::linearPredecessor(back)))
          if (back == line ||
              !taker->isAncestor(back.getParentBlock()->getParentOp()))
            break;
        if (back == line) {
          next = result;
          break;
        }
      }
      if (next) {
        line = next;
        continue;
      }
      auto branch = mlir::dyn_cast<mlir::scf::IfOp>(taker);
      if (!branch || taker == user)
        return std::nullopt;
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(branch);
      llvm::SmallVector<Free, 2> ends;
      for (mlir::Region *region :
           {&branch.getThenRegion(), &branch.getElseRegion()}) {
        std::optional<Free> end;
        if (region->empty())
          end = lineFree(line, round);
        else
          end = endFrom(line, &region->front(), nullptr);
        if (!end || !(end = deepened(std::move(*end), loops.size())))
          return std::nullopt;
        ends.push_back(std::move(*end));
      }
      return latestOf(ends, loops);
    }
    return std::nullopt;
  }

#if PULSE_COUPLED
  /// valueAt's and shortAt's found values, by value and round.
  std::map<Key, std::optional<int64_t>> valuesAt, shortValues;
  /// Where shortAt gave up.
  std::set<Key> tooDeep;
  /// termsFor's, closedForm's and resolvedArg's answers; set once the
  /// terms give no answer.
  llvm::DenseMap<mlir::Value, Terms> termsOf;
  llvm::DenseMap<mlir::Operation *, std::optional<std::vector<Terms>>>
      closedForms;
  std::map<std::pair<mlir::Operation *, unsigned>, Terms> resolvedArgs;
  bool symbolicFailed = false;
#endif

  /// lineFree's found values, and those it is finding.
  llvm::DenseMap<mlir::Value, std::pair<std::optional<Free>, bool>> meets;
  llvm::DenseSet<mlir::Value> finding;
  /// opensSegments's answers.
  llvm::DenseMap<mlir::Operation *, bool> openingLoops;
  /// unrolledReady's answers by line version and depth, and the op each
  /// is from.
  llvm::DenseMap<std::pair<void *, size_t>,
                 std::pair<std::optional<Time>, mlir::Operation *>>
      readyOf;
  /// programEnd's answer.
  std::optional<int64_t> end;
  /// ownTone's tracer, and the tones a pulse plays on another line than
  /// their own.
  pulse::AllocationTracer tracer;
  std::optional<llvm::DenseSet<mlir::Operation *>> elsewhere;
  /// longestPeriod's answers; cyclesAt reads rounds past this many from the
  /// two before them.
  llvm::DenseMap<std::tuple<mlir::Operation *, unsigned, unsigned>, int64_t>
      periodsOf;
  static constexpr int64_t kNearRounds = 3;
  /// What reading the lines finds: this placement's own, or one kept for
  /// the run of the pass.
  LineReadings ownReadings;
  LineReadings &lineReadings;
  /// cyclesAt's found values for a tone, by value and round, and the steps
  /// a reading may still take.
  llvm::DenseMap<ReadyKey, std::optional<int64_t>, ReadyKeyInfo> toneAt;
  /// Whether the loop reading under way found a value it cannot read by
  /// loops (the value is read round by round), and the steps it may still
  /// take.
  bool loopFailed = false;
  int64_t loopSteps = 0;
  /// The loops read for a tone, kept for one reading (it can pass changes
  /// not placed yet), and the versions of the tone the reading can meet
  /// (null for a line): the loops take no others.
  LoopReadings toneLoops;
  const llvm::DenseSet<mlir::Value> *loopTone = nullptr;
  /// The versions of a tone a reading can meet, by the version read, and
  /// the shapes of the loops for tones.
  llvm::DenseMap<mlir::Value, std::unique_ptr<llvm::DenseSet<mlir::Value>>>
      toneVersions;
  std::map<mlir::Operation *, LoopShape> toneShapes;
  llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> tripCounts;
  /// The changes this pass has placed so far.
  llvm::DenseSet<mlir::Operation *> placedNow;
  /// The steps one reading of a line may take: a nest whose rounds take
  /// more (about four readings per loop of the nest) is not read, and its
  /// change is made at the drive or readout on its line that plays with it.
  static constexpr int64_t kReadyBudget = 1 << 16;
  /// The stack a reading of a line may take on the thread that compiles,
  /// and on a thread of its own; how much it may take now, where it began,
  /// and whether it ran out.
  static constexpr uintptr_t kReadingStack = 256u << 10;
  static constexpr unsigned kDeepStack = 512u << 20;
  uintptr_t stackBudget = kReadingStack;
  uintptr_t readingFrom = 0;
  bool outOfStack = false;
  /// Marks where a reading begins on the stack.
  void beginReading() {
    readingFrom = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
  }
  /// Whether the reading under way has taken more than stackBudget bytes
  /// of stack (the stack grows down).
  bool deeperThanStack() {
    auto here = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    if (here < readingFrom && readingFrom - here > stackBudget)
      outOfStack = true;
    return outOfStack;
  }
  int64_t budget = 0;

  /// When the segment `opener` opens starts, for `change` in it: where the
  /// wait ends at its lowest length, or where the answer is in. In the
  /// iteration of the loops around both; after the last iteration of a loop
  /// around the opener alone.
  Time segmentStart(mlir::Operation *opener, mlir::Operation *change,
                    size_t depth) const {
    int64_t lowest = mlir::isa<pulse::WaitOp>(opener)
                         ? classical::intAttr(opener, "pulse.min_cycles")
                         : 0;
    Time start = timeOf(opener, lowest);
    llvm::SmallVector<mlir::scf::ForOp, 2> around =
        pulse::enclosingLoops(opener);
    llvm::SmallVector<mlir::scf::ForOp, 2> loops =
        pulse::enclosingLoops(change);
    size_t shared = 0;
    while (shared < around.size() && shared < loops.size() &&
           around[shared] == loops[shared])
      ++shared;
    start.periods.resize(around.size(), 0);
    for (size_t l = shared; l < around.size(); ++l)
      start.base += (std::max<int64_t>(
                         pulse::constantTripCount(around[l]).value_or(1), 1) -
                     1) *
                    start.periods[l];
    start.periods.resize(shared);
    start.periods.resize(depth, 0);
    return start;
  }

  /// Whether `a` is later than `b` (none) in some iteration and not earlier
  /// in any, both with periods for the same loops.
  static bool later(const Time &a, const std::optional<Time> &b) {
    return !b || (notBefore(a, *b) && !notBefore(*b, a));
  }

  /// When the outcomes are usable on the controller of `line` of the
  /// measurements `change` depends on directly, those the branches around
  /// it test and those its value is computed from, and the `readout` whose
  /// outcome is usable last: a change the measurement chooses, in an arm or
  /// by its value, is made once its outcome is, as an op in the arm starts.
  std::optional<Time> measured(mlir::Operation *change, mlir::Value line,
                               size_t depth, mlir::Operation *&readout) {
    if (!remembering) {
      std::optional<Time> latest = walked(change, line, depth, readout);
      // Once the walks have gone over the function's ops a few times,
      // later changes are found from what is kept of each value, which
      // gives the same answers: a phase that a loop written out adds to
      // round by round would else be walked back to its start from the
      // change in every round. A function walked less keeps nothing.
      remembering = steps > kWalkedFirst && steps > 4 * ops;
      return latest;
    }
    return remembered(change, line, depth, readout);
  }

  /// measured by a walk of the values back from the change, which counts
  /// its steps.
  std::optional<Time> walked(mlir::Operation *change, mlir::Value line,
                             size_t depth, mlir::Operation *&readout) {
    std::optional<Time> latest;
    llvm::SmallVector<mlir::Value, 4> work{change->getOperand(1)};
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        work.push_back(branch.getCondition());
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      ++steps;
      mlir::Operation *def = value.getDefiningOp();
      if (!def || !seen.insert(value).second)
        continue;
      if (auto made = pulse::makesMeasurement(def)
                          ? mlir::cast<pulse::MeasurementProducer>(def)
                          : pulse::MeasurementProducer()) {
        // Complete at its window's end: a readout's end, or an
        // acquisition's offset and weights past its probe's start.
        mlir::Operation *anchor = made.getAnchor();
        if (!anchor || !pulse::hasStart(anchor))
          continue;
        int64_t window = mlir::isa<pulse::ReadoutOp>(def)
                             ? pulse::scheduledDuration(def).value_or(0)
                             : made.getWindowEndCycles().value_or(0);
        Time end = timeOf(anchor, window + outcomes.after(anchor, line));
        end.base = outcomes.onLine(line, end.base);
        end.periods.resize(depth, 0);
        if (later(end, latest)) {
          latest = std::move(end);
          readout = def;
        } else if (!notBefore(*latest, end)) {
          // Neither is the later in every iteration: once both are in.
          latest->base = std::max(latest->base, end.base);
          for (size_t l = 0; l < depth; ++l)
            latest->periods[l] = std::max(latest->periods[l], end.periods[l]);
        }
      } else if (def->getNumRegions() == 0 &&
                 !mlir::isa<classical::ClassicalDialect>(def->getDialect())) {
        llvm::append_range(work, def->getOperands());
      }
    }
    return latest;
  }

  /// measured from what is kept of each value.
  std::optional<Time> remembered(mlir::Operation *change, mlir::Value line,
                                 size_t depth, mlir::Operation *&readout) {
    // The outermost branch's condition first and the change's value last,
    // as a walk of the values from a stack of them meets them.
    llvm::SmallVector<unsigned, 4> roots;
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        roots.push_back(readoutsIn(branch.getCondition()));
    std::reverse(roots.begin(), roots.end());
    roots.push_back(readoutsIn(change->getOperand(1)));
    if (llvm::all_of(roots, [](unsigned node) { return node == 0; }))
      return std::nullopt;
    Ends ends{*this, line, depth};
    std::optional<Time> latest;
    for (unsigned node : roots)
      latest = latestOf(latest, ends.latest(node));
    if (latest)
      readout = ends.lastLater(roots);
    return latest;
  }

  /// A pattern no round of `loops` has before either `a` or `b`: from the
  /// later of the two in the first round to the later of them in the last
  /// round of each loop (the others at their first), where that is no
  /// earlier than either in any round; else the later in each part.
  static Time laterOfBoth(const Time &a, const Time &b,
                          llvm::ArrayRef<mlir::scf::ForOp> loops) {
    Time both{std::max(a.base, b.base),
              llvm::SmallVector<int64_t, 2>(a.periods.size(), 0)};
    bool fits = a.periods.size() == loops.size();
    for (size_t l = 0; fits && l < loops.size(); ++l) {
      std::optional<int64_t> trips = pulse::constantTripCount(loops[l]);
      if (!trips) {
        fits = false;
        break;
      }
      if (*trips < 2)
        continue;
      int64_t rounds = *trips - 1;
      int64_t last = std::max(a.base + a.periods[l] * rounds,
                              b.base + b.periods[l] * rounds);
      both.periods[l] =
          std::max<int64_t>((last - both.base + rounds - 1) / rounds, 0);
    }
    if (fits && atOrAfter(both, a, loops) && atOrAfter(both, b, loops))
      return both;
    return *latestOf(a, b);
  }

  /// The later of `a` and `b` in each period; either may be none.
  static std::optional<Time> latestOf(std::optional<Time> a,
                                      const std::optional<Time> &b) {
    if (!a || !b)
      return a ? a : b;
    a->base = std::max(a->base, b->base);
    for (size_t l = 0; l < a->periods.size(); ++l)
      a->periods[l] = std::max(a->periods[l], b->periods[l]);
    return a;
  }

  struct Known {
    std::vector<bool> done;
    std::vector<std::optional<Time>> latest;
  };
  Known &knownFor(mlir::Value line, size_t depth) {
    return knowns[{outcomes.lineClass(line), depth}];
  }

  /// When the outcomes of readout nodes are in, for changes on lines of one
  /// class in `depth` loops. The walk measured makes of the values meets
  /// the readouts in an order; the time it returns is the latest of all of
  /// them (each later one raises it), and the readout it reports is the
  /// last one later than all before it. The latest of each node's is found
  /// once; the last later readout is searched for from the end, and a node
  /// whose latest is not later than all before it is passed over whole.
  /// No node is searched further than a walk of the values goes, and none
  /// twice in one search: the second time a node is met, all of it is
  /// before.
  struct Ends {
    FramePlacement &placement;
    mlir::Value line;
    size_t depth;
    /// The latest of each node's for this class and depth, once known.
    Known &known;

    Ends(FramePlacement &placement, mlir::Value line, size_t depth)
        : placement(placement), line(line), depth(depth),
          known(placement.knownFor(line, depth)) {
      size_t nodes = placement.readoutNodes.size();
      if (known.done.size() < nodes) {
        known.done.resize(nodes);
        known.latest.resize(nodes);
      }
    }

    const std::optional<Time> &latest(unsigned root) {
      if (root == 0 || known.done[root])
        return known.latest[root];
      llvm::SmallVector<unsigned, 8> work{root};
      while (!work.empty()) {
        unsigned node = work.back();
        if (known.done[node]) {
          work.pop_back();
          continue;
        }
        const ReadoutNode &at = placement.readoutNodes[node];
        if (mlir::Operation *def = at.readout) {
          work.pop_back();
          if (pulse::hasStart(def)) {
            Time end = placement.timeOf(
                def, pulse::scheduledDuration(def).value_or(0) +
                         placement.outcomes.after(def, line));
            end.base = placement.outcomes.onLine(line, end.base);
            end.periods.resize(depth, 0);
            known.latest[node] = std::move(end);
          }
          known.done[node] = true;
          continue;
        }
        bool ready = true;
        for (unsigned from : at.from)
          if (!known.done[from]) {
            work.push_back(from);
            ready = false;
          }
        if (!ready)
          continue;
        work.pop_back();
        std::optional<Time> all;
        for (unsigned from : at.from)
          all = latestOf(std::move(all), known.latest[from]);
        known.latest[node] = std::move(all);
        known.done[node] = true;
      }
      return known.latest[root];
    }

    /// The last readout of `roots`, met in order, that is later than all
    /// met before it.
    mlir::Operation *lastLater(llvm::ArrayRef<unsigned> roots) {
      // The search of the nodes a node lists (`roots` for none), from the
      // last: the latest of all met before the first of them, and of all
      // met before each, kept only for a node that lists many (else found
      // again when needed, so a deep search keeps little).
      constexpr unsigned kRoots = ~0u;
      constexpr size_t kFew = 8;
      struct Search {
        unsigned node;
        int next;
        std::optional<Time> before;
        llvm::SmallVector<std::optional<Time>, 0> earlierEnds;
      };
      auto count = [&](unsigned node) -> size_t {
        return node == kRoots ? roots.size()
                              : placement.readoutNodes[node].from.size();
      };
      // The `i`th node `node` lists, as measured meets them.
      auto at = [&](unsigned node, size_t i) -> unsigned {
        if (node == kRoots)
          return roots[i];
        const auto &from = placement.readoutNodes[node].from;
        return from[from.size() - 1 - i];
      };
      llvm::SmallVector<Search, 8> stack;
      auto open = [&](unsigned node, std::optional<Time> before) {
        Search search{
            node, static_cast<int>(count(node)) - 1, std::move(before), {}};
        if (count(node) > kFew) {
          std::optional<Time> all = search.before;
          for (size_t i = 0; i < count(node); ++i) {
            search.earlierEnds.push_back(all);
            all = latestOf(std::move(all), latest(at(node, i)));
          }
        }
        stack.push_back(std::move(search));
      };
      open(kRoots, std::nullopt);
      while (!stack.empty()) {
        Search &search = stack.back();
        if (search.next < 0) {
          stack.pop_back();
          continue;
        }
        size_t i = static_cast<size_t>(search.next--);
        unsigned node = at(search.node, i);
        const std::optional<Time> &end = latest(node);
        if (!end)
          continue;
        std::optional<Time> before;
        if (!search.earlierEnds.empty()) {
          before = search.earlierEnds[i];
        } else {
          before = search.before;
          for (size_t j = 0; j < i; ++j)
            before = latestOf(std::move(before), latest(at(search.node, j)));
        }
        if (!later(*end, before))
          continue;
        if (mlir::Operation *def = placement.readoutNodes[node].readout)
          return def;
        open(node, std::move(before));
      }
      return nullptr;
    }
  };

  /// The readouts `value` is computed from, through ops without regions
  /// outside the classical dialect, as a node of readoutNodes: 0 for none,
  /// a readout's own, a value's single operand's that leads to readouts,
  /// else one that lists its operands' that do, in order. Read last listed
  /// first, these nodes meet the readouts in the order a walk of the values
  /// from a stack would (a readout met again changes nothing). Each value's
  /// is found once: a phase that a loop written out adds to round by round
  /// would else be followed back to its start from the change in every
  /// round.
  unsigned readoutsIn(mlir::Value root) {
    // A value's own node, if it has one before its operands are looked at:
    // none (0) for no op, one with regions or a classical one; a readout's.
    auto own = [&](mlir::Operation *def) -> std::optional<unsigned> {
      if (!def || def->getNumRegions() != 0 ||
          mlir::isa<classical::ClassicalDialect>(def->getDialect()))
        return 0u;
      if (mlir::isa<pulse::ReadoutOp>(def)) {
        readoutNodes.push_back({def, {}});
        return static_cast<unsigned>(readoutNodes.size() - 1);
      }
      return std::nullopt;
    };
    if (auto found = readouts.find(root); found != readouts.end())
      return found->second;
    mlir::Operation *rootDef = root.getDefiningOp();
    if (std::optional<unsigned> node = own(rootDef)) {
      readouts.try_emplace(root, *node);
      return *node;
    }
    // Each value is looked up once from each of its users: a value met
    // first is entered as it is met, and its node set once its operands'
    // are known (the values form no cycle).
    struct Visit {
      mlir::Value value;
      mlir::Operation *def;
      unsigned next;
      llvm::SmallVector<unsigned, 2> from;
    };
    llvm::SmallVector<Visit, 8> stack;
    readouts.try_emplace(root, 0);
    stack.push_back({root, rootDef, 0, {}});
    unsigned result = 0;
    while (!stack.empty()) {
      Visit &visit = stack.back();
      if (visit.next < visit.def->getNumOperands()) {
        mlir::Value operand = visit.def->getOperand(visit.next++);
        auto [it, met] = readouts.try_emplace(operand, 0);
        if (!met) {
          if (it->second)
            visit.from.push_back(it->second);
          continue;
        }
        mlir::Operation *def = operand.getDefiningOp();
        if (std::optional<unsigned> node = own(def)) {
          it->second = *node;
          if (*node)
            visit.from.push_back(*node);
          continue;
        }
        stack.push_back({operand, def, 0, {}});
        continue;
      }
      unsigned node = 0;
      if (!visit.from.empty() && llvm::all_equal(visit.from)) {
        node = visit.from.front();
      } else if (!visit.from.empty()) {
        node = readoutNodes.size();
        readoutNodes.push_back({nullptr, std::move(visit.from)});
      }
      readouts[visit.value] = node;
      stack.pop_back();
      if (stack.empty())
        result = node;
      else if (node)
        stack.back().from.push_back(node);
    }
    return result;
  }

  Time timeOf(mlir::Operation *op, int64_t offset) const {
    Time time{*pulse::startCycles(op) + offset, {}};
    llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
    time.periods.assign(periods.begin(), periods.end());
    return time;
  }

  /// The start of the first iteration of `loop`, at the first of each loop
  /// around it, and the period of every scheduled op in it (`loop`'s at its
  /// depth); none for a loop without one.
  std::optional<Time> firstIteration(mlir::scf::ForOp loop) {
    auto [it, inserted] = firsts.try_emplace(loop);
    if (!inserted)
      return it->second;
    size_t level = pulse::enclosingLoops(loop).size();
    std::optional<Time> first;
    loop.getBody()->walk([&](mlir::Operation *op) {
      if (isFrameChange(op) || !pulse::hasStart(op))
        return;
      Time time = timeOf(op, 0);
      if (time.periods.size() <= level)
        return;
      if (!first || time.base < first->base)
        first = time;
    });
    it->second = first;
    return first;
  }

  /// The op `freeAt(tone)` times: the drive, readout, loop or branch before
  /// the frame changes `tone` follows and the loops it passes through, or
  /// none for the function's tone. For a line, the op that made the version.
  /// Each value's is found once, as nextPulse's.
  mlir::Operation *sourceOf(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 4> path;
    mlir::Operation *source = nullptr;
    while (true) {
      if (auto found = sources.find(tone); found != sources.end()) {
        source = found->second;
        break;
      }
      path.push_back(tone);
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          break;
        tone = loop.getInitArgs()[argument.getArgNumber() - 1];
        continue;
      }
      mlir::Operation *def = tone.getDefiningOp();
      if (!isFrameChange(def)) {
        source = def;
        break;
      }
      tone = def->getOperand(0);
    }
    for (mlir::Value value : path)
      sources[value] = source;
    return source;
  }

  /// When `tone` is free, as a pattern over the loops around its block; for
  /// a line, when the ops before it on the line end.
  /// Each value's is found once: changes are placed in program order and a
  /// tone is free at what comes before it, so it does not change after.
  /// Else each change after a run of branches would look through them all.
  /// The values findFree reads are found first, from a stack: a run of
  /// branches as long as the program is no deeper than one.
  std::optional<Time> freeAt(mlir::Value tone) {
    if (auto found = free.find(tone); found != free.end())
      return found->second;
    llvm::SmallVector<mlir::Value, 8> work{tone};
    llvm::SmallVector<mlir::Value, 2> reads;
    while (!work.empty()) {
      mlir::Value value = work.back();
      if (free.contains(value)) {
        work.pop_back();
        continue;
      }
      reads.clear();
      readsOf(value, reads);
      bool ready = true;
      for (mlir::Value read : reads)
        if (!free.contains(read)) {
          work.push_back(read);
          ready = false;
        }
      if (!ready)
        continue;
      work.pop_back();
      std::optional<Time> time = findFree(value);
      free.try_emplace(value, std::move(time));
    }
    return free.find(tone)->second;
  }

  /// Where the last round of `loop` (of `trips`) makes the last change of
  /// the tone it carries as iteration arg `index` and only changes, at the
  /// `depth` loops around the loop; none if it makes none or that is not
  /// known.
  std::optional<Time> changedIn(mlir::scf::ForOp loop, unsigned index,
                                int64_t trips, size_t depth) {
    mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
    if (trips == 0 || yielded == loop.getRegionIterArg(index))
      return std::nullopt;
    std::optional<Time> last = freeAt(yielded);
    if (!last || last->periods.size() != depth + 1)
      return std::nullopt;
    last->base += (trips - 1) * last->periods.back();
    last->periods.pop_back();
    return last;
  }

  /// Whether `value` is what a round of a kept loop is given: a value the
  /// loop carries from one round to the next, which its rounds change.
  static bool roundsOwn(mlir::Value value) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!argument || argument.getArgNumber() == 0)
      return false;
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    return loop && !passesThrough(loop, argument.getArgNumber() - 1);
  }

  /// The tone the pulse `def` plays, where a change of it in a kept loop
  /// can be later than the pulse: the change is in a loop with the pulse,
  /// or the tone comes out of a loop or branch; for a tone a loop's rounds
  /// carry, the tone its first round is given. Else null.
  static mlir::Value keptBefore(mlir::Operation *def) {
    mlir::Value pulseTone = toneOf(def);
    if (mlir::isa_and_nonnull<mlir::BlockArgument>(pulseTone)) {
      // Through the first rounds of the loops around it.
      for (int hops = 0; hops < 64; ++hops) {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(pulseTone);
        if (!argument)
          return pulseTone;
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          return {};
        pulseTone = loop.getInitArgs()[argument.getArgNumber() - 1];
      }
      return {};
    }
    mlir::Operation *from = pulseTone ? pulseTone.getDefiningOp() : nullptr;
    if (!from)
      return {};
    if (mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(from) ||
        (isFrameChange(from) && def->getParentOfType<mlir::scf::ForOp>()))
      return pulseTone;
    return {};
  }

  /// The values findFree(`tone`) asks freeAt for.
  static void readsOf(mlir::Value tone,
                      llvm::SmallVectorImpl<mlir::Value> &reads) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop || argument.getArgNumber() == 0)
        return;
      unsigned index = argument.getArgNumber() - 1;
      if (passesThrough(loop, index) || pulse::constantTripCount(loop) == 1)
        reads.push_back(loop.getInitArgs()[index]);
      return;
    }
    mlir::Operation *def = tone.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      if (pulse::constantTripCount(loop).value_or(0) == 0 ||
          passesThrough(loop, index)) {
        reads.push_back(loop.getInitArgs()[index]);
        if (pulse::constantTripCount(loop).value_or(0) &&
            loop.getBody()->getTerminator()->getOperand(index) !=
                loop.getRegionIterArg(index))
          reads.push_back(loop.getBody()->getTerminator()->getOperand(index));
      } else
        reads.push_back(loop.getBody()->getTerminator()->getOperand(index));
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return;
      reads.push_back(branch.thenYield().getOperand(index));
      reads.push_back(branch.elseYield().getOperand(index));
    } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      llvm::append_range(reads, sync.getLines());
    } else if (mlir::isa<simulation::ExpectationOp>(def)) {
      // A statement gives each line back as it came in.
      reads.push_back(def->getOperand(index));
    } else if (isPulse(def) && mlir::isa<pulse::ToneType>(tone.getType())) {
      // A tone after a pulse: also where it was free before the pulse,
      // where a kept loop's change can be later than the pulse.
      if (mlir::Value pulseTone = keptBefore(def))
        reads.push_back(pulseTone);
    }
  }

  std::optional<Time> findFree(mlir::Value tone) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop) {
        if (mlir::isa_and_nonnull<mlir::func::FuncOp>(
                argument.getOwner()->getParentOp()))
          return Time{};
        return std::nullopt;
      }
      if (argument.getArgNumber() == 0)
        return std::nullopt;
      unsigned index = argument.getArgNumber() - 1;
      // A loop of one round is given the tone as it came in.
      if (!passesThrough(loop, index) && pulse::constantTripCount(loop) != 1)
        return std::nullopt;
      std::optional<Time> outside = freeAt(loop.getInitArgs()[index]);
      if (outside)
        outside->periods.resize(pulse::enclosingLoops(loop).size() + 1, 0);
      return outside;
    }
    mlir::Operation *def = tone.getDefiningOp();
#if PULSE_COUPLED
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(def))) {
#else
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def)) {
#endif
      if (!pulse::hasStart(def))
        return std::nullopt;
      Time end = timeOf(def, pulse::scheduledDuration(def).value_or(0));
      // A change kept past the pulse it was played with is the tone's last:
      // the tone is free no earlier than that, where the tone was free
      // before the pulse is known.
      if (mlir::isa<pulse::ToneType>(tone.getType()))
        if (mlir::Value pulseTone = keptBefore(def)) {
          llvm::SmallVector<mlir::scf::ForOp> loops =
              pulse::enclosingLoops(def);
          if (end.periods.size() != loops.size())
            return end;
          if (std::optional<Time> change = free.lookup(pulseTone)) {
            change->periods.resize(end.periods.size(), 0);
            if (!atOrAfter(end, *change, loops))
              return *latestOf(end, change);
          }
        }
      return end;
    }
    if (isFrameChange(def)) {
      if (!pulse::hasStart(def))
        return std::nullopt;
      return timeOf(def, 0);
    }
    unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
    size_t depth = pulse::enclosingLoops(def).size();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      std::optional<Time> time;
      if (trips == 0 || passesThrough(loop, index)) {
        time = freeAt(loop.getInitArgs()[index]);
        // Free once the last round's changes of it are made.
        if (std::optional<Time> last = changedIn(loop, index, trips, depth);
            time && last) {
          time->periods.resize(depth, 0);
          if (!notBefore(*time, *last))
            time = notBefore(*last, *time) ? last : latestOf(time, last);
        }
      } else {
        time = freeAt(loop.getBody()->getTerminator()->getOperand(index));
        if (time && time->periods.size() == depth + 1) {
          time->base += (trips - 1) * time->periods.back();
          time->periods.pop_back();
        } else {
          time.reset();
        }
      }
      if (time)
        time->periods.resize(depth, 0);
      return time;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<Time> then = freeAt(branch.thenYield().getOperand(index));
      std::optional<Time> otherwise =
          freeAt(branch.elseYield().getOperand(index));
      // One arm plays and the other hands on what a kept loop's round was
      // given: that was free before the round began, so the value is free
      // where the arm that plays ends, as it is with the loop written out.
      mlir::Value thenValue = branch.thenYield().getOperand(index);
      mlir::Value elseValue = branch.elseYield().getOperand(index);
      auto plays = [&](mlir::Value value) {
        mlir::Operation *source = sourceOf(value);
        return source && branch->isAncestor(source);
      };
      if (then && !otherwise && roundsOwn(elseValue) && plays(thenValue))
        otherwise = then;
      else if (otherwise && !then && roundsOwn(thenValue) && plays(elseValue))
        then = otherwise;
      if (!then || !otherwise)
        return std::nullopt;
      then->periods.resize(depth, 0);
      otherwise->periods.resize(depth, 0);
      if (then->periods != otherwise->periods)
        return std::nullopt;
      then->base = std::max(then->base, otherwise->base);
      return then;
    }
    // A sync's lines are all free where the latest of them is, each on its
    // own timeline: the sync is at the latest of its lines as scheduled,
    // and each line reaches it its own delay later.
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<Time> latest;
      for (mlir::Value line : sync.getLines()) {
        std::optional<Time> time = freeAt(line);
        if (!time)
          return std::nullopt;
        time->periods.resize(depth, 0);
        time->base -= outcomes.delayOf(line);
        if (latest && latest->periods != time->periods)
          return std::nullopt;
        if (!latest || time->base > latest->base)
          latest = std::move(time);
      }
      if (latest)
        latest->base += outcomes.delayOf(tone);
      return latest;
    }
    // A line is free from the start of its own timeline, its delay late; a
    // tone from the start of the program.
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
#if PULSE_COUPLED
                  pulse::ToneOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(def)))
#else
                  pulse::ToneOp>(def))
#endif
      return Time{isLine(tone) ? outcomes.delayOf(tone) : 0, {}};
    // A statement gives each line back free where it came in.
    if (mlir::isa<simulation::ExpectationOp>(def))
      return freeAt(def->getOperand(index));
    return std::nullopt;
  }

  /// The start of the first drive or readout that plays with the change
  /// whose result is `tone`, in iteration 0 of the loops inside `depth`:
  /// through frame changes and, with `intoLoops`, into the loops the tone
  /// is passed to.
  std::optional<Time> nextPulse(mlir::Value tone, size_t depth,
                                bool intoLoops = true) {
    mlir::Operation *first = firstPulse(tone, intoLoops);
    if (!first)
      return std::nullopt;
    Time time = timeOf(first, 0);
    time.periods.resize(depth, 0);
    return time;
  }

  /// Where no drive or readout after `change` in its round plays with it:
  /// the first that does, the next round's (a round later) or the first
  /// after the loops it leaves (in every round of those).
  std::optional<Time> pulseAfter(mlir::Operation *change, size_t depth) {
    mlir::Value tone = change->getResult(0);
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    // A pulse in loops the change is not in: at their first rounds.
    auto inRounds = [&](mlir::Operation *first, Time time) {
      llvm::SmallVector<mlir::scf::ForOp> around = pulse::enclosingLoops(first);
      size_t shared = 0;
      while (shared < loops.size() && shared < around.size() &&
             around[shared] == loops[shared])
        ++shared;
      time.periods.resize(std::min(shared, depth));
      time.periods.resize(depth, 0);
      return time;
    };
    for (int hops = 0; tone && hops < 16; ++hops) {
      if (mlir::Operation *first = firstPulse(tone, true))
        return inRounds(first, timeOf(first, 0));
      // The end of the tone's changes, and where it is yielded.
      while (tone.hasOneUse() && isFrameChange(*tone.getUsers().begin()))
        tone = tone.getUsers().begin()->getResult(0);
      if (!tone.hasOneUse())
        return std::nullopt;
      mlir::OpOperand &use = *tone.getUses().begin();
      auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(use.getOwner());
      if (!yield)
        return std::nullopt;
      mlir::Operation *parent = yield->getParentOp();
      unsigned index = use.getOperandNumber();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
        // Where the next round plays it before its changes: that pulse, a
        // round later.
        if (mlir::Operation *first =
                firstPulse(loop.getRegionIterArg(index), true)) {
          size_t level = pulse::enclosingLoops(loop).size();
          Time time = timeOf(first, 0);
          if (time.periods.size() > level)
            time.base += time.periods[level];
          return inRounds(first, std::move(time));
        }
      } else if (!mlir::isa<mlir::scf::IfOp>(parent)) {
        return std::nullopt;
      }
      tone = parent->getResult(index);
    }
    return std::nullopt;
  }

  /// The drive or readout nextPulse(`tone`) times, or null. Each value's is
  /// found once: a tone changed many times that no pulse plays with would
  /// else be followed to its end from every change on it.
  mlir::Operation *firstPulse(mlir::Value tone, bool intoLoops) {
    return firstOnward(
        tone, pulses[intoLoops],
        [](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isPulse(user) && toneOf(user) == use.get() &&
                 pulse::hasStart(user);
        },
        [intoLoops](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isFrameChange(user) ? user->getResult(0)
                 : intoLoops         ? enteredAs(use)
                                     : mlir::Value();
        });
  }

  mlir::IntegerType i64;
  mlir::MLIRContext *context;
  const Names &names;
  Outcomes &outcomes;
  llvm::DenseMap<mlir::Operation *, std::optional<Time>> firsts;
  llvm::DenseMap<mlir::Value, std::optional<Time>> free;
  llvm::DenseMap<mlir::Value, mlir::Operation *> sources;
  llvm::DenseMap<mlir::Value, mlir::Operation *> pulses[2];
  /// readoutsIn's node by value, and the nodes: a readout, or the nodes it
  /// lists. The first node is the empty one.
  struct ReadoutNode {
    mlir::Operation *readout;
    llvm::SmallVector<unsigned, 2> from;
  };
  llvm::DenseMap<mlir::Value, unsigned> readouts;
  llvm::SmallVector<ReadoutNode> readoutNodes{ReadoutNode{nullptr, {}}};
  /// Whether measured finds changes from what is kept of each value; the
  /// values its walks went through; the function's ops met so far (see
  /// met), which changes are placed in the order of.
  static constexpr size_t kWalkedFirst = 1024;
  bool remembering = false;
  size_t steps = 0;
  size_t ops = 0;
  /// Ends' latest by node, for each line class and depth.
  std::map<std::pair<std::array<int64_t, 4>, size_t>, Known> knowns;
};

/// The tone values a drive or readout plays with, later on some path: the
/// tones pulses play on, and what they continue through frame changes,
/// loops and branches.
llvm::DenseSet<mlir::Value> liveTones(mlir::func::FuncOp function) {
  llvm::DenseSet<mlir::Value> live;
  llvm::SmallVector<mlir::Value> work;
  auto keep = [&](mlir::Value value) {
    if (value && live.insert(value).second)
      work.push_back(value);
  };
  function.walk([&](mlir::Operation *op) {
    if (isFrameChange(op))
      return;
    if (isPulse(op)) {
      keep(toneOf(op));
      return;
    }
    // A tone that leaves the function or reaches an op this does not know
    // is kept as it is.
    if (mlir::isa<mlir::scf::YieldOp, mlir::scf::ForOp>(op))
      return;
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::ToneType>(operand.getType()))
        keep(operand);
  });
  while (!work.empty()) {
    mlir::Value value = work.pop_back_val();
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (loop && argument.getArgNumber() > 0) {
        unsigned index = argument.getArgNumber() - 1;
        keep(loop.getInitArgs()[index]);
        keep(loop.getBody()->getTerminator()->getOperand(index));
      }
      continue;
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (isFrameChange(def)) {
      keep(def->getOperand(0));
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      keep(loop.getBody()->getTerminator()->getOperand(index));
      keep(loop.getInitArgs()[index]);
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      keep(branch.thenYield().getOperand(index));
      if (!branch.getElseRegion().empty())
        keep(branch.elseYield().getOperand(index));
    }
  }
  return live;
}

/// Whether `user` runs after `before` on the same path: after the op
/// holding `before` in a block around both.
bool follows(mlir::Operation *before, mlir::Operation *user) {
  for (mlir::Operation *op = user; op; op = op->getParentOp()) {
    mlir::Block *block = op->getBlock();
    if (!block)
      return false;
    if (mlir::Operation *ancestor = block->findAncestorOpInBlock(*before))
      return ancestor != op && ancestor->isBeforeInBlock(op);
  }
  return false;
}

/// The frame changes of a function that some path does not play with, and
/// where the export gives them (see the top of this file).
class PendingChanges {
public:
  PendingChanges(mlir::func::FuncOp function, const Names &names,
                 int64_t &nextId, LinesAtChanges *segments)
      : live(liveTones(function)), names(names), nextId(nextId),
        segments(segments) {}

  llvm::DenseSet<mlir::Value> live;
  /// The changes that are frame updates where they are made.
  llvm::SetVector<mlir::Operation *> inPlace;
  /// The id of each listed change, and the lists of each loop and branch:
  /// (op, attribute) -> ids in program order.
  llvm::MapVector<mlir::Operation *, int64_t> ids;
  llvm::MapVector<std::pair<mlir::Operation *, mlir::StringAttr>,
                  llvm::SmallVector<int64_t>>
      lists;

  void unconsumed(mlir::Operation *change) {
    if (!live.contains(change->getResult(0)))
      inPlace.insert(change);
  }

  /// A loop's tones that its last iteration leaves to nothing that plays.
  void exits(mlir::scf::ForOp loop) {
    for (unsigned j = 0; j < loop.getNumResults(); ++j) {
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(j);
      if (mlir::isa<pulse::ToneType>(yielded.getType()) &&
          !live.contains(loop.getResult(j)) && live.contains(yielded))
        list(loop, names.exitUpdates, yielded);
    }
  }

  /// The tones from before a branch that an arm leaves to nothing that
  /// plays, while the other arm plays them.
  void arms(mlir::scf::IfOp branch) {
    llvm::SetVector<mlir::Value> outside;
    branch->walk([&](mlir::Operation *op) {
      for (mlir::Value operand : op->getOperands())
        if (mlir::isa<pulse::ToneType>(operand.getType()) &&
            !branch->isAncestor(operand.getParentRegion()->getParentOp()))
          outside.insert(operand);
    });
    for (mlir::Value tone : outside) {
      if (!live.contains(tone) || playsAfter(tone, branch))
        continue;
      if (!playsIn(branch.getThenRegion(), tone))
        list(branch, names.thenUpdates, tone);
      if (!playsIn(branch.getElseRegion(), tone))
        list(branch, names.elseUpdates, tone);
    }
  }

private:
  const Names &names;
  int64_t &nextId;
  /// The segments of the function, when its module can have any.
  LinesAtChanges *segments;

  /// Whether `user` of `tone` plays with it, or passes it on to what does.
  bool plays(mlir::Operation *user, mlir::Value tone) const {
    if (isPulse(user))
      return toneOf(user) == tone;
    if (isFrameChange(user))
      return live.contains(user->getResult(0));
    if (mlir::isa<mlir::scf::YieldOp, mlir::scf::ForOp>(user)) {
      mlir::Operation *parent =
          mlir::isa<mlir::scf::YieldOp>(user) ? user->getParentOp() : user;
      for (mlir::OpOperand &use : user->getOpOperands()) {
        if (use.get() != tone)
          continue;
        unsigned j = use.getOperandNumber();
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          if (user == parent) {
            if (j < 3)
              continue;
            j -= 3;
          }
          if (live.contains(loop.getResult(j)) ||
              live.contains(loop.getRegionIterArg(j)))
            return true;
        } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
          if (live.contains(parent->getResult(j)))
            return true;
        } else {
          return true;
        }
      }
      return false;
    }
    return true;
  }

  bool playsIn(mlir::Region &region, mlir::Value tone) const {
    return llvm::any_of(tone.getUsers(), [&](mlir::Operation *user) {
      return region.isAncestor(user->getParentRegion()) && plays(user, tone);
    });
  }

  bool playsAfter(mlir::Value tone, mlir::Operation *branch) const {
    return llvm::any_of(tone.getUsers(), [&](mlir::Operation *user) {
      return !branch->isAncestor(user) && follows(branch, user) &&
             plays(user, tone);
    });
  }

  /// The changes pending on `tone`, in program order: since the latest
  /// pulse on it, through loops whose iterations play it (each loop's
  /// last). False where the path is not one: through a branch, or a loop
  /// that does not play the tone or runs a number of times not known.
  static bool tail(mlir::Value tone,
                   llvm::SmallVectorImpl<mlir::Operation *> &out) {
    // The changes back to the latest pulse, latest first: however many
    // they are and however many loops they pass, without a call for each.
    llvm::SmallVector<mlir::Operation *> back;
    for (mlir::Value value = tone;;) {
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        if (!mlir::isa_and_nonnull<mlir::func::FuncOp>(
                argument.getOwner()->getParentOp()))
          return false;
        break;
      }
      mlir::Operation *def = value.getDefiningOp();
      if (isPulse(def) ||
          mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                    pulse::ToneOp>(def))
        break;
      if (isFrameChange(def)) {
        back.push_back(def);
        value = def->getOperand(0);
        continue;
      }
      auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def);
      if (!loop)
        return false;
      unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return false;
      if (*trips == 0) {
        value = loop.getInitArgs()[j];
        continue;
      }
      if (passesThrough(loop, j))
        return false;
      value = loop.getBody()->getTerminator()->getOperand(j);
    }
    out.append(back.rbegin(), back.rend());
    return true;
  }

  /// Every change on the paths to `tone` since the pulses before it.
  void fallback(mlir::Value tone) {
    llvm::SmallVector<mlir::Value> work{tone};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!value || !seen.insert(value).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (loop && argument.getArgNumber() > 0) {
          unsigned j = argument.getArgNumber() - 1;
          work.push_back(loop.getInitArgs()[j]);
          work.push_back(loop.getBody()->getTerminator()->getOperand(j));
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (isFrameChange(def)) {
        inPlace.insert(def);
        work.push_back(def->getOperand(0));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        work.push_back(loop.getInitArgs()[j]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(j));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        work.push_back(branch.thenYield().getOperand(j));
        if (!branch.getElseRegion().empty())
          work.push_back(branch.elseYield().getOperand(j));
      }
    }
  }

  void list(mlir::Operation *site, mlir::StringAttr name, mlir::Value tone) {
    llvm::SmallVector<mlir::Operation *> changes;
    if (!tail(tone, changes)) {
      fallback(tone);
      return;
    }
    if (changes.empty())
      return;
    // A change made in one segment is not listed with an arm in another:
    // the update would be at a cycle before the segment it is listed in
    // starts, under a condition known only there. It is made where it is
    // written, whichever way the program goes after it: an update of its
    // own there, or, in a loop the branch is not in, the loop's after its
    // last round, as a change the loop carries out to nothing.
    for (mlir::Operation *change : changes) {
      mlir::Operation *listing = site;
      mlir::StringAttr under = name;
      if (segments && segments->crosses(change, site)) {
        listing = nullptr;
        for (mlir::scf::ForOp around : pulse::enclosingLoops(change))
          if (!around->isAncestor(site)) {
            listing = around;
            under = names.exitUpdates;
            break;
          }
        if (!listing) {
          inPlace.insert(change);
          continue;
        }
      }
      auto [it, inserted] = ids.try_emplace(change, nextId);
      if (inserted)
        ++nextId;
      llvm::SmallVector<int64_t> &into = lists[{listing, under}];
      if (listing == site || !llvm::is_contained(into, it->second))
        into.push_back(it->second);
    }
  }
};

/// `op`'s start at the rounds of the loops around it: `rounds[l]` for the
/// first `rounds.size()` of them, `inner` (0 first, -1 last) for the rest.
/// None if not placed or a round count is not known.
std::optional<int64_t> startAt(mlir::Operation *op,
                               llvm::ArrayRef<int64_t> rounds, int inner) {
  std::optional<int64_t> start = pulse::startCycles(op);
  if (!start)
    return std::nullopt;
  llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
  llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(op);
  size_t levels = std::min(periods.size(), loops.size());
  llvm::SmallVector<int64_t, 4> at;
  for (size_t l = 0; l < levels; ++l) {
    if (l < rounds.size()) {
      at.push_back(rounds[l]);
    } else if (inner == 0) {
      at.push_back(0);
    } else {
      std::optional<int64_t> trips = pulse::constantTripCount(loops[l]);
      if (!trips)
        return std::nullopt;
      at.push_back(std::max<int64_t>(*trips - 1, 0));
    }
  }
  int64_t cycles = *start;
  // A first round of its innermost loop placed apart (kFirstStart) starts
  // where that says, the other loops' rounds added.
  auto first = op->getAttrOfType<mlir::IntegerAttr>(kFirstStart);
  bool apart = first && levels && at.back() == 0;
  if (apart)
    cycles = first.getInt();
  for (size_t l = 0; l < levels; ++l)
    if (!(apart && l + 1 == levels))
      cycles += at[l] * periods[l];
  return cycles;
}

/// `tail`'s pattern one round of the loop at `level` later, its loops
/// inside at their last rounds, in `dims` loops (those inside `level` at 0).
Time roundBefore(mlir::Operation *tail, size_t level, size_t dims) {
  llvm::ArrayRef<int64_t> pt = pulse::periodCycles(tail);
  Time before{*pulse::startCycles(tail) - pt[level], {}};
  llvm::SmallVector<mlir::scf::ForOp> inside = pulse::enclosingLoops(tail);
  for (size_t l = level + 1; l < pt.size(); ++l)
    before.base += std::max<int64_t>(
                       pulse::constantTripCount(inside[l]).value_or(1) - 1, 0) *
                   pt[l];
  before.periods.assign(pt.begin(), pt.begin() + level + 1);
  before.periods.resize(dims, 0);
  return before;
}

/// How far `tail` in the round before can be after `head` in a round of
/// the loop at `level`, the loops around it (of `counts` rounds) at the same
/// rounds and `head`'s loops inside at their first, `tail`'s at their last:
/// each loop's rounds at whichever end makes the difference largest. None
/// where either is placed apart in a first round, or not placed.
std::optional<int64_t> mostBehind(mlir::Operation *head, mlir::Operation *tail,
                                  size_t level, llvm::ArrayRef<int64_t> counts,
                                  int64_t trips) {
  if (head->hasAttr(kFirstStart) || tail->hasAttr(kFirstStart))
    return std::nullopt;
  std::optional<int64_t> h = pulse::startCycles(head),
                         t = pulse::startCycles(tail);
  llvm::ArrayRef<int64_t> ph = pulse::periodCycles(head),
                          pt = pulse::periodCycles(tail);
  if (!h || !t || ph.size() <= level || pt.size() <= level)
    return std::nullopt;
  int64_t most = *t - *h - pt[level];
  // The tail's loops inside, at their last rounds.
  if (pt.size() > level + 1) {
    llvm::SmallVector<mlir::scf::ForOp> inside = pulse::enclosingLoops(tail);
    if (inside.size() < pt.size())
      return std::nullopt;
    for (size_t l = level + 1; l < pt.size(); ++l) {
      std::optional<int64_t> rounds = pulse::constantTripCount(inside[l]);
      if (!rounds)
        return std::nullopt;
      most += std::max<int64_t>(*rounds - 1, 0) * pt[l];
    }
  }
  for (size_t l = 0; l < level; ++l)
    most += std::max<int64_t>(pt[l] - ph[l], 0) * (counts[l] - 1);
  int64_t by = pt[level] - ph[level];
  most += by * (by >= 0 ? trips - 1 : 1);
  return most;
}

/// Raises `change` to `floor` (the later of the two in each part of the
/// pattern), then each change of its tone after it in program order, through
/// the branches and loops the tone passes, to no earlier than the one
/// before it.
void raiseFrom(
    mlir::Operation *change, Time floor,
    llvm::MapVector<mlir::Operation *, Time> *undo = nullptr,
    llvm::DenseMap<mlir::Operation *, llvm::SmallPtrSet<mlir::Operation *, 2>>
        *origins = nullptr) {
  llvm::SmallVector<std::pair<mlir::Operation *, Time>, 8> work{
      {change, std::move(floor)}};
  while (!work.empty()) {
    auto [op, least] = work.pop_back_val();
    std::optional<int64_t> start = pulse::startCycles(op);
    if (!start || op->hasAttr(kFirstStart))
      continue;
    Time time{*start, llvm::SmallVector<int64_t, 2>(pulse::periodCycles(op))};
    least.periods.resize(time.periods.size(), 0);
    if (notBefore(time, least))
      continue;
    if (undo)
      undo->insert({op, time});
    if (origins)
      (*origins)[op].insert(change);
    time.base = std::max(time.base, least.base);
    for (auto [have, need] : llvm::zip_equal(time.periods, least.periods))
      have = std::max(have, need);
    pulse::setTiming(op, time.base, 0, time.periods);
    // The next changes of its tone in its block, and in the arms and
    // loops it reaches there; where its block yields it, those after the
    // loop (from its last round) or the branch.
    mlir::Value tone = op->getResult(0);
    for (unsigned hops = 0; tone && hops < 64; ++hops) {
      llvm::SmallVector<mlir::Operation *, 2> next;
      firstChanges(tone, next);
      for (mlir::Operation *after : next) {
        size_t depth = pulse::periodCycles(after).size();
        Time at = time;
        at.periods.resize(depth, 0);
        work.push_back({after, std::move(at)});
      }
      mlir::Value out;
      for (mlir::OpOperand &use : tone.getUses()) {
        // A pulse that plays the tone: on after it (a change after the
        // pulse is still after this one).
        if (mlir::Operation *user = use.getOwner();
            isPulse(user) && toneOf(user) == tone) {
          out = user->getResult(1);
          break;
        }
        // A loop that only hands the tone on: on after it.
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
            loop && use.getOperandNumber() >= loop.getNumControlOperands()) {
          unsigned index =
              use.getOperandNumber() - loop.getNumControlOperands();
          mlir::Value arg = loop.getRegionIterArg(index);
          if (arg.hasOneUse() &&
              loop.getBody()->getTerminator()->getOperand(index) == arg) {
            out = loop.getResult(index);
            break;
          }
          continue;
        }
        mlir::Operation *parent = use.getOwner()->getParentOp();
        if (!mlir::isa<mlir::scf::YieldOp>(use.getOwner()))
          continue;
        size_t level = pulse::enclosingLoops(use.getOwner()).size();
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          std::optional<int64_t> trips = pulse::constantTripCount(loop);
          if (!trips || *trips < 1)
            break;
          if (time.periods.size() >= level && level > 0)
            time.base += (*trips - 1) * time.periods[level - 1];
          time.periods.resize(level ? level - 1 : 0, 0);
        } else if (!mlir::isa<mlir::scf::IfOp>(parent)) {
          break;
        }
        out = parent->getResult(use.getOperandNumber());
        break;
      }
      tone = out;
    }
  }
}

/// Whether the tone `head` makes reaches `tail` in the same round of
/// `loop`: raising `head` then raises `tail` with it.
bool reaches(mlir::Operation *head, mlir::Operation *tail,
             mlir::scf::ForOp loop) {
  if (head == tail)
    return true;
  llvm::SmallVector<mlir::Value, 8> work{head->getResult(0)};
  llvm::DenseSet<mlir::Value> seen;
  for (int steps = 0; !work.empty() && steps < 4096; ++steps) {
    mlir::Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (user == tail)
        return true;
      if (!loop->isAncestor(user) || user == loop.getBody()->getTerminator())
        continue;
      if (mlir::isa<mlir::scf::YieldOp>(user)) {
        mlir::Operation *parent = user->getParentOp();
        if (parent != loop.getOperation())
          work.push_back(parent->getResult(use.getOperandNumber()));
        continue;
      }
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned index = use.getOperandNumber() - inner.getNumControlOperands();
        work.push_back(inner.getRegionIterArg(index));
        work.push_back(inner.getResult(index));
        continue;
      }
      for (mlir::Value result : user->getResults())
        if (mlir::isa<pulse::ToneType>(result.getType()))
          work.push_back(result);
    }
  }
  return false;
}

/// For each change a kept loop's round starts its tone's changes with,
/// the pattern it must be no earlier than: the last changes of that tone
/// in the round before, which come later in program order and so were
/// placed after it. Empty where every round's first change is no earlier.
/// With `byPeriod`, a head that reaches its tail in the same round (so
/// that raising it raises the tail too) is raised by its loop's period
/// instead: to no less than the tail is after it in a round.
llvm::DenseMap<mlir::Operation *, Time>
roundFloors(mlir::func::FuncOp function,
            const llvm::DenseSet<mlir::Operation *> *holding = nullptr,
            bool byPeriod = false) {
  llvm::DenseMap<mlir::Operation *, Time> raised;
  function.walk([&](mlir::scf::ForOp loop) {
    // Only a loop that holds a change has one to raise.
    if (holding && !holding->contains(loop))
      return;
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    if (!trips || *trips < 2)
      return;
    llvm::SmallVector<mlir::scf::ForOp> outer = pulse::enclosingLoops(loop);
    size_t level = outer.size();
    llvm::SmallVector<int64_t> counts;
    for (mlir::scf::ForOp around : outer) {
      std::optional<int64_t> count = pulse::constantTripCount(around);
      if (!count || *count < 1)
        return;
      counts.push_back(*count);
    }
    for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
      mlir::Value arg = loop.getRegionIterArg(i);
      if (!mlir::isa<pulse::ToneType>(arg.getType()))
        continue;
      llvm::SmallVector<mlir::Operation *, 2> heads, tails;
      firstChanges(arg, heads);
      llvm::erase_if(heads, [](mlir::Operation *head) {
        return head->hasAttr(kFirstStart);
      });
      if (heads.empty())
        continue;
      lastChanges(loop.getBody()->getTerminator()->getOperand(i), tails, 0,
                  /*throughPulses=*/true);
      for (mlir::Operation *head : heads) {
        if (!pulse::hasStart(head))
          continue;
        // The head's pattern raised to each tail's one round later, where
        // both are one pattern; else by the most a corner of the rounds
        // needs.
        Time floor{*pulse::startCycles(head),
                   llvm::SmallVector<int64_t, 2>(pulse::periodCycles(head))};
        int64_t behind = 0;
        bool shortOf = false;
        // The corners of the rounds: the outer loops at their first and
        // last rounds, this loop at its second and last.
        size_t corners = size_t{1} << (level + 1);
        for (mlir::Operation *tail : tails) {
          if (std::optional<int64_t> most =
                  mostBehind(head, tail, level, counts, *trips)) {
            if (*most <= 0)
              continue;
            if (byPeriod && level < floor.periods.size() &&
                reaches(head, tail, loop)) {
              // The tail's lead over the head in a round, at the corners
              // of the outer loops: the round's period is no less.
              llvm::ArrayRef<int64_t> own = pulse::periodCycles(tail);
              int64_t need = floor.periods[level];
              if (level < own.size())
                need = std::max(need, own[level]);
              for (size_t c = 0; c < (size_t{1} << level); ++c) {
                llvm::SmallVector<int64_t> at;
                for (size_t l = 0; l < level; ++l)
                  at.push_back((c >> l) & 1 ? counts[l] - 1 : 0);
                at.push_back(0);
                std::optional<int64_t> first = startAt(head, at, 0);
                std::optional<int64_t> last = startAt(tail, at, -1);
                if (first && last)
                  need = std::max(need, *last - *first);
              }
              if (need > floor.periods[level]) {
                floor.periods[level] = need;
                shortOf = true;
              }
              continue;
            }
            shortOf = true;
            Time before = roundBefore(tail, level, floor.periods.size());
            floor.base = std::max(floor.base, before.base);
            for (auto [have, need] :
                 llvm::zip_equal(floor.periods, before.periods))
              have = std::max(have, need);
            continue;
          }
          for (size_t c = 0; c < corners; ++c) {
            llvm::SmallVector<int64_t> at;
            for (size_t l = 0; l < level; ++l)
              at.push_back((c >> l) & 1 ? counts[l] - 1 : 0);
            int64_t k = (c >> level) & 1 ? *trips - 1 : 1;
            at.push_back(k);
            std::optional<int64_t> first = startAt(head, at, 0);
            at.back() = k - 1;
            std::optional<int64_t> last = startAt(tail, at, -1);
            if (first && last)
              behind = std::max(behind, *last - *first);
          }
        }
        if (behind <= 0 && !shortOf)
          continue;
        floor.base += behind;
        auto [it, inserted] = raised.try_emplace(head, floor);
        if (!inserted && byPeriod) {
          it->second.base = std::max(it->second.base, floor.base);
          for (auto [have, need] : llvm::zip(it->second.periods, floor.periods))
            have = std::max(have, need);
        } else if (!inserted && floor.base > it->second.base) {
          it->second = floor;
        }
      }
    }
  });
  return raised;
}

/// Whether a change at `start` with `periods` (one per loop around `loop`
/// and `loop`'s own) is no earlier than every op of `loop`'s rounds ends,
/// in every round of the loops around it.
bool afterRounds(mlir::scf::ForOp loop, size_t level, int64_t start,
                 llvm::ArrayRef<int64_t> periods, int64_t trips) {
  bool after = true;
  loop.getBody()->walk([&](mlir::Operation *op) {
    std::optional<int64_t> begin = pulse::startCycles(op);
    if (!begin || isFrameChange(op))
      return mlir::WalkResult::advance();
    llvm::ArrayRef<int64_t> own = pulse::periodCycles(op);
    if (own.size() <= level) {
      after = false;
      return mlir::WalkResult::interrupt();
    }
    int64_t end = *begin + pulse::durationCycles(op).value_or(0) +
                  (trips - 1) * own[level];
    // The loops inside at their last rounds.
    llvm::SmallVector<mlir::scf::ForOp> inside = pulse::enclosingLoops(op);
    for (size_t l = level + 1; l < own.size() && l < inside.size(); ++l)
      end += std::max<int64_t>(
                 pulse::constantTripCount(inside[l]).value_or(1) - 1, 0) *
             own[l];
    bool later = start >= end;
    for (size_t l = 0; l < level; ++l)
      later &= periods[l] >= own[l];
    if (!later) {
      after = false;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return after;
}

/// Makes the changes a kept loop's rounds all make at one cycle once, after
/// the loop: where every round changes a tone it does not play only by
/// changes of amounts set outside the loop (or grown by a fixed step each
/// round), each placed at one cycle in every round of the loop (period 0
/// there, as where the tone and its line are free before the loop; or the
/// period the loop states, where its line is only handed on or the change
/// is after the rest of the rounds), where its line comes out of the loop
/// free no later. The rounds
/// make them at that cycle one after another, so their sum is made there: a
/// round that only shifts, as one shift of each by every round's sum; else each
/// round's changes once, and the shifts of a phase or frequency the round does
/// not set once more for each other round. The export then keeps the loop
/// rolled and lists the changes once, whatever the round count. Whether it
/// changed the function.
bool mergeRoundsAtOneCycle(mlir::func::FuncOp function,
                           const llvm::DenseSet<mlir::Operation *> *holding,
                           llvm::DenseSet<mlir::Operation *> *touched);

/// mergeRoundsAtOneCycle for each function of `module` with a change in a
/// kept loop, outside a module of segments (whose points the changes'
/// places are listed against). With `holding`, only the loops in it hold a
/// change. `touched` gets the line acquisitions whose tones it merged (a
/// null one where a tone's is not known).
bool mergeRoundsAtOneCycle(
    mlir::ModuleOp module,
    const llvm::DenseSet<mlir::Operation *> *holding = nullptr,
    llvm::DenseSet<mlir::Operation *> *touched = nullptr) {
  // Nor where a coupling line's tone follows a drive tone: its changes are
  // checked round by round as placed.
  if ((holding && holding->empty()) ||
      classical::declaresClassicalCalls(module) ||
      pulse::saysCouplingLines(module))
    return false;
  bool merged = false;
  for (auto function : module.getOps<mlir::func::FuncOp>()) {
    bool kept =
        holding ? llvm::any_of(*holding,
                               [&](mlir::Operation *loop) {
                                 return function->isAncestor(loop);
                               })
                : function
                      .walk([](mlir::Operation *op) {
                        return isFrameChange(op) &&
                                       op->getParentOfType<mlir::scf::ForOp>()
                                   ? mlir::WalkResult::interrupt()
                                   : mlir::WalkResult::advance();
                      })
                      .wasInterrupted();
    if (kept)
      merged |= mergeRoundsAtOneCycle(function, holding, touched);
  }
  return merged;
}

/// A number as the unevaluated sum of two doubles, for the sums of a kept
/// loop's rounds made exactly.
struct Exact {
  double hi = 0, lo = 0;
};

Exact exactSum(double a, double b) {
  double sum = a + b;
  double back = sum - a;
  return {sum, (a - (sum - back)) + (b - back)};
}

Exact exactSum(Exact a, Exact b) {
  Exact sum = exactSum(a.hi, b.hi);
  return exactSum(sum.hi, sum.lo + a.lo + b.lo);
}

/// `x` times `n` (less than 2^64), with no rounding of the product.
Exact exactTimes(double x, uint64_t n) {
  double high = static_cast<double>(n >> 32),
         low = static_cast<double>(n & 0xFFFFFFFFu);
  double upper = x * high, lower = x * low;
  Exact a{upper * 4294967296.0, std::fma(x, high, -upper) * 4294967296.0};
  Exact b{lower, std::fma(x, low, -lower)};
  return exactSum(a, b);
}

/// `x` reduced to a phase in [-pi, pi], from 2 pi known to twice a
/// double's bits.
double phaseOf(Exact x) {
  constexpr double twoPiHigh = 6.283185307179586;
  constexpr double twoPiLow = 2.4492935982947064e-16;
  double turns = std::nearbyint(x.hi / twoPiHigh);
  double whole = turns * twoPiHigh;
  double wholeLow = std::fma(turns, twoPiHigh, -whole);
  double rest = ((x.hi - whole) - wholeLow) + x.lo - turns * twoPiLow;
  return std::remainder(rest, twoPiHigh);
}

bool mergeRoundsAtOneCycle(mlir::func::FuncOp function,
                           const llvm::DenseSet<mlir::Operation *> *holding,
                           llvm::DenseSet<mlir::Operation *> *touched) {
  pulse::AllocationTracer trace;
  llvm::SmallVector<mlir::scf::ForOp> loops;
  function.walk([&](mlir::scf::ForOp loop) {
    if (!holding || holding->contains(loop))
      loops.push_back(loop);
  });
  bool merged = false;
  for (mlir::scf::ForOp loop : loops) {
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    if (!trips || *trips < 2)
      continue;
    size_t level = pulse::enclosingLoops(loop).size();
    mlir::Block *body = loop.getBody();
    // An amount set outside the loop.
    auto outside = [&](mlir::Value amount) {
      return !loop->isAncestor(amount.getParentBlock()->getParentOp());
    };
    // An amount the rounds carry and grow by one set outside the loop or
    // written in it as a number: its value before the loop and the step.
    auto growing = [&](mlir::Value amount)
        -> std::optional<std::pair<mlir::Value, mlir::Value>> {
      auto carried = mlir::dyn_cast<mlir::BlockArgument>(amount);
      if (!carried || carried.getOwner() != body || carried.getArgNumber() == 0)
        return std::nullopt;
      unsigned k = carried.getArgNumber() - 1;
      auto sum = body->getTerminator()
                     ->getOperand(k)
                     .getDefiningOp<mlir::arith::AddFOp>();
      if (!sum)
        return std::nullopt;
      mlir::Value step = sum.getLhs() == amount   ? sum.getRhs()
                         : sum.getRhs() == amount ? sum.getLhs()
                                                  : mlir::Value();
      // A step written in the program: its sum over the rounds is made
      // exactly.
      mlir::Value first = loop.getInitArgs()[k];
      auto written = [](mlir::Value value) {
        auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
        return constant && mlir::isa<mlir::FloatAttr>(constant.getValue());
      };
      if (!step || !written(step))
        return std::nullopt;
      return std::make_pair(first, step);
    };
    for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
      mlir::Value arg = loop.getRegionIterArg(i);
      if (!mlir::isa<pulse::ToneType>(arg.getType()))
        continue;
      // The chain of changes from the round's tone to what it yields.
      llvm::SmallVector<mlir::Operation *, 4> chain;
      mlir::Value value = arg;
      bool plain = true;
      while (plain && value.hasOneUse()) {
        mlir::Operation *user = *value.getUsers().begin();
        if (mlir::isa<mlir::scf::YieldOp>(user))
          break;
        plain =
            isFrameChange(user) && user->getBlock() == body &&
            (outside(user->getOperand(1)) || growing(user->getOperand(1))) &&
            pulse::hasStart(user);
        if (plain) {
          chain.push_back(user);
          value = user->getResult(0);
        }
      }
      if (!plain || chain.empty() || !value.hasOneUse() ||
          body->getTerminator()->getOperand(i) != value)
        continue;
      // One cycle in every round of this loop, the same for all of them.
      std::optional<int64_t> start = pulse::startCycles(chain.front());
      llvm::SmallVector<int64_t, 2> periods(pulse::periodCycles(chain.front()));
      // After the loop the tone is where it came in (the rounds only change
      // it), and so is its line if the rounds do not take it (only hand it on);
      // else only once the loop's rounds have ended: the one change after the
      // loop is then no earlier than its line there. Its line is taken where
      // the rounds carry a line of its tone's allocation (a tone of no line's
      // own: taken).
      mlir::Operation *allocation = trace(arg);
      bool taken =
          !mlir::isa_and_nonnull<pulse::GetDriveLineOp,
                                 pulse::GetReadoutLineOp>(allocation) ||
          llvm::any_of(loop.getRegionIterArgs(), [&](mlir::Value v) {
            // A line the rounds only hand on is not taken.
            auto carried = mlir::cast<mlir::BlockArgument>(v);
            bool handedOn =
                v.hasOneUse() && body->getTerminator()->getOperand(
                                     carried.getArgNumber() - 1) == v;
            return isLine(v) && !handedOn && trace(v) == allocation;
          });
      // A loop that states its period gives the chain that period in place
      // of 0: one cycle there too where its line is not taken or it starts
      // once the rest of the loop's rounds are done.
      auto stated =
          loop->getAttrOfType<mlir::IntegerAttr>("pulse.period_cycles");
      bool after =
          stated && periods.size() == level + 1 && start &&
          periods[level] == stated.getInt() &&
          (!taken || afterRounds(loop, level, *start, periods, *trips));
      bool one = periods.size() == level + 1 && (periods[level] == 0 || after);
      for (mlir::Operation *change : chain)
        one &= pulse::startCycles(change) == start &&
               llvm::equal(pulse::periodCycles(change), periods) &&
               !change->hasAttr(kFirstStart);
      if (!one || (taken && !after &&
                   !afterRounds(loop, level, *start, periods, *trips)))
        continue;
      periods.pop_back();
      // After the loop: each round's changes once, then the rest of the
      // rounds' shifts of what the round does not set.
      mlir::OpBuilder builder(loop->getContext());
      builder.setInsertionPointAfter(loop);
      mlir::Location loc = loop.getLoc();
      mlir::Value result = loop.getResult(i);
      llvm::SmallVector<mlir::OpOperand *> uses;
      for (mlir::OpOperand &use : result.getUses())
        uses.push_back(&use);
      mlir::Value tone = result;
      mlir::Value phases, hertz;
      bool setsPhase = false, setsFrequency = false;
      // Sums of numbers known here are numbers; of values, arith ops.
      auto known = [](mlir::Value value) -> std::optional<double> {
        if (auto constant = value.getDefiningOp<mlir::arith::ConstantOp>())
          if (auto number =
                  mlir::dyn_cast<mlir::FloatAttr>(constant.getValue()))
            return number.getValueAsDouble();
        return std::nullopt;
      };
      auto number = [&](double value) -> mlir::Value {
        return mlir::arith::ConstantOp::create(builder, loc,
                                               builder.getF64FloatAttr(value));
      };
      auto add = [&](mlir::Value sum, mlir::Value amount) -> mlir::Value {
        if (!sum)
          return amount;
        if (auto a = known(sum), b = known(amount); a && b)
          return number(*a + *b);
        return mlir::arith::AddFOp::create(builder, loc, sum, amount)
            .getResult();
      };
      bool sets = llvm::any_of(chain, [](mlir::Operation *change) {
        return mlir::isa<pulse::SetPhaseOp, pulse::SetFrequencyOp>(change);
      });
      // A round that sets changes by amounts set outside the loop only.
      if (sets && llvm::any_of(chain, [&](mlir::Operation *change) {
            return !outside(change->getOperand(1));
          }))
        continue;
      // A round that only shifts: one shift of each by every round's sum.
      // Else each round's changes once, then the rest of the rounds' shifts.
      // An amount that grows by a step each round sums over the rounds to
      // rounds * first + step * rounds * (rounds - 1) / 2. Sums of numbers
      // written in the program are made exactly (a phase reduced to one
      // turn); of other values, by arith ops.
      if (*trips > (int64_t{1} << 31))
        continue;
      uint64_t rest = static_cast<uint64_t>(sets ? *trips - 1 : *trips);
      uint64_t rounds = static_cast<uint64_t>(*trips);
      uint64_t pairs = rounds * (rounds - 1) / 2;
      Exact phaseSum, hertzSum;
      bool phaseNumbers = false, hertzNumbers = false;
      mlir::Value phaseValues, hertzValues, phaseGrown, hertzGrown;
      for (mlir::Operation *change : chain) {
        if (sets) {
          mlir::Operation *copy = builder.clone(*change);
          copy->setOperand(0, tone);
          pulse::setTiming(copy, start, 0, periods);
          tone = copy->getResult(0);
        }
        if (mlir::isa<pulse::SetPhaseOp>(change)) {
          setsPhase = true;
          continue;
        }
        if (mlir::isa<pulse::SetFrequencyOp>(change)) {
          setsFrequency = true;
          continue;
        }
        bool phase = mlir::isa<pulse::ShiftPhaseOp>(change);
        Exact &sum = phase ? phaseSum : hertzSum;
        mlir::Value amount = change->getOperand(1);
        Exact total;
        if (auto grows = growing(amount); grows && !outside(amount)) {
          total = exactTimes(*known(grows->second), pairs);
          if (std::optional<double> first = known(grows->first)) {
            total = exactSum(total, exactTimes(*first, rounds));
          } else {
            // A first amount the program computes: rounds times it.
            mlir::Value &grown = phase ? phaseGrown : hertzGrown;
            grown = add(grown,
                        mlir::arith::MulFOp::create(builder, loc, grows->first,
                                                    number(double(rounds)))
                            .getResult());
          }
        } else if (std::optional<double> value = known(amount)) {
          total = exactTimes(*value, rest);
        } else {
          mlir::Value &values = phase ? phaseValues : hertzValues;
          values = add(values, amount);
          continue;
        }
        sum = exactSum(sum, total);
        (phase ? phaseNumbers : hertzNumbers) = true;
      }
      auto rested = [&](mlir::Value values) -> mlir::Value {
        if (!values)
          return values;
        return mlir::arith::MulFOp::create(builder, loc, values,
                                           number(double(rest)))
            .getResult();
      };
      // A phase as one turn: from the exact sum, to a double's last bits.
      phases = rested(phaseValues);
      if (phaseGrown)
        phases = add(phases, phaseGrown);
      if (phaseNumbers)
        phases = add(phases, number(phaseOf(phaseSum)));
      hertz = rested(hertzValues);
      if (hertzGrown)
        hertz = add(hertz, hertzGrown);
      if (hertzNumbers)
        hertz = add(hertz, number(hertzSum.hi + hertzSum.lo));
      if (phases && !setsPhase) {
        auto shift = pulse::ShiftPhaseOp::create(builder, loc, tone.getType(),
                                                 tone, phases, {}, {}, {});
        pulse::setTiming(shift, start, 0, periods);
        tone = shift.getResult();
      }
      if (hertz && !setsFrequency) {
        auto shift = pulse::ShiftFrequencyOp::create(
            builder, loc, tone.getType(), tone, hertz, {}, {}, {});
        pulse::setTiming(shift, start, 0, periods);
        tone = shift.getResult();
      }
      for (mlir::OpOperand *use : uses)
        use->set(tone);
      // The rounds hand the tone on as they are given it.
      body->getTerminator()->setOperand(i, arg);
      for (mlir::Operation *change : llvm::reverse(chain))
        change->erase();
      if (touched)
        touched->insert(allocation);
      merged = true;
    }
  }
  return merged;
}

/// The work of pulse-frame-changes on `module`: with `Place`, each frame
/// change gets its place, an outcome usable `latency` cycles after its
/// readout ends; either way the marks are removed and set again from the
/// code. Returns whether the module may have changed; `failed` is set where
/// raising rounds to the round before's changes of a tone did not settle.
///
/// With `holding`, placing collects in it the loops that hold a change,
/// and raises rounds only in those. With `only`, placing places the
/// changes of the tones of those line acquisitions (a null one: all) and
/// keeps the others where they are.
template <bool Place>
bool placeAndMark(mlir::ModuleOp module, int64_t latency,
                  bool *failed = nullptr,
                  llvm::DenseSet<mlir::Operation *> *holding = nullptr,
                  const llvm::DenseSet<mlir::Operation *> *only = nullptr,
                  LineReadings *readings = nullptr) {
#if PULSE_COUPLED == 0
  // A module that holds a coupling line is placed by the variant of this
  // file that knows its ops (Variant.h).
  if (pulse::saysCouplingLines(module)) [[unlikely]]
    return pulse::coupled::placeToneChanges(module, Place, latency);
#endif
  mlir::MLIRContext *context = module.getContext();
  bool persistent = pulse::persistentFrames(module);
  auto mark = mlir::UnitAttr::get(context);
  auto i64 = mlir::IntegerType::get(context, 64);
  int64_t nextId = 0;
  const Names names(context);
  Outcomes outcomes(module, latency);
  bool changed = false;
  // Only a module that declares a classical function has segments.
  std::optional<bool> segments;
  LineReadings own;
  if (!readings)
    readings = &own;
  for (auto function : module.getOps<mlir::func::FuncOp>()) {
    FramePlacement placement(context, names, outcomes, readings);
#if PULSE_COUPLED
    if (pulse::kCoupled)
      function.walk([&](pulse::DriveOp drive) {
        if (mlir::isa<pulse::CouplingLineType>(drive.getLine().getType())) {
          placement.pumped = true;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
#endif
    std::optional<LinesAtChanges> lines;
    pulse::AllocationTracer tracer;
    bool changes = false;
    function.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if constexpr (Place)
        placement.met();
      bool change = isFrameChange(op);
      // Only a frame change, loop or branch carries a mark.
      if (change || mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op)) {
        mlir::DictionaryAttr attributes = op->getRawDictionaryAttrs();
        if (!attributes.empty())
          for (mlir::StringAttr name : names.marks())
            if (attributes.contains(name)) {
              op->removeAttr(name);
              changed = true;
            }
      }
      if (change) {
        if constexpr (Place) {
          if (!lines) {
            if (!segments)
              segments = classical::declaresClassicalCalls(module);
            lines.emplace(function, *segments);
          }
          if (holding && !mlir::isa<mlir::func::FuncOp>(op->getParentOp()))
            for (mlir::scf::ForOp loop : pulse::enclosingLoops(op))
              holding->insert(loop);
          if (only && !only->contains(nullptr) &&
              !only->contains(tracer(op->getOperand(0))))
            placement.keep(op);
          else
            placement.place(op, lines->at(op), lines->opener(op));
        }
        changes = true;
      }
    });
    // A kept loop's round starts no change of a tone before the round
    // before has made its changes of it: such a change is raised to there,
    // and the changes of its tone after it in its round with it, until
    // none is short (a few times at most).
    if constexpr (Place)
#if PULSE_COUPLED
      if (changes && lines && placement.inLoops && !placement.pumped) {
#else
      if (changes && lines && placement.inLoops) {
#endif
        // Each round raises; most functions settle in one or two.
        constexpr int kFloorRounds = 32;
        bool settled = false;
        llvm::MapVector<mlir::Operation *, Time> undo;
        llvm::DenseMap<mlir::Operation *,
                       llvm::SmallPtrSet<mlir::Operation *, 2>>
            origins;
        llvm::DenseMap<mlir::Operation *, Time> raised;
        for (int round = 0; round < kFloorRounds && !settled; ++round) {
          raised = roundFloors(function, holding);
          settled = raised.empty();
          for (auto &[head, floor] : raised)
            raiseFrom(head, floor, &undo, &origins);
        }
        // Where that does not settle, a head raised with its own tail never
        // closes on it: the changes only such heads raised go back to where
        // they were, and the loops of such heads and of the changes that
        // move (back, or raised again) raise their periods instead. Every
        // other loop keeps its places, whatever the loops beside it.
        if (!settled) {
          llvm::DenseSet<mlir::Operation *> redo;
          auto redoAround = [&](mlir::Operation *op) {
            for (mlir::scf::ForOp loop : pulse::enclosingLoops(op))
              if (!holding || holding->contains(loop))
                redo.insert(loop);
          };
          for (auto &[head, floor] : raised)
            redoAround(head);
          for (auto &[op, time] : undo) {
            const llvm::SmallPtrSet<mlir::Operation *, 2> &by = origins[op];
            if (!by.empty() && llvm::all_of(by, [&](mlir::Operation *head) {
                  return raised.contains(head);
                })) {
              pulse::setTiming(op, time.base, 0, time.periods);
              redoAround(op);
            }
          }
          for (int round = 0; round < kFloorRounds && !settled; ++round) {
            llvm::DenseMap<mlir::Operation *, Time> again =
                roundFloors(function, &redo, /*byPeriod=*/true);
            settled = again.empty();
            llvm::MapVector<mlir::Operation *, Time> moved;
            for (auto &[head, floor] : again)
              raiseFrom(head, floor, &moved);
            for (auto &[op, time] : moved)
              redoAround(op);
          }
        }
        // Checked again once the rounds are merged (unsettledFloors).
        if (!settled && failed)
          *failed = true;
      }
#if PULSE_COUPLED
    // With every change placed, each followed change in a kept loop is
    // checked against where the rounds written out place it, round by
    // round; one placed otherwise is marked unplaced.
    if constexpr (Place)
      if (pulse::kCoupled && placement.pumped && changes && lines) {
        FramePlacement check(context, names, outcomes);
        check.metAs(placement);
        function.walk([&](mlir::Operation *op) {
          if (isFrameChange(op) && followedChange(op))
            check.checkFollowed(op, lines->at(op));
        });
      }
#endif
    changed |= changes;
    // Without a frame change, none is pending anywhere.
    if (persistent || !changes)
      continue;
    // Placing found the segments; marking alone finds them here.
    if constexpr (!Place) {
      segments = classical::declaresClassicalCalls(module);
      if (*segments)
        lines.emplace(function, true);
    }
    PendingChanges pending(function, names, nextId,
                           lines && *segments ? &*lines : nullptr);
    function.walk([&](mlir::Operation *op) {
      if (isFrameChange(op))
        pending.unconsumed(op);
      else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
        pending.exits(loop);
      else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        pending.arms(branch);
    });
    for (mlir::Operation *change : pending.inPlace)
      change->setAttr(names.unconsumed, mark);
    llvm::MapVector<mlir::Operation *, llvm::SmallVector<int64_t>> within;
    for (auto [change, id] : pending.ids) {
      change->setAttr(names.carried, mlir::IntegerAttr::get(i64, id));
      for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
        within[loop].push_back(id);
    }
    for (auto &[site, ids] : pending.lists)
      site.first->setAttr(site.second,
                          mlir::DenseI64ArrayAttr::get(context, ids));
    for (auto &[loop, ids] : within)
      loop->setAttr(names.carriedIn,
                    mlir::DenseI64ArrayAttr::get(context, ids));
  }
  return changed;
}

#if PULSE_COUPLED == 0
struct PulseFrameChangesPass
    : public mlir::PassWrapper<PulseFrameChangesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseFrameChangesPass)

  explicit PulseFrameChangesPass(int64_t readoutLatency = 0)
      : readoutLatency(readoutLatency) {}

  llvm::StringRef getArgument() const override { return "pulse-frame-changes"; }
  llvm::StringRef getDescription() const override {
    return "Place the frame changes of a scheduled program on their tones' "
           "timelines, and mark those some path does not play with";
  }

  /// cudaq-pulse-opt's `readout-latency=<cycles>`, the cycles the schedule
  /// waited after a readout ends before its outcome is usable (default 0).
  /// Read here rather than as a pass option, which would cost every process
  /// that registers the passes a command-line parser.
  mlir::LogicalResult
  initializeOptions(llvm::StringRef options,
                    llvm::function_ref<mlir::LogicalResult(const llvm::Twine &)>
                        errorHandler) override {
    for (llvm::StringRef rest = options.trim(); !rest.empty();) {
      auto [option, after] = rest.split(' ');
      rest = after.ltrim();
      auto [key, value] = option.split('=');
      if (key != "readout-latency" || value.getAsInteger(10, readoutLatency))
        return errorHandler("pulse-frame-changes takes "
                            "readout-latency=<cycles>, not '" +
                            option + "'");
    }
    return mlir::success();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    bool unsettled = false;
    if (pulse::callsVerified() && pulse::moduleHasCalls(module)) [[unlikely]] {
      mlir::FailureOr<bool> placed = placeAroundCalls(module, unsettled);
      if (mlir::failed(placed))
        return signalPassFailure();
      // The merge below too, where it merges.
      if (*placed) {
        bool merged = mergeRoundsAtOneCycle(module);
        if (merged) {
          unsettled = false;
          if (mlir::failed(placeAroundCalls(module, unsettled)))
            return signalPassFailure();
          placeAndMark<false>(module, readoutLatency);
        }
        if ((unsettled || merged) && unsettledFloors(module))
          signalPassFailure();
        return;
      }
    }
    // An unchanged module needs no verifying again.
    llvm::DenseSet<mlir::Operation *> holding, touched;
    // The lines read once for both placings: the merge moves only changes.
    LineReadings readings;
    bool changed = placeAndMark<true>(module, readoutLatency, &unsettled,
                                      &holding, nullptr, &readings);
    // Last, once every change has its place: the changes a kept loop makes
    // at one cycle in every round made once after it, and the changes of
    // their tones placed again after them.
    // The merged changes are checked against the rounds before them
    // whether or not their places settled.
    bool merged = false;
    if (changed && mergeRoundsAtOneCycle(module, &holding, &touched)) {
      unsettled = false;
      merged = true;
      placeAndMark<true>(module, readoutLatency, &unsettled, &holding, &touched,
                         &readings);
    }
    if ((unsettled || merged) && unsettledFloors(module))
      return signalPassFailure();
    if (!changed)
      markAllAnalysesPreserved();
  }

  /// Where raising a round's first changes of a tone to the round before's
  /// did not settle: each change still before the round before's changes
  /// of its tone is an error, never a place. Whether there is one.
  static bool unsettledFloors(mlir::ModuleOp module) {
    bool any = false;
    for (auto function : module.getOps<mlir::func::FuncOp>())
      for (auto &[head, floor] : roundFloors(function)) {
        head->emitError("this change of a tone in a kept loop would start "
                        "before the round before has made its changes of "
                        "that tone");
        any = true;
      }
    return any;
  }

  /// A module with calls. The frame changes of a function a call runs have
  /// the places its own schedule gave them. Those of the functions that
  /// call are placed on a copy in which each placed call is stood in for by
  /// a drive where its definition drives (its tone is free where that
  /// ends), and the places are written on the module's own frame changes,
  /// in their order. Which changes no pulse takes is not marked here: what
  /// follows a call's return decides that for the changes its definition
  /// leaves. False, with the module as it was, where a call cannot be stood
  /// in for; a failure, with an error, where that call returns a
  /// measurement.
  mlir::FailureOr<bool> placeAroundCalls(mlir::ModuleOp module,
                                         bool &unsettled) {
    mlir::OwningOpRef<mlir::ModuleOp> standing = module.clone();
    mlir::FailureOr<bool> stood = pulse::standInForCalls(*standing);
    if (mlir::failed(stood) || !*stood)
      return stood;
    placeAndMark<true>(*standing, readoutLatency, &unsettled);
    for (auto copy : standing->getOps<mlir::func::FuncOp>()) {
      auto function =
          module.lookupSymbol<mlir::func::FuncOp>(copy.getSymName());
      if (!function)
        continue;
      llvm::SmallVector<mlir::Operation *> placed, own;
      copy.walk([&](mlir::Operation *op) {
        if (isFrameChange(op))
          placed.push_back(op);
      });
      function.walk([&](mlir::Operation *op) {
        if (isFrameChange(op))
          own.push_back(op);
      });
      if (placed.size() != own.size())
        continue;
      for (auto [from, to] : llvm::zip(placed, own))
        pulse::setTiming(to, pulse::startCycles(from),
                         pulse::durationCycles(from),
                         pulse::periodCycles(from));
    }
    return true;
  }

  int64_t readoutLatency;
};
#endif

} // namespace

#if PULSE_COUPLED == 0
std::unique_ptr<mlir::Pass> pulse::createPulseFrameChangesPass() {
  return std::make_unique<PulseFrameChangesPass>();
}

std::unique_ptr<mlir::Pass>
pulse::createPulseFrameChangesPass(int64_t readoutLatency) {
  return std::make_unique<PulseFrameChangesPass>(readoutLatency);
}

bool pulse::markFrameUpdates(mlir::ModuleOp module) {
  // Without a frame change or a mark there is none to remove or to set.
  return hasFrameChangeWork(module) && placeAndMark<false>(module, 0);
}

bool pulse::hasFrameChangeWork(mlir::Operation *op) {
  return op
      ->walk([](mlir::Operation *op) {
        if (isFrameChange(op))
          return mlir::WalkResult::interrupt();
        if (mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op))
          for (llvm::StringRef name :
               {"pulse.carried_in", "pulse.exit_updates", "pulse.then_updates",
                "pulse.else_updates"})
            if (op->hasAttr(name))
              return mlir::WalkResult::interrupt();
        return mlir::WalkResult::advance();
      })
      .wasInterrupted();
}
#else
namespace pulse {
inline namespace coupled {
bool placeToneChanges(mlir::ModuleOp module, bool place, int64_t latency) {
  return place ? ::placeAndMark<true>(module, latency)
               : ::placeAndMark<false>(module, latency);
}
} // namespace coupled
} // namespace pulse
#endif
