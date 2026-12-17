// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Broadcast drive lines: a drive line whose one tone reaches several qudits.
//
// A program is traced with such a line acquired from its lowest qudit. The
// module then lists the broadcast lines of its control system,
//
//   pulse.broadcast_lines = [{qudits = [0, 1, 2], frequency_hz = 5.1e9}]
//
// and this pass gives each `pulse.get_drive_line` of a listed line's lowest
// qudit the line's other qudits and the frequency of its tone, and drops the
// list. Only a program compiled for a control system with a broadcast line
// runs it. Where two lines reach one qudit, each entry and each acquisition
// carries `line = n`, its line's place among the lines of that qudit (none:
// 0), and an acquisition takes the entry of its own line.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "mlir/Pass/PassRegistry.h"

#include <map>
#include <string>
#include <tuple>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

namespace {

constexpr llvm::StringLiteral kBroadcastLines = "pulse.broadcast_lines";

struct BroadcastLine {
  llvm::SmallVector<int64_t, 4> qudits;
  double frequencyHz;
};

struct BroadcastLinesPass
    : public mlir::PassWrapper<BroadcastLinesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BroadcastLinesPass)

  llvm::StringRef getArgument() const override {
    return "pulse-broadcast-lines";
  }
  llvm::StringRef getDescription() const override {
    return "Give each broadcast drive line its qudits and its tone's "
           "frequency";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    auto listed = module->getAttrOfType<mlir::ArrayAttr>(kBroadcastLines);
    if (!listed) {
      if (module->hasAttr(kBroadcastLines)) {
        module.emitError(kBroadcastLines) << " is a list of lines";
        signalPassFailure();
      }
      return;
    }
    // By lowest qudit and line number, the line.
    llvm::DenseMap<std::pair<int64_t, int64_t>, BroadcastLine> lines;
    auto numberOf = [](mlir::Operation *op) -> int64_t {
      auto number = op->getAttrOfType<mlir::IntegerAttr>("line");
      return number ? number.getInt() : 0;
    };
    for (mlir::Attribute entry : listed) {
      auto fields = mlir::dyn_cast<mlir::DictionaryAttr>(entry);
      auto qudits =
          fields ? fields.getAs<mlir::ArrayAttr>("qudits") : mlir::ArrayAttr();
      auto frequency = fields ? fields.getAs<mlir::FloatAttr>("frequency_hz")
                              : mlir::FloatAttr();
      BroadcastLine line;
      bool valid = qudits && frequency && qudits.size() > 1;
      for (mlir::Attribute qudit :
           valid ? qudits.getValue() : llvm::ArrayRef<mlir::Attribute>()) {
        auto index = mlir::dyn_cast<mlir::IntegerAttr>(qudit);
        if (!index || index.getInt() < 0 ||
            (!line.qudits.empty() && index.getInt() <= line.qudits.back())) {
          valid = false;
          break;
        }
        line.qudits.push_back(index.getInt());
      }
      if (!valid) {
        module.emitError(kBroadcastLines)
            << " lists lines as {qudits = [two or more indices, ascending], "
               "frequency_hz = a float}";
        return signalPassFailure();
      }
      line.frequencyHz = frequency.getValueAsDouble();
      int64_t lowest = line.qudits.front();
      auto number = fields.getAs<mlir::IntegerAttr>("line");
      lines[{lowest, number ? number.getInt() : 0}] = std::move(line);
    }

    llvm::SmallVector<pulse::GetDriveLineOp> acquisitions;
    module.walk([&](pulse::GetDriveLineOp op) {
      auto alloc = op.getQudit().getDefiningOp<pulse::QuditAllocOp>();
      if (alloc && op.getOthers().empty() &&
          lines.count({alloc.getQuditAttr().getInt(), numberOf(op)}))
        acquisitions.push_back(op);
    });
    for (pulse::GetDriveLineOp op : acquisitions) {
      auto first = op.getQudit().getDefiningOp<pulse::QuditAllocOp>();
      const BroadcastLine &line =
          lines[{first.getQuditAttr().getInt(), numberOf(op)}];
      mlir::OpBuilder builder(op);
      llvm::SmallVector<mlir::Value, 4> operands{op.getQudit()};
      for (int64_t qudit : llvm::ArrayRef(line.qudits).drop_front()) {
        // The qudit's allocation when one stands before the line in its
        // block, else a new one.
        mlir::Value found;
        for (mlir::Operation &earlier : *op->getBlock()) {
          if (&earlier == op.getOperation())
            break;
          auto alloc = mlir::dyn_cast<pulse::QuditAllocOp>(earlier);
          if (alloc && alloc.getQuditAttr().getInt() == qudit) {
            found = alloc.getResult();
            break;
          }
        }
        if (!found) {
          auto alloc = pulse::QuditAllocOp::create(
              builder, op->getLoc(), first.getResult().getType(),
              builder.getI64IntegerAttr(qudit));
          found = alloc.getResult();
        }
        operands.push_back(found);
      }
      op->setOperands(operands);
      op->setAttr("frequency_hz", builder.getF64FloatAttr(line.frequencyHz));
    }
    module->removeAttr(kBroadcastLines);
  }
};

// The lines of a loaded program: pulse.load, on a control system with a
// broadcast line or with named lines, lists every line of each qudit,
//
//   pulse.loaded_lines = [{readout = false, qudit = 2 : i64, line = 1 : i64,
//                          frequency_hz = 4.75e9 : f64, ...}, ...]
//
// and this pass gives each acquisition what a compiled program's gets from
// its line, from the list and not from the module: the frequency of its
// tone, its Rabi scale (drive_scale_rad_per_ns), its transition
// (`transition`, `drives_one_transition`); a broadcast line (`qudits`, all
// its qudits, lowest first, and `lowest_line`, its place on the lowest) is
// acquired from any of its qudits, as a kernel acquires it, and gets all of
// them. An entry's `refused` is the error of acquiring it (a tone without a
// frequency, a transition the qudit does not have). An acquisition of a
// line the list does not have (`line` past its qudit's lines, several
// qudits that are not one broadcast line) is an error.

struct LoadedLine {
  mlir::DictionaryAttr fields;
  llvm::SmallVector<int64_t, 4> qudits;
};

struct LoadedLinesPass
    : public mlir::PassWrapper<LoadedLinesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LoadedLinesPass)

  llvm::StringRef getArgument() const override { return "pulse-loaded-lines"; }
  llvm::StringRef getDescription() const override {
    return "Give each line a loaded program acquires what its control system "
           "states of it";
  }

  /// The allocation of *qudit* that *op* may name: the first of the
  /// function's allocations of it (*first*, by function and qudit), moved
  /// to the top of the function unless it is already before *op* there (an
  /// allocation takes no operands); else a new one at the top. One
  /// allocation of a qudit serves every acquisition, as in a compiled
  /// program.
  static mlir::Value
  allocated(mlir::Operation *op, int64_t qudit, mlir::Type type,
            llvm::DenseMap<mlir::Operation *,
                           llvm::DenseMap<int64_t, mlir::Operation *>> &first) {
    mlir::Operation *function = op->getParentOfType<mlir::func::FuncOp>();
    if (!function)
      function = op->getParentOp();
    mlir::Block &top = function->getRegion(0).front();
    auto inserted = first.try_emplace(function);
    llvm::DenseMap<int64_t, mlir::Operation *> &known = inserted.first->second;
    if (inserted.second)
      function->walk([&](pulse::QuditAllocOp alloc) {
        known.try_emplace(alloc.getQuditAttr().getInt(), alloc.getOperation());
      });
    mlir::Operation *&alloc = known[qudit];
    if (alloc) {
      mlir::Operation *outer = top.findAncestorOpInBlock(*op);
      if (alloc->getBlock() != &top || !alloc->isBeforeInBlock(outer))
        alloc->moveBefore(&top, top.begin());
      return alloc->getResult(0);
    }
    mlir::OpBuilder builder(&top, top.begin());
    alloc = pulse::QuditAllocOp::create(builder, op->getLoc(), type,
                                        builder.getI64IntegerAttr(qudit))
                .getOperation();
    return alloc->getResult(0);
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    constexpr llvm::StringLiteral kListed = "pulse.loaded_lines";
    auto listed = module->getAttrOfType<mlir::ArrayAttr>(kListed);
    if (!listed) {
      if (module->hasAttr(kListed)) {
        module.emitError(kListed) << " is a list of lines";
        signalPassFailure();
      }
      return;
    }
    // By (readout, qudit, line), the line.
    std::map<std::tuple<bool, int64_t, int64_t>, LoadedLine> lines;
    for (mlir::Attribute entry : listed) {
      auto fields = mlir::dyn_cast<mlir::DictionaryAttr>(entry);
      auto readout =
          fields ? fields.getAs<mlir::BoolAttr>("readout") : mlir::BoolAttr();
      auto qudit = fields ? fields.getAs<mlir::IntegerAttr>("qudit")
                          : mlir::IntegerAttr();
      auto number = fields ? fields.getAs<mlir::IntegerAttr>("line")
                           : mlir::IntegerAttr();
      if (!readout || !qudit || !number) {
        module.emitError(kListed)
            << " lists lines as {readout = a bool, qudit = an index, line = "
               "its place among its qudit's lines, ...}";
        return signalPassFailure();
      }
      LoadedLine line{fields, {}};
      if (auto all = fields.getAs<mlir::ArrayAttr>("qudits"))
        for (mlir::Attribute each : all)
          if (auto index = mlir::dyn_cast<mlir::IntegerAttr>(each))
            line.qudits.push_back(index.getInt());
      lines[{readout.getValue(), qudit.getInt(), number.getInt()}] =
          std::move(line);
    }
    module->removeAttr(kListed);

    llvm::DenseMap<mlir::Operation *,
                   llvm::DenseMap<int64_t, mlir::Operation *>>
        first;
    llvm::SmallVector<mlir::Operation *> acquisitions;
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        acquisitions.push_back(op);
    });
    for (mlir::Operation *op : acquisitions) {
      bool readout = mlir::isa<pulse::GetReadoutLineOp>(op);
      llvm::SmallVector<int64_t, 4> named;
      for (mlir::Value qudit : op->getOperands()) {
        auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
        named.push_back(alloc ? alloc.getQuditAttr().getInt() : -1);
      }
      auto numbered = op->getAttrOfType<mlir::IntegerAttr>("line");
      int64_t number = numbered ? numbered.getInt() : 0;
      // A compiled program states no line 0.
      if (numbered && number == 0)
        op->removeAttr("line");
      auto found = lines.find({readout, named.front(), number});
      auto several = [&]() {
        std::string shown;
        for (int64_t qudit : named)
          shown += (shown.empty() ? "" : ", ") +
                   (qudit < 0 ? std::string("?") : std::to_string(qudit));
        op->emitError("a drive line of several qudits names qudits [")
            << shown
            << "], which are not those of a broadcast drive line of the "
               "control system, lowest first";
        signalPassFailure();
      };
      if (found == lines.end()) {
        if (named.size() > 1)
          return several();
        if (number != 0) {
          op->emitError("takes line ")
              << number << " of qudit " << named.front() << "'s "
              << (readout ? "readout" : "drive") << " lines (line = " << number
              << "), which the control system does not have";
          return signalPassFailure();
        }
        continue;
      }
      const LoadedLine &line = found->second;
      mlir::DictionaryAttr fields = line.fields;
      if (auto refused = fields.getAs<mlir::StringAttr>("refused")) {
        op->emitError(refused.getValue());
        return signalPassFailure();
      }
      if (!line.qudits.empty()) {
        // A broadcast line: all its qudits, lowest first, its number the
        // lowest's.
        if (named.size() > 1 &&
            llvm::ArrayRef<int64_t>(named) != llvm::ArrayRef(line.qudits))
          return several();
        if (named.size() == 1) {
          mlir::Value given = op->getOperand(0);
          llvm::SmallVector<mlir::Value, 4> operands;
          for (int64_t qudit : line.qudits) {
            if (qudit == named.front()) {
              operands.push_back(given);
              continue;
            }
            operands.push_back(allocated(op, qudit, given.getType(), first));
          }
          op->setOperands(operands);
        }
        auto lowest = fields.getAs<mlir::IntegerAttr>("lowest_line");
        if (lowest && lowest.getInt() > 0)
          op->setAttr("line", lowest);
        else
          op->removeAttr("line");
      } else if (named.size() > 1) {
        return several();
      }
      for (llvm::StringRef name : {"frequency_hz", "drive_scale_rad_per_ns",
                                   "transition", "drives_one_transition"})
        if (mlir::Attribute stated = fields.get(name))
          op->setAttr(name, stated);
    }
  }
};

// Registered where they are defined, as a source of each binary that runs
// them: the list of passes the other binaries share (registerPulsePasses)
// stays as it is.
mlir::PassRegistration<BroadcastLinesPass> registration;
mlir::PassRegistration<LoadedLinesPass> loadedRegistration;

} // namespace
