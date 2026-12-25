//===- ProgramTreeCoupledExits.cpp - With coupling lines and exits --------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// ProgramTree.cpp as the variant that knows the ops of a coupling line and
// reads the places a loop is left at run time: coupledExitsProgramTree().
//
//===----------------------------------------------------------------------===//

#define PULSE_COUPLED 1
#define PULSE_EXITS 1
#include "ProgramTree.cpp"
