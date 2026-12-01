//===- SIWaitcntPadding.cpp - Balance waitcnts across branches -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Pad the opposite edge of conditional branches guarding memory operations
// annotated with amdgpu.balance_waits, before waitcnt insertion analysis.
//
//===----------------------------------------------------------------------===//

#include "SIWaitcntPadding.h"
#include "AMDGPUWaitcntUtils.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineDomTreeUpdater.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachinePostDominators.h"
#include "llvm/Support/Debug.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "si-insert-waitcnts"

namespace {

[[maybe_unused]] void printIgnored(const MachineBasicBlock &Arm,
                                   StringRef Reason) {
  dbgs() << "Ignoring amdgpu-balance-waits in " << printMBBReference(Arm)
         << " of " << Arm.getParent()->getName() << ": " << Reason << '\n';
}

/// An edge that bypasses an annotated arm and needs padding.
struct PaddingEdge {
  /// The branch block.
  MachineBasicBlock *From;
  /// The block that From branches to instead of the arm.
  MachineBasicBlock *To;
  /// Pad inside To (before its terminators) instead of splitting From->To.
  bool PadInTo;
};

using PaddingEdges = SmallVector<PaddingEdge, 2>;

/// Return the edges bypassing \p Arm that must be padded to balance the counter
/// events of \p Arm, or std::nullopt if the CFG around \p Arm is unsupported.
std::optional<PaddingEdges> getCounterPaddingEdges(MachineBasicBlock &Arm,
                                                   MachineLoopInfo &MLI) {
  auto Reject = [&Arm](StringRef Reason) -> std::optional<PaddingEdges> {
    LLVM_DEBUG(printIgnored(Arm, Reason));
    return std::nullopt;
  };

  // Each predecessor of the arm must be a two-way branch that either skips
  // the arm and continues at the arm's single successor (a triangle):
  //
  //     Branch
  //      |   \
  //      |    Arm
  //      |   /
  //     Join
  //
  // or branches to a block with a single predecessor and the same successors
  // as the arm (a diamond):
  //
  //      Branch
  //      /   \
  //  Other    Arm
  //      \   /
  //       Join
  //
  // The arm may branch to several successors in the diamond case. This happens
  // when tail duplication copies the join into the arm, leaving Other as the
  // only predecessor of the original join. The arm may also have several such
  // predecessors when tail duplication copies the branch block. All bypassing
  // edges are then padded.
  if (Arm.isEHPad())
    return Reject("arm is an EH pad");
  if (Arm.pred_empty() || Arm.succ_empty())
    return Reject("arm lacks a predecessor or successor");
  SmallPtrSet<const MachineBasicBlock *, 4> Succs(llvm::from_range,
                                                  Arm.successors());
  if (Succs.size() != Arm.succ_size())
    return Reject("arm has duplicate successors");
  MachineBasicBlock *Join = Arm.getSingleSuccessor();

  auto HasArmSuccessors = [&](const MachineBasicBlock &MBB) {
    return MBB.succ_size() == Succs.size() &&
           all_of(MBB.successors(),
                  [&](const MachineBasicBlock *S) { return Succs.count(S); });
  };

  PaddingEdges Edges;
  SmallPtrSet<const MachineBasicBlock *, 4> Bypasses;
  for (MachineBasicBlock *Branch : Arm.predecessors()) {
    if (Branch == &Arm)
      return Reject("arm is a self-loop");
    if (Branch->succ_size() != 2)
      return Reject("branch does not have exactly two successors");
    MachineBasicBlock *Other = *Branch->succ_begin() != &Arm
                                   ? *Branch->succ_begin()
                                   : *std::next(Branch->succ_begin());
    if (Other == &Arm)
      return Reject("branch does not bypass the arm");
    if (Other->isEHPad())
      return Reject("bypassing block is an EH pad");

    if (Other == Join) {
      // Triangle: the edge Branch->Join must be split to hold the padding.
      if (!Branch->canSplitCriticalEdge(Join, &MLI))
        return Reject("branch-to-join edge cannot be split");
      Edges.push_back({Branch, Join, /*PadInTo=*/false});
      Bypasses.insert(Branch);
    } else if (Other->getSinglePredecessor() == Branch &&
               HasArmSuccessors(*Other)) {
      // Diamond: pad Other.
      Edges.push_back({Branch, Other, /*PadInTo=*/true});
      Bypasses.insert(Other);
    } else {
      return Reject("not a triangle or diamond");
    }
  }

  // With a single join, only the balanced paths may reach it, so that the
  // padding is not wasted on a join that other paths enter unbalanced anyway.
  if (Join && any_of(Join->predecessors(), [&](const MachineBasicBlock *P) {
        return P != &Arm && !Bypasses.count(P);
      }))
    return Reject("join has predecessors outside the triangle or diamond");
  return Edges;
}

} // end anonymous namespace

AMDGPU::CounterPaddingResult AMDGPU::expandCounterPaddingHints(
    MachineFunction &MF, MachineLoopInfo &MLI, MachineDominatorTree *MDT,
    MachinePostDominatorTree &PDT, const HardwareLimits &Limits) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo &TII = *ST.getInstrInfo();

  // In future this should encode the padding instruction, too, but for now
  // we only support `buffer_inv 0`.
  struct PaddingRequest {
    bool PadInTo;
    unsigned Count;
    DebugLoc DL;
  };
  // Keyed by the padded edge (From, To).
  MapVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, PaddingRequest>
      Requests;
  CounterPaddingResult Result;
  for (MachineBasicBlock &MBB : MF) {
    // The edges to pad only depend on the arm, so look them up lazily, once.
    std::optional<std::optional<PaddingEdges>> Edges;
    for (const MachineInstr &MI : MBB.instrs()) {
      if (!any_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
            return MMO->getFlags() & MOBalanceWaits;
          }))
        continue;
      // Each annotated instruction accounts for one padding event, so that the
      // padding follows however many instructions the access was lowered to.
      // For now only LOAD/VM counter events are balanced.
      if (!SIInstrInfo::usesVM_CNT(MI)) {
        LLVM_DEBUG(printIgnored(MBB, "access does not use the VM counter"));
        continue;
      }
      if (!Edges)
        Edges = getCounterPaddingEdges(MBB, MLI);
      if (!*Edges)
        continue;
      for (const PaddingEdge &E : **Edges) {
        auto [It, Inserted] = Requests.try_emplace(
            {E.From, E.To}, PaddingRequest{E.PadInTo, 1, MI.getDebugLoc()});
        if (!Inserted)
          ++It->second.Count;
      }
    }
  }

  MachineDomTreeUpdater MDTU(MDT, &PDT,
                             MachineDomTreeUpdater::UpdateStrategy::Eager);
  for (const auto &[Edge, R] : Requests) {
    auto [Branch, To] = Edge;
    MachineBasicBlock *PadBlock = To;
    if (!R.PadInTo) {
      MachineBasicBlock *PrevFallthrough = Branch->getNextNode();
      MachineBasicBlock::SplitCriticalEdgeAnalyses Analyses{};
      Analyses.MLI = &MLI;
      PadBlock = Branch->SplitCriticalEdge(To, Analyses, &MDTU);
      if (!PadBlock) {
        LLVM_DEBUG(
            printIgnored(*Branch, "failed to split branch-to-join edge"));
        continue;
      }
      // SplitCriticalEdge places the new block right after Branch. If the arm
      // was Branch's fallthrough, that turns the arm's path into a taken
      // branch (e.g. s_cbranch_execz becomes s_cbranch_execnz + s_branch), so
      // move the padding out of line instead and only make the bypassing path
      // jump. If the join was the fallthrough, the padding block simply falls
      // through to it and neither path gains a branch.
      if (PrevFallthrough != To && PadBlock != &MF.back()) {
        MachineBasicBlock *PadFallthrough = PadBlock->getNextNode();
        PadBlock->moveAfter(&MF.back());
        Branch->updateTerminator(PadBlock);
        PadBlock->updateTerminator(PadFallthrough);
      }
      Result.ChangedCFG = true;
    }
    // Padding beyond the counter's wait range can't relax any further waits.
    unsigned Count = std::min(R.Count, Limits.LoadcntMax - 1);
    if (Count != R.Count)
      LLVM_DEBUG(dbgs() << "Clamping padding of "
                        << printMBBReference(*PadBlock) << " from " << R.Count
                        << " to " << Count << '\n');
    auto InsertPt = PadBlock->getFirstTerminator();
    for (unsigned I = 0; I != Count; ++I)
      BuildMI(*PadBlock, InsertPt, R.DL, TII.get(AMDGPU::BUFFER_INV)).addImm(0);
    Result.Changed = true;
    LLVM_DEBUG(dbgs() << "Padded " << printMBBReference(*PadBlock) << " with "
                      << Count << " BUFFER_INV for amdgpu-balance-waits in "
                      << MF.getName() << '\n');
  }
  return Result;
}
