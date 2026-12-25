/-
  EurekaQuant — Compile-Time Axiom & Completeness Audit

  Mechanically inspects EVERY public core EUQ theorem in `EurekaQuant.Hadamard`,
  `EurekaQuant.QuantBit`, and `EurekaQuant.EuqCartridge` at `lake build` time via
  `Lean.collectAxioms`, asserting:
    - Every declared theorem resolves to `.thmInfo` in the compiled environment.
    - ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms.
    - Only Lean's standard core axioms (`propext`, `Classical.choice`, `Quot.sound`).
-/
import Lean
import EurekaQuant.Hadamard
import EurekaQuant.QuantBit
import EurekaQuant.EuqCartridge

namespace EurekaQuant.Audit

open Lean Lean.Elab.Command

def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

def verifiedTheoremNames : List Name :=
  [
    -- EurekaQuant.Hadamard (9 core theorems)
    `EurekaQuant.Hadamard.hadamard_symm,
    `EurekaQuant.Hadamard.hadamard_sq,
    `EurekaQuant.Hadamard.hadamard_involution,
    `EurekaQuant.Hadamard.hadamard_dot_inv,
    `EurekaQuant.Hadamard.butterflyStage_comm,
    `EurekaQuant.Hadamard.applyStages_stage_comm,
    `EurekaQuant.Hadamard.applyStages_append_comm,
    `EurekaQuant.Hadamard.applyStages_range_eq_H,
    `EurekaQuant.Hadamard.hadamard_factor_equiv,

    -- EurekaQuant.QuantBit (13 core theorems)
    `EurekaQuant.QuantBit.pack_unpack_e2m1x2,
    `EurekaQuant.QuantBit.unpack_pack_e2m1x2,
    `EurekaQuant.QuantBit.pack_unpack_dp4a,
    `EurekaQuant.QuantBit.unpack_pack_dp4a,
    `EurekaQuant.QuantBit.ue4m3_nan_zero,
    `EurekaQuant.QuantBit.ue4m3_zero,
    `EurekaQuant.QuantBit.ue4m3_pos,
    `EurekaQuant.QuantBit.ue4m3_strict_mono,
    `EurekaQuant.QuantBit.ue4m3_mono,
    `EurekaQuant.QuantBit.e2m1_sign_symm,
    `EurekaQuant.QuantBit.e2m1_pos_strict_mono,
    `EurekaQuant.QuantBit.e2m1_nonzero_injective,
    `EurekaQuant.QuantBit.e2m1_bounds,

    -- EurekaQuant.EuqCartridge (4 core theorems)
    `EurekaQuant.EuqCartridge.euq_block_q8_1_48b_layout,
    `EurekaQuant.EuqCartridge.euq_fwht_norm_and_involutive,
    `EurekaQuant.EuqCartridge.euq_cartridge_contiguous_partition,
    `EurekaQuant.EuqCartridge.euq_llm_split_plane_256b_partition
  ]

#eval show Lean.Elab.Command.CommandElabM Unit from do
  let env ← getEnv
  for nm in verifiedTheoremNames do
    match env.find? nm with
    | some (.thmInfo _) => pure ()
    | some _ => throwError s!"Declaration {nm} is not a theorem"
    | none => throwError s!"Missing theorem {nm}"
    let used ← liftCoreM <| Lean.collectAxioms nm
    for ax in used do
      if !allowedAxioms.contains ax then
        throwError s!"Disallowed axiom {ax} in theorem {nm}"
  IO.println s!"EurekaQuant Lean 4.37.1 audit PASS: {verifiedTheoremNames.length} theorems verified (0 sorry, 0 custom axioms, 0 ofReduceBool)"

end EurekaQuant.Audit
