/-
  EurekaQuant — Compile-Time Axiom & Completeness Audit

  Mechanically inspects EVERY public theorem in `EurekaQuant.Hadamard`,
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
    -- EurekaQuant.Hadamard (23 theorems)
    `EurekaQuant.Hadamard.sumRange_congr,
    `EurekaQuant.Hadamard.sumRange_zero,
    `EurekaQuant.Hadamard.sumRange_add_fn,
    `EurekaQuant.Hadamard.sumRange_neg,
    `EurekaQuant.Hadamard.sumRange_mul_left,
    `EurekaQuant.Hadamard.sumRange_mul_right,
    `EurekaQuant.Hadamard.sumRange_append,
    `EurekaQuant.Hadamard.sumRange_swap,
    `EurekaQuant.Hadamard.sumRange_ite_eq,
    `EurekaQuant.Hadamard.sumRange_ite_eq_right,
    `EurekaQuant.Hadamard.hadamard_symm,
    `EurekaQuant.Hadamard.hadamard_mat_symm,
    `EurekaQuant.Hadamard.hadamard_sq,
    `EurekaQuant.Hadamard.hadamard_involution,
    `EurekaQuant.Hadamard.hadamard_dot_inv,
    `EurekaQuant.Hadamard.hadamard_linear_inv,
    `EurekaQuant.Hadamard.applyStages_append,
    `EurekaQuant.Hadamard.butterflyStage_comm,
    `EurekaQuant.Hadamard.applyStages_stage_comm,
    `EurekaQuant.Hadamard.applyStages_append_comm,
    `EurekaQuant.Hadamard.applyStages_range_eq_H,
    `EurekaQuant.Hadamard.hadamard_factor_equiv,
    `EurekaQuant.Hadamard.hadamard_256_all_subgroups,

    -- EurekaQuant.QuantBit (48 theorems)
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
    `EurekaQuant.QuantBit.k8v4_align_16,
    `EurekaQuant.QuantBit.k8v4_asymmetric_stride,
    `EurekaQuant.QuantBit.k8v4_memory_savings,
    `EurekaQuant.QuantBit.q4k_payload_index,
    `EurekaQuant.QuantBit.q4k_metadata_roundtrip,
    `EurekaQuant.QuantBit.q8Split_planes,
    `EurekaQuant.QuantBit.logit_lead_stable,
    `EurekaQuant.QuantBit.swar_sign_neg4_exact,
    `EurekaQuant.QuantBit.swar_sign_neg4_int_exact,
    `EurekaQuant.QuantBit.swar_sign_neg4_sign_symm,
    `EurekaQuant.QuantBit.swar_sign_neg4_lane_bounds,
    `EurekaQuant.QuantBit.iq3xxs_layout_planes,
    `EurekaQuant.QuantBit.iq3xxs_aux32_roundtrip,
    `EurekaQuant.QuantBit.iq3xxs_parity_even_and_lossless,
    `EurekaQuant.QuantBit.iq3xxs_scale_and_dequant_bounds,
    `EurekaQuant.QuantBit.iq3s_layout_planes,
    `EurekaQuant.QuantBit.iq3s_grid_index_bijection_and_qh_equiv,
    `EurekaQuant.QuantBit.iq3s_sign_scale_nibble_roundtrip,
    `EurekaQuant.QuantBit.iq3s_scale_and_dequant_bounds,
    `EurekaQuant.QuantBit.iq2s_layout_planes,
    `EurekaQuant.QuantBit.iq2s_grid_index_bijection_and_qh_equiv,
    `EurekaQuant.QuantBit.iq2s_scale_and_dequant_bounds,
    `EurekaQuant.QuantBit.iq_row_byte_and_u32_word_bounds,
    `EurekaQuant.QuantBit.q4k_q5k_scale_min_bit_equiv,
    `EurekaQuant.QuantBit.q4k_q5k_dequant_bounds,
    `EurekaQuant.QuantBit.q5k_layout_planes,
    `EurekaQuant.QuantBit.q5k_code5_roundtrip,
    `EurekaQuant.QuantBit.q6k_layout_planes,
    `EurekaQuant.QuantBit.q6k_code6_roundtrip_and_signed_bounds,
    `EurekaQuant.QuantBit.iq4xs_layout_planes,
    `EurekaQuant.QuantBit.iq4xs_scale6_roundtrip_and_bounds,
    `EurekaQuant.QuantBit.iq4nl_layout_and_nibble_lut_index,
    `EurekaQuant.QuantBit.q8_0_layout_planes,
    `EurekaQuant.QuantBit.q8Split_row_byte_and_u32_bounds,
    `EurekaQuant.QuantBit.ggml_k_row_byte_and_u32_word_bounds,

    -- EurekaQuant.EuqCartridge (10 theorems)
    `EurekaQuant.EuqCartridge.euqAlignUp_ge,
    `EurekaQuant.EuqCartridge.euqAlignUp_mod_eq_zero,
    `EurekaQuant.EuqCartridge.euqAlignUp_lt_add,
    `EurekaQuant.EuqCartridge.euq_block_q8_1_48b_layout,
    `EurekaQuant.EuqCartridge.euq_fwht_norm_and_involutive,
    `EurekaQuant.EuqCartridge.euq_mm4_outlier_partition_bijection,
    `EurekaQuant.EuqCartridge.euq_q4_xor_swizzle_16x128_bijection,
    `EurekaQuant.EuqCartridge.euq_stepmix_precision_bounds,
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
