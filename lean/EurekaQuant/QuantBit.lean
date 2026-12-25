/-
  EurekaQuant Formal Proof Core — Core Bit-Codec Invariants (E2M1, UE4M3FN, DP4A)
  Machine-checked Lean 4 stdlib proofs using kernel-checked `grind`, `decide`, and `omega`
  matching `src/euq_imix.c` and `src/euq_llm.c`:
  1. OCP FP4 E2M1x2 nibble packing/unpacking exact bijection
  2. 4-byte Q8_1 / DP4A word packing/unpacking exact bijection
  3. FP8 UE4M3FN positive scale decoding: NaN/zero sentinels, positivity & strict monotonicity
     on `0x01..0x7E` (certifying binary-search & tick-neighborhood ordering in `src/euq_imix.c`)
  4. FP4 E2M1 exact sign symmetry, positive monotonicity, canonical injectivity & value bounds
-/
import Std
set_option maxHeartbeats 2500000
set_option maxRecDepth 10000

namespace EurekaQuant.QuantBit

-- Reduce packed bit-vector identities to individual bit positions.
local macro "prove_packed_bits" : tactic =>
  `(tactic| (apply BitVec.eq_of_getLsbD_eq <;> intro i hi <;>
    simp only [BitVec.zeroExtend, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb'] <;> grind))

/-- Pack two 4-bit E2M1 FP4 nibbles `(lo, hi)` into a single packed byte. -/
def packE2M1x2 (lo hi : BitVec 4) : BitVec 8 :=
  (hi.zeroExtend 8 <<< 4) ||| lo.zeroExtend 8

/-- Unpack a packed byte into `(lo, hi)` E2M1 nibbles. -/
def unpackE2M1x2 (b : BitVec 8) : BitVec 4 × BitVec 4 :=
  (b.extractLsb' 0 4, b.extractLsb' 4 4)

/-- Exact round-trip bijection: `pack (unpack b) = b`. -/
theorem pack_unpack_e2m1x2 (b : BitVec 8) :
    packE2M1x2 (unpackE2M1x2 b).1 (unpackE2M1x2 b).2 = b := by
  unfold packE2M1x2 unpackE2M1x2
  prove_packed_bits

/-- Exact round-trip bijection: `unpack (pack lo hi) = (lo, hi)`. -/
theorem unpack_pack_e2m1x2 (lo hi : BitVec 4) :
    unpackE2M1x2 (packE2M1x2 lo hi) = (lo, hi) := by
  unfold packE2M1x2 unpackE2M1x2
  apply Prod.ext <;> prove_packed_bits

/-- Pack four 8-bit signed bytes into a 32-bit `dp4a` word. -/
def packDP4A (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  b0.zeroExtend 32 |||
  (b1.zeroExtend 32 <<< 8) |||
  (b2.zeroExtend 32 <<< 16) |||
  (b3.zeroExtend 32 <<< 24)

/-- Unpack a 32-bit `dp4a` word into its 4 bytes. -/
def unpackDP4A (w : BitVec 32) : BitVec 8 × BitVec 8 × BitVec 8 × BitVec 8 :=
  (w.extractLsb' 0 8, w.extractLsb' 8 8, w.extractLsb' 16 8, w.extractLsb' 24 8)

theorem pack_unpack_dp4a (w : BitVec 32) :
    let (b0, b1, b2, b3) := unpackDP4A w
    packDP4A b0 b1 b2 b3 = w := by
  unfold packDP4A unpackDP4A
  prove_packed_bits

theorem unpack_pack_dp4a (b0 b1 b2 b3 : BitVec 8) :
    unpackDP4A (packDP4A b0 b1 b2 b3) = (b0, b1, b2, b3) := by
  unfold packDP4A unpackDP4A
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> prove_packed_bits

/-- Exact scaled integer value of positive IEEE FP8 E4M3FN byte `c ∈ 0x00..0x7F` in units of `2^-9`
    (`ue4m3Decode c = value(c) * 512`, matching `euq_e4m3_to_f32` in `src/euq_imix.c`).
    - NaN sentinel (`0x7F`): guarded to `0`
    - Subnormal (`exp = 0`): `man` (range `0..7`, representing `0..7/512`)
    - Normal (`exp > 0`): `(8 + man) << (exp - 1)` (at `0x7E`: `14 << 14 = 229376 = 448 * 512`). -/
def ue4m3Decode (c : BitVec 8) : BitVec 32 :=
  if c == 0x7F#8 then
    0#32
  else
    let exp := (c >>> 3) &&& 0x0F#8
    let man := (c &&& 0x07#8).zeroExtend 32
    if exp == 0#8 then
      man
    else
      let shift := (exp - 1#8).zeroExtend 32
      (8#32 + man) <<< shift

/-- UE4M3FN NaN sentinel `0x7F` maps cleanly to `0`. -/
theorem ue4m3_nan_zero : ue4m3Decode 0x7F#8 = 0#32 := by
  decide

/-- UE4M3FN zero code `0x00` maps to `0`. -/
theorem ue4m3_zero : ue4m3Decode 0x00#8 = 0#32 := by
  decide

private theorem scaleStep : ∀ i : Fin 126,
    (ue4m3Decode (BitVec.ofNat 8 i.val)).toNat <
    (ue4m3Decode (BitVec.ofNat 8 (i.val + 1))).toNat := by decide

private theorem scaleRise (i j : Nat) (hlt : i < j) (hmax : j ≤ 126) :
    (ue4m3Decode (BitVec.ofNat 8 i)).toNat <
    (ue4m3Decode (BitVec.ofNat 8 j)).toNat := by
  induction j with
  | zero => omega
  | succ j ih =>
    have step := scaleStep ⟨j, by omega⟩
    by_cases he : i = j
    · subst i
      exact step
    · exact Nat.lt_trans (ih (by omega) (by omega)) step

private theorem scaleLt (a b : BitVec 8) (h : a < b) (hb : b ≤ 0x7E#8) :
    ue4m3Decode a < ue4m3Decode b := by
  have h1 : a.toNat < b.toNat := h
  have h2 : b.toNat ≤ 126 := hb
  have h3 := scaleRise _ _ h1 h2
  rw [BitVec.ofNat_toNat, BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.setWidth_eq] at h3
  exact h3

/-- UE4M3FN positivity: every non-zero positive scale `c ∈ 0x01..0x7E` decodes strictly `> 0`. -/
theorem ue4m3_pos (c : BitVec 8) (h1 : c ≠ 0#8) (h2 : c ≤ 0x7E#8) :
    ue4m3Decode c > 0#32 := by
  have hne : c.toNat ≠ (0#8).toNat := fun h => h1 (BitVec.eq_of_toNat_eq h)
  have hp := scaleLt 0#8 c (Nat.pos_of_ne_zero hne) h2
  rw [ue4m3_zero] at hp
  exact hp

/-- UE4M3FN strict monotonicity on `0x01..0x7E` (guarantees binary-search & rounding order). -/
theorem ue4m3_strict_mono (a b : BitVec 8)
    (ha : 0x01#8 ≤ a) (hb : b ≤ 0x7E#8) (hab : a < b) :
    ue4m3Decode a < ue4m3Decode b := by
  have _ := ha
  exact scaleLt a b hab hb

/-- UE4M3FN monotonicity on `0x01..0x7E`. -/
theorem ue4m3_mono (a b : BitVec 8)
    (ha : 0x01#8 ≤ a) (hb : b ≤ 0x7E#8) (hab : a ≤ b) :
    ue4m3Decode a ≤ ue4m3Decode b := by
  by_cases h : a = b
  · subst b
    exact Nat.le_refl _
  · have hn : a.toNat ≠ b.toNat := fun e => h (BitVec.eq_of_toNat_eq e)
    exact Nat.le_of_lt (ue4m3_strict_mono a b ha hb (Nat.lt_of_le_of_ne hab hn))

/-- Exact integer decoder for all 16 OCP FP4 E2M1 nibbles scaled by 2×:
    `mag ∈ 0..7 ↦ {0, 1, 2, 3, 4, 6, 8, 12}` with sign bit 3 (matching `EUQ_TABLE_E2M1` in
    `src/euq_llm.c` and `src/euq_imix.c`). Both `+0` (`0x0`) and `-0` (`0x8`) decode to `0`. -/
def e2m1DecodeTwice (n : BitVec 4) : Int :=
  let mag := (n &&& 7#4).toNat
  let v : Int :=
    match mag with
    | 0 => 0
    | 1 => 1
    | 2 => 2
    | 3 => 3
    | 4 => 4
    | 5 => 6
    | 6 => 8
    | _ => 12
  if (n &&& 8#4) != 0#4 then -v else v

/-- E2M1 exact sign symmetry across all 16 nibbles: flipping bit 3 negates the decoded value. -/
theorem e2m1_sign_symm (n : BitVec 4) :
    e2m1DecodeTwice (n ^^^ 8#4) = -(e2m1DecodeTwice n) := by
  revert n
  decide

/-- E2M1 strict monotonicity over positive nibbles `0..7` (`0 < 1 < 2 < 3 < 4 < 6 < 8 < 12`). -/
theorem e2m1_pos_strict_mono (a b : BitVec 4) (hb : b ≤ 7#4) (hab : a < b) :
    e2m1DecodeTwice a < e2m1DecodeTwice b := by
  revert a b
  decide

/-- E2M1 bijection (injectivity) on all 15 canonical non-`-0` nibbles (`n ≠ 8#4`). -/
theorem e2m1_nonzero_injective (a b : BitVec 4)
    (ha : a ≠ 8#4) (hb : b ≠ 8#4)
    (heq : e2m1DecodeTwice a = e2m1DecodeTwice b) : a = b := by
  revert a b
  decide

/-- E2M1 exact value range `[-12, 12]` (representing `[-6.0, +6.0]` in `0.5` units). -/
theorem e2m1_bounds (n : BitVec 4) :
    -12 ≤ e2m1DecodeTwice n ∧ e2m1DecodeTwice n ≤ 12 := by
  revert n
  decide

end EurekaQuant.QuantBit
