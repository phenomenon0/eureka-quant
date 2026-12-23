/-
  EurekaQuant Formal Proof Core — Bit-Exact Quantization Codecs & K8V4 Asymmetric Stride Proofs
  Uses the kernel-checkable tactics `grind`, `decide` and `omega`:
  1. E2M1x2 nibble packing/unpacking exact bijection
  2. Q8_0 4-byte DP4A pack/unpack bijection
  3. UE4M3FN positive scale decoding: positivity & strict monotonicity on `0x01..0x7E`
  4. K8V4 asymmetric stride identity:
     `k_bytes = n_heads_ctx * 272`, `v_bytes = n_heads_ctx * 144`
     `(((k_bytes >>> 4) / 17) * 9) <<< 4 = v_bytes` AND 16-byte alignment (`% 16 = 0`)
-/
import Std
set_option maxHeartbeats 2500000
set_option maxRecDepth 10000

namespace EurekaQuant.QuantBit

-- Reduce both codecs to bit positions without trusting native evaluation.
local macro "prove_packed_bits" : tactic =>
  `(tactic| (apply BitVec.eq_of_getLsbD_eq <;> intro i hi <;>
    simp only [BitVec.zeroExtend, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb'] <;> grind))

/-- Pack two 4-bit E2M1 FP4 nibbles `(lo, hi)` into a single `.reg .b8` byte. -/
def packE2M1x2 (lo hi : BitVec 4) : BitVec 8 :=
  (hi.zeroExtend 8 <<< 4) ||| lo.zeroExtend 8

/-- Unpack a `.reg .b8` byte into `(lo, hi)` E2M1 nibbles. -/
def unpackE2M1x2 (b : BitVec 8) : BitVec 4 × BitVec 4 :=
  (b.extractLsb' 0 4, b.extractLsb' 4 4)

/-- Exact round-trip bijection: `pack (unpack b) = b` proved by inspecting individual bits. -/
theorem pack_unpack_e2m1x2 (b : BitVec 8) :
    packE2M1x2 (unpackE2M1x2 b).1 (unpackE2M1x2 b).2 = b := by
  unfold packE2M1x2 unpackE2M1x2
  prove_packed_bits

/-- Exact round-trip bijection: `unpack (pack lo hi) = (lo, hi)` proved by inspecting individual bits. -/
theorem unpack_pack_e2m1x2 (lo hi : BitVec 4) :
    unpackE2M1x2 (packE2M1x2 lo hi) = (lo, hi) := by
  unfold packE2M1x2 unpackE2M1x2
  apply Prod.ext <;> prove_packed_bits

/-- Pack four 8-bit Q8_0 signed bytes into a 32-bit `dp4a` / `OpSDot` word. -/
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

/-- Exact scaled integer value of positive IEEE E4M3FN byte `c ∈ 0x00..0x7F` in units of `2^-9`
    (`ue4m3Decode c = value(c) * 512`, matching `llb_qwen4.cuh:522` & `emit_cuda.py:84` where
    `kf_ue4m3_half(x) = ue4m3Decode(x) / 1024.0f`).
    - NaN sentinel (`0x7F`): guarded to `0` (matching CUDA `if (x == 0u || x == 0x7Fu) return 0.0f;`)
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

/-- UE4M3FN NaN sentinel `0x7F` maps cleanly to `0` (matching CUDA `q4_ue4m3_half`). -/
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
  have _ := ha  -- The helper also covers zero.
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

/-- Exact integer decoder for all 16 IEEE FP4 E2M1 nibbles scaled by 2×:
    `mag ∈ 0..7 ↦ {0, 1, 2, 3, 4, 6, 8, 12}` with sign bit 3 (matching CUDA `kf_fp4_lut4`
    and Vulkan `kf_e2m1_x2`). Both `+0` (`0x0`) and `-0` (`0x8`) decode to `0`. -/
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

/-- K8V4 16-byte alignment check using the mask/modulus identity: `272 = 17 * 16` and `144 = 9 * 16` are always 16B-aligned. -/
theorem k8v4_align_16 (n_heads_ctx : BitVec 64) :
    let k_bytes := n_heads_ctx * 272#64
    let v_bytes := n_heads_ctx * 144#64
    (k_bytes &&& 15#64 = 0#64) ∧ (v_bytes &&& 15#64 = 0#64) := by
  have mask (p r : Nat) : p &&& (2^r - 1) = p % 2^r := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp [Nat.testBit_mod_two_pow]
  refine ⟨?_, ?_⟩ <;> apply BitVec.eq_of_toNat_eq <;>
    simp only [BitVec.toNat_and, BitVec.toNat_mul, BitVec.toNat_ofNat] <;>
    rw [show 15 % 2^64 = 2^4 - 1 from rfl, mask] <;>
    omega

/-- K8V4 Asymmetric Stride Identity (exact 64-bit bitvector theorem):
    For all `n_heads_ctx < 2^28`, with `k_bytes = n_heads_ctx * 272` (`Q8_0` K head = 272 B)
    and `v_bytes = n_heads_ctx * 144` (`NVFP4-G16` V head = 144 B):
    1. `(((k_bytes >>> 4) / 17) * 9) <<< 4 = v_bytes`
    2. `k_bytes % 16 = 0`
    3. `v_bytes % 16 = 0`
    Certifies exact asymmetric K/V pointer indexing with zero overflow and 16B vector alignment! -/
theorem k8v4_asymmetric_stride (n_heads_ctx : BitVec 64) (h : n_heads_ctx < (1#64 <<< 28)) :
    let k_bytes := n_heads_ctx * 272#64
    let v_bytes := n_heads_ctx * 144#64
    ((((k_bytes >>> 4) / 17#64) * 9#64) <<< 4) = v_bytes ∧
    (k_bytes % 16#64 = 0#64) ∧
    (v_bytes % 16#64 = 0#64) := by
  have hn : n_heads_ctx.toNat < 2 ^ 28 := by
    have hlt : n_heads_ctx.toNat < ((1#64 <<< 28) : BitVec 64).toNat := h
    simpa using hlt
  have hk_nat : (n_heads_ctx * 272#64).toNat = n_heads_ctx.toNat * 272 := by
    simp only [BitVec.toNat_mul, BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by omega)
  have hv_nat : (n_heads_ctx * 144#64).toNat = n_heads_ctx.toNat * 144 := by
    simp only [BitVec.toNat_mul, BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by omega)
  refine ⟨?_, ?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_shiftLeft, BitVec.toNat_mul, BitVec.toNat_udiv,
               BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, hk_nat, hv_nat,
               Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
    have h17 : 17 % 2 ^ 64 = 17 := by decide
    have h9  : 9 % 2 ^ 64 = 9 := by decide
    rw [h17, h9]
    have hstep1 : n_heads_ctx.toNat * 272 / 2 ^ 4 = n_heads_ctx.toNat * 17 := by omega
    rw [hstep1]
    have hstep2 : n_heads_ctx.toNat * 17 / 17 = n_heads_ctx.toNat := by omega
    rw [hstep2]
    have hstep3 : (n_heads_ctx.toNat * 9) % 2 ^ 64 = n_heads_ctx.toNat * 9 :=
      Nat.mod_eq_of_lt (by omega)
    rw [hstep3]
    have hstep4 : n_heads_ctx.toNat * 9 * 2 ^ 4 = n_heads_ctx.toNat * 144 := by omega
    rw [hstep4]
    exact Nat.mod_eq_of_lt (by omega)
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_umod, BitVec.toNat_ofNat, hk_nat]
    have h16 : 16 % 2 ^ 64 = 16 := by decide
    rw [h16]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_umod, BitVec.toNat_ofNat, hv_nat]
    have h16 : 16 % 2 ^ 64 = 16 := by decide
    rw [h16]
    omega

/-- K8V4 Compression Ratio bound: `416 B/head` saves `-23.5%` vs `Q8_0` (`544 B/head`) and `-59.4%` vs `F16` (`1024 B/head`). -/
theorem k8v4_memory_savings :
    (272 + 144 = 416) ∧
    (416 * 1000 < 544 * 765) ∧
    (416 * 1000 < 1024 * 407) := by
  omega

/-- A Q4_K superblock stores 256 codes in bytes 16..143. The selector
    reconstructs a value index from the byte position and the nibble plane. -/
theorem q4k_payload_index (j : Nat) (hj : j < 256) :
    let group := j / 32
    let offset := group / 2 * 32 + j % 32
    16 + offset < 144 ∧
    offset / 32 * 64 + group % 2 * 32 + offset % 32 = j := by
  dsimp only
  omega

/-- Each pair of groups shares two bytes with the upper two bits of
    the second scale/min and one extra byte holding both low nibbles. -/
theorem q4k_metadata_roundtrip (a b c d : Nat)
    (ha : a < 64) (hb : b < 64) (hc : c < 64) (hd : d < 64) :
    let x := a + (c / 16) * 64
    let y := b + (d / 16) * 64
    let z := c % 16 + (d % 16) * 16
    x < 256 ∧ y < 256 ∧ z < 256 ∧
    x % 64 = a ∧ y % 64 = b ∧
    z % 16 + (x / 64) * 16 = c ∧ z / 16 + (y / 64) * 16 = d := by
  dsimp only
  omega

/-- Format 101 packs all 32-byte code vectors before the half scales.
    The two bytes of each scale lie outside every code vector and inside its row. -/
theorem q8Split_planes (blocks i j : Nat) (hi : i < blocks) (hj : j < 32) :
    i * 32 + j < blocks * 32 ∧
    i * 32 + (blocks * 32 - i * 32 + i * 2) = blocks * 32 + i * 2 ∧
    blocks * 32 + i * 2 + 1 < blocks * 34 := by
  omega

/-- In common fixed-point units a reference lead greater than twice the
    per-score error bound survives perturbation. This assumes a common input
    history and a supplied bound. It does not bound floating-point error. -/
theorem logit_lead_stable (a b a' b' error : Int)
    (lead : b + 2 * error < a) (ha : a - error ≤ a') (hb : b' ≤ b + error) :
    b' < a' := by
  omega

/-! ### Borrow-Free SWAR 4-Byte Sign Negation (`IQ3_XXS`, `IQ3_S`, `IQ2_S`) -/

/-- Borrow-free SWAR 4-byte two's-complement negation of byte `k` iff `(sign4 >>> k) &&& 1 = 1`
    (bit-exact match to `_kernel_ir_lower.py:_emit_swar_fn` and `kernel_ir.py:swar_sign_neg4_py`). -/
def swarSignNeg4 (g : BitVec 32) (sign4 : BitVec 4) : BitVec 32 :=
  let s4 := sign4.zeroExtend 32
  let m4 := (s4 &&& 1#32) |||
            ((s4 &&& 2#32) <<< 7) |||
            ((s4 &&& 4#32) <<< 14) |||
            ((s4 &&& 8#32) <<< 21)
  let inv := g ^^^ (m4 * 0xFF#32)
  ((inv &&& 0x7F7F7F7F#32) + m4) ^^^ (inv &&& 0x80808080#32)

private theorem swarNegByte_eq_neg (b : BitVec 8) (neg : Bool) :
    (((b ^^^ if neg then 0xFF#8 else 0#8) &&& 0x7F#8) + (if neg then 1#8 else 0#8)) ^^^
      ((b ^^^ if neg then 0xFF#8 else 0#8) &&& 0x80#8) =
      if neg then -b else b := by
  revert b neg
  decide

private theorem swarNegByte_toInt (b : BitVec 8) (neg : Bool) (hb : b.toNat ≤ 127) :
    (if neg then -b else b).toInt = if neg then -(Int.ofNat b.toNat) else Int.ofNat b.toNat := by
  revert b neg hb
  decide

private theorem packDP4A_toNat (b0 b1 b2 b3 : BitVec 8) :
    (packDP4A b0 b1 b2 b3).toNat =
      b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 := by
  have h0 : b0.toNat < 256 := b0.isLt
  have h1 : b1.toNat < 256 := b1.isLt
  have h2 : b2.toNat < 256 := b2.isLt
  have h3 : b3.toNat < 256 := b3.isLt
  have hpack : packDP4A b0 b1 b2 b3 = BitVec.ofNat 32
      (b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have hbv : (b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216).testBit i =
        (if i < 8 then b0.getLsbD i
         else if i < 16 then b1.getLsbD (i - 8)
         else if i < 24 then b2.getLsbD (i - 16)
         else b3.getLsbD (i - 24)) := by
      have hdiv : ∀ (q r k : Nat), r < 256 →
          (r + q * 256).testBit k = if k < 8 then r.testBit k else q.testBit (k - 8) := by
        intro q r k hr
        by_cases hk : k < 8
        · simp only [hk, ↓reduceIte, Nat.testBit, Nat.shiftRight_eq_div_pow]
          have hpow : 2 ^ k ∣ 256 := by
            have : k ≤ 8 := by omega
            exact Nat.pow_dvd_pow 2 this
          rcases hpow with ⟨m, hm⟩
          have hmpos : 2 ^ k > 0 := Nat.two_pow_pos k
          have h1 : (r + q * 256) / 2 ^ k = r / 2 ^ k + q * m := by
            rw [hm, ← Nat.mul_assoc, Nat.mul_comm q (2 ^ k), Nat.mul_assoc]
            exact Nat.add_mul_div_left r (q * m) hmpos
          rw [h1]
          have hm2 : 2 ∣ m := by
            have hdvd : 2 ^ (k + 1) ∣ 2 ^ 8 := Nat.pow_dvd_pow 2 (by omega)
            rw [Nat.pow_succ] at hdvd
            rcases hdvd with ⟨t, ht⟩
            refine ⟨t, Nat.eq_of_mul_eq_mul_left hmpos ?_⟩
            have h256 : (2 : Nat) ^ 8 = 256 := by decide
            rw [← hm, ← h256, ht, Nat.mul_assoc]
          rcases hm2 with ⟨t, rfl⟩
          have hmod : (r / 2 ^ k + q * (2 * t)) % 2 = (r / 2 ^ k) % 2 := by
            rw [Nat.mul_left_comm q 2 t]
            omega
          rw [Nat.and_comm 1, Nat.and_comm 1, Nat.and_one_is_mod, Nat.and_one_is_mod, hmod]
        · simp only [hk, ↓reduceIte, Nat.testBit, Nat.shiftRight_eq_div_pow]
          have hdiv2 : (r + q * 256) / 2 ^ k = q / 2 ^ (k - 8) := by
            have hk8 : k = 8 + (k - 8) := by omega
            calc
              (r + q * 256) / 2 ^ k = (r + q * 256) / (2 ^ 8 * 2 ^ (k - 8)) := by
                rw [← Nat.pow_add, ← hk8]
              _ = (r + q * 256) / 2 ^ 8 / 2 ^ (k - 8) := by
                rw [Nat.div_div_eq_div_mul]
              _ = q / 2 ^ (k - 8) := by
                have h256 : (2 : Nat) ^ 8 = 256 := by decide
                rw [h256, show (r + q * 256) / 256 = q by omega]
          rw [hdiv2]
      have hA : b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 =
          b0.toNat + (b1.toNat + (b2.toNat + b3.toNat * 256) * 256) * 256 := by omega
      rw [hA, hdiv _ _ _ h0]
      by_cases hi8 : i < 8
      · simp [hi8, BitVec.getLsbD]
      · simp only [hi8, ↓reduceIte]
        rw [hdiv _ _ _ h1]
        by_cases hi16 : i < 16
        · have hi16' : i - 8 < 8 := by omega
          simp [hi16, hi16', BitVec.getLsbD]
        · have hi16' : ¬(i - 8 < 8) := by omega
          simp only [hi16, hi16', ↓reduceIte]
          rw [hdiv _ _ _ h2]
          by_cases hi24 : i < 24
          · have hsub : i - 8 - 8 = i - 16 := by omega
            have hi24' : i - 16 < 8 := by omega
            rw [hsub]
            simp [hi24, hi24', BitVec.getLsbD]
          · have hsub1 : i - 8 - 8 = i - 16 := by omega
            have hi24' : ¬(i - 16 < 8) := by omega
            have hsub2 : i - 16 - 8 = i - 24 := by omega
            rw [hsub1]
            simp [hi24, hi24', hsub2, BitVec.getLsbD]
    unfold packDP4A
    simp only [BitVec.getLsbD_ofNat, hi, decide_true, Bool.true_and, hbv,
               BitVec.zeroExtend, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
               BitVec.getLsbD_setWidth]
    grind
  rw [hpack, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt (by omega)

private theorem packDP4A_xor (a0 a1 a2 a3 c0 c1 c2 c3 : BitVec 8) :
    packDP4A a0 a1 a2 a3 ^^^ packDP4A c0 c1 c2 c3 =
      packDP4A (a0 ^^^ c0) (a1 ^^^ c1) (a2 ^^^ c2) (a3 ^^^ c3) := by
  unfold packDP4A
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.zeroExtend, BitVec.getLsbD_xor, BitVec.getLsbD_or,
             BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
  grind

private theorem packDP4A_and (a0 a1 a2 a3 c0 c1 c2 c3 : BitVec 8) :
    packDP4A a0 a1 a2 a3 &&& packDP4A c0 c1 c2 c3 =
      packDP4A (a0 &&& c0) (a1 &&& c1) (a2 &&& c2) (a3 &&& c3) := by
  unfold packDP4A
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.zeroExtend, BitVec.getLsbD_and, BitVec.getLsbD_or,
             BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
  grind

private theorem packDP4A_add_no_carry (a0 a1 a2 a3 c0 c1 c2 c3 : BitVec 8)
    (h0 : a0.toNat + c0.toNat < 256) (h1 : a1.toNat + c1.toNat < 256)
    (h2 : a2.toNat + c2.toNat < 256) (h3 : a3.toNat + c3.toNat < 256) :
    packDP4A a0 a1 a2 a3 + packDP4A c0 c1 c2 c3 =
      packDP4A (a0 + c0) (a1 + c1) (a2 + c2) (a3 + c3) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_add, packDP4A_toNat, packDP4A_toNat, packDP4A_toNat]
  have ha0 : (a0 + c0).toNat = a0.toNat + c0.toNat := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt h0
  have ha1 : (a1 + c1).toNat = a1.toNat + c1.toNat := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt h1
  have ha2 : (a2 + c2).toNat = a2.toNat + c2.toNat := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt h2
  have ha3 : (a3 + c3).toNat = a3.toNat + c3.toNat := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt h3
  rw [ha0, ha1, ha2, ha3, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem swar_m4_pack (sign4 : BitVec 4) :
    let s4 := sign4.zeroExtend 32
    let m4 := (s4 &&& 1#32) ||| ((s4 &&& 2#32) <<< 7) |||
              ((s4 &&& 4#32) <<< 14) ||| ((s4 &&& 8#32) <<< 21)
    m4 = packDP4A (if sign4.getLsbD 0 then 1#8 else 0#8)
                  (if sign4.getLsbD 1 then 1#8 else 0#8)
                  (if sign4.getLsbD 2 then 1#8 else 0#8)
                  (if sign4.getLsbD 3 then 1#8 else 0#8) ∧
    m4 * 0xFF#32 = packDP4A (if sign4.getLsbD 0 then 0xFF#8 else 0#8)
                            (if sign4.getLsbD 1 then 0xFF#8 else 0#8)
                            (if sign4.getLsbD 2 then 0xFF#8 else 0#8)
                            (if sign4.getLsbD 3 then 0xFF#8 else 0#8) := by
  revert sign4
  decide

private theorem swar_const_7f :
    0x7F7F7F7F#32 = packDP4A 0x7F#8 0x7F#8 0x7F#8 0x7F#8 := by decide

private theorem swar_const_80 :
    0x80808080#32 = packDP4A 0x80#8 0x80#8 0x80#8 0x80#8 := by decide

private theorem swar_lane_no_carry (b : BitVec 8) (neg : Bool) :
    ((b ^^^ if neg then 0xFF#8 else 0#8) &&& 0x7F#8).toNat +
      (if neg then (1#8 : BitVec 8) else 0#8).toNat < 256 := by
  have h1 : ((b ^^^ if neg then 0xFF#8 else 0#8) &&& 0x7F#8).toNat ≤ 127 := by
    rw [BitVec.toNat_and]
    have : (0x7F#8 : BitVec 8).toNat = 127 := by decide
    rw [this]
    exact Nat.and_le_right
  have h2 : (if neg then (1#8 : BitVec 8) else 0#8).toNat ≤ 1 := by
    cases neg <;> decide
  omega

/-- Universal borrow-free SWAR 4-byte negation theorem (across all `2^36` inputs):
    unpacking `swarSignNeg4 (packDP4A b0 b1 b2 b3) sign4` produces exact two's-complement
    lane negation `(if sign4[k] then -b_k else b_k)` with ZERO cross-lane carry or borrow. -/
theorem swar_sign_neg4_exact (b0 b1 b2 b3 : BitVec 8) (sign4 : BitVec 4) :
    unpackDP4A (swarSignNeg4 (packDP4A b0 b1 b2 b3) sign4) =
      (if sign4.getLsbD 0 then -b0 else b0,
       if sign4.getLsbD 1 then -b1 else b1,
       if sign4.getLsbD 2 then -b2 else b2,
       if sign4.getLsbD 3 then -b3 else b3) := by
  unfold swarSignNeg4
  dsimp only
  rcases swar_m4_pack sign4 with ⟨hm4, hff⟩
  rw [hff, hm4, packDP4A_xor, swar_const_7f, swar_const_80,
      packDP4A_and, packDP4A_and,
      packDP4A_add_no_carry _ _ _ _ _ _ _ _
        (swar_lane_no_carry b0 (sign4.getLsbD 0))
        (swar_lane_no_carry b1 (sign4.getLsbD 1))
        (swar_lane_no_carry b2 (sign4.getLsbD 2))
        (swar_lane_no_carry b3 (sign4.getLsbD 3)),
      packDP4A_xor, unpack_pack_dp4a]
  simp only [swarNegByte_eq_neg]

/-- Exact integer equivalence between SWAR `ee_swar_sign_neg4` and scalar signed negation
    for all non-negative grid magnitudes `b_k ≤ 127` (including `0`, where `-0 = 0`). -/
theorem swar_sign_neg4_int_exact (b0 b1 b2 b3 : BitVec 8) (sign4 : BitVec 4)
    (h0 : b0.toNat ≤ 127) (h1 : b1.toNat ≤ 127)
    (h2 : b2.toNat ≤ 127) (h3 : b3.toNat ≤ 127) :
    let (w0, w1, w2, w3) := unpackDP4A (swarSignNeg4 (packDP4A b0 b1 b2 b3) sign4)
    w0.toInt = (if sign4.getLsbD 0 then -(Int.ofNat b0.toNat) else Int.ofNat b0.toNat) ∧
    w1.toInt = (if sign4.getLsbD 1 then -(Int.ofNat b1.toNat) else Int.ofNat b1.toNat) ∧
    w2.toInt = (if sign4.getLsbD 2 then -(Int.ofNat b2.toNat) else Int.ofNat b2.toNat) ∧
    w3.toInt = (if sign4.getLsbD 3 then -(Int.ofNat b3.toNat) else Int.ofNat b3.toNat) := by
  dsimp only
  rw [swar_sign_neg4_exact]
  exact ⟨swarNegByte_toInt b0 (sign4.getLsbD 0) h0,
         swarNegByte_toInt b1 (sign4.getLsbD 1) h1,
         swarNegByte_toInt b2 (sign4.getLsbD 2) h2,
         swarNegByte_toInt b3 (sign4.getLsbD 3) h3⟩

/-- SWAR sign symmetry: flipping all 4 sign bits (`sign4 ^^^ 0xF#4`) negates all 4 signed lanes. -/
theorem swar_sign_neg4_sign_symm (b0 b1 b2 b3 : BitVec 8) (sign4 : BitVec 4)
    (h0 : b0.toNat ≤ 127) (h1 : b1.toNat ≤ 127)
    (h2 : b2.toNat ≤ 127) (h3 : b3.toNat ≤ 127) :
    let (w0, w1, w2, w3) := unpackDP4A (swarSignNeg4 (packDP4A b0 b1 b2 b3) sign4)
    let (n0, n1, n2, n3) := unpackDP4A (swarSignNeg4 (packDP4A b0 b1 b2 b3) (sign4 ^^^ 0xF#4))
    n0.toInt = -w0.toInt ∧ n1.toInt = -w1.toInt ∧
    n2.toInt = -w2.toInt ∧ n3.toInt = -w3.toInt := by
  have ha := swar_sign_neg4_int_exact b0 b1 b2 b3 sign4 h0 h1 h2 h3
  have hb := swar_sign_neg4_int_exact b0 b1 b2 b3 (sign4 ^^^ 0xF#4) h0 h1 h2 h3
  have hflip : ∀ (k : Nat), k < 4 → (sign4 ^^^ 0xF#4).getLsbD k = !(sign4.getLsbD k) := by
    intro k hk
    simp only [BitVec.getLsbD_xor]
    have h15 : (0xF#4 : BitVec 4).getLsbD k = true := by
      have : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
      rcases this with rfl | rfl | rfl | rfl <;> decide
    rw [h15]
    cases sign4.getLsbD k <;> rfl
  dsimp only at ha hb ⊢
  rcases ha with ⟨ha0, ha1, ha2, ha3⟩
  rcases hb with ⟨hb0, hb1, hb2, hb3⟩
  rw [ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3,
      hflip 0 (by omega), hflip 1 (by omega), hflip 2 (by omega), hflip 3 (by omega)]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (cases sign4.getLsbD _ <;> simp)

/-- SWAR signed lane range bound: any packed grid quad with lane magnitudes `≤ bound ≤ 127`
    (instantiating to `62` for `IQ3_XXS`, `15` for `IQ3_S`, `43` for `IQ2_S`) stays within `[-bound, bound]`. -/
theorem swar_sign_neg4_lane_bounds (b0 b1 b2 b3 : BitVec 8) (sign4 : BitVec 4) (bound : Nat)
    (hbound : bound ≤ 127)
    (h0 : b0.toNat ≤ bound) (h1 : b1.toNat ≤ bound)
    (h2 : b2.toNat ≤ bound) (h3 : b3.toNat ≤ bound) :
    let (w0, w1, w2, w3) := unpackDP4A (swarSignNeg4 (packDP4A b0 b1 b2 b3) sign4)
    (-(Int.ofNat bound) ≤ w0.toInt ∧ w0.toInt ≤ Int.ofNat bound) ∧
    (-(Int.ofNat bound) ≤ w1.toInt ∧ w1.toInt ≤ Int.ofNat bound) ∧
    (-(Int.ofNat bound) ≤ w2.toInt ∧ w2.toInt ≤ Int.ofNat bound) ∧
    (-(Int.ofNat bound) ≤ w3.toInt ∧ w3.toInt ≤ Int.ofNat bound) := by
  have heq := swar_sign_neg4_int_exact b0 b1 b2 b3 sign4
    (by omega) (by omega) (by omega) (by omega)
  dsimp only at heq ⊢
  rcases heq with ⟨e0, e1, e2, e3⟩
  rw [e0, e1, e2, e3]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (cases sign4.getLsbD _ <;> simp <;> omega)

/-! ### IQ3_XXS (`block_iq3_xxs`, GGML type 18: 256 weights, 98 bytes) -/

/-- Pack four 7-bit `IQ3_XXS` sign indices `(s0..s3)` and a 4-bit sub-scale `ls` into `aux32`. -/
def iq3xxsPackAux32 (s0 s1 s2 s3 : BitVec 7) (ls : BitVec 4) : BitVec 32 :=
  s0.zeroExtend 32 |||
  (s1.zeroExtend 32 <<< 7) |||
  (s2.zeroExtend 32 <<< 14) |||
  (s3.zeroExtend 32 <<< 21) |||
  (ls.zeroExtend 32 <<< 28)

/-- Unpack an `IQ3_XXS` `aux32` word into four 7-bit sign indices and one 4-bit sub-scale. -/
def iq3xxsUnpackAux32 (w : BitVec 32) :
    BitVec 7 × BitVec 7 × BitVec 7 × BitVec 7 × BitVec 4 :=
  (w.extractLsb' 0 7, w.extractLsb' 7 7, w.extractLsb' 14 7, w.extractLsb' 21 7, w.extractLsb' 28 4)

/-- 3-step XOR-fold parity bit matching `_kernel_ir_lower.py` (`par = s7 ^ (s7>>4); par ^= par>>2; par ^= par>>1`). -/
def iq3xxsParityXor (s7 : BitVec 7) : BitVec 1 :=
  let x := s7.zeroExtend 8
  let p1 := x ^^^ (x >>> 4)
  let p2 := p1 ^^^ (p1 >>> 2)
  let p3 := p2 ^^^ (p2 >>> 1)
  p3.extractLsb' 0 1

/-- Reconstruct the even-parity 8-bit `IQ3_XXS` sign byte (`ksigns_iq2xs` invariant). -/
def iq3xxsSignByte (s7 : BitVec 7) : BitVec 8 :=
  s7.zeroExtend 8 ||| ((iq3xxsParityXor s7).zeroExtend 8 <<< 7)

/-- Exact bit-popcount over the low `n` bits of `x`. -/
def popcountBits : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x => (if Nat.testBit x n then 1 else 0) + popcountBits n x

/-- Exact integer numerator of `IQ3_XXS` sub-scale `d * (0.5 + ls) * 0.5 = d * (2 * ls + 1) / 4`. -/
def iq3xxsScaleNum (ls : BitVec 4) : Nat :=
  2 * ls.toNat + 1

/-- `IQ3_XXS` (`98 B`, 256 elements) disjoint byte-plane separation & index reconstruction:
    `d ∈ [0,2)`, `qs ∈ [2,66)`, `aux32 ∈ [66,98)` (all 4 bytes of each `aux32` strictly `< 98`). -/
theorem iq3xxs_layout_planes (j : Nat) (hj : j < 256) :
    let qi := j / 4
    let ib32 := qi / 8
    let l := (qi / 2) % 4
    let half := qi % 2
    let k := j % 4
    let qsOff := 2 + qi
    let auxOff := 66 + 4 * ib32
    2 + 64 + 32 = 98 ∧
    (2 ≤ qsOff ∧ qsOff < 66) ∧
    (66 ≤ auxOff ∧ auxOff + 3 < 98) ∧
    (auxOff + k - 66) / 4 = ib32 ∧
    (auxOff + k - 66) % 4 = k ∧
    8 * ib32 + 2 * l + half = qi ∧
    qi * 4 + k = j ∧
    (ib32 * 4 + l) * 8 + half * 4 + k = j := by
  dsimp only
  omega

private theorem testBit_127_lt32 : ∀ i : Fin 32, (127 : Nat).testBit i.val = decide (i.val < 7) := by
  decide

private theorem signed_prod_bounds (mag sc bound : Nat) (neg : Bool) (h : mag * sc ≤ bound) :
    let val := (if neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc;
    -(Int.ofNat bound) ≤ val ∧ val ≤ Int.ofNat bound := by
  dsimp only
  have hle : Int.ofNat (mag * sc) ≤ Int.ofNat bound := Int.ofNat_le.mpr h
  have hnonneg : (0 : Int) ≤ Int.ofNat (mag * sc) := Int.natCast_nonneg _
  have hmul : Int.ofNat mag * Int.ofNat sc = Int.ofNat (mag * sc) := rfl
  cases neg
  · simp only [Bool.false_eq_true, ↓reduceIte, hmul]
    omega
  · simp only [↓reduceIte, Int.neg_mul, hmul]
    omega

/-- Lossless 32-bit `aux32` roundtrip bijection (`4 × 7-bit signs + 4-bit scale = 32 bits`)
    and equivalence with the emitted `(aux32 >>> (7 * l)) &&& 127` / `aux32 >>> 28` shift-masks. -/
theorem iq3xxs_aux32_roundtrip (w : BitVec 32) (s0 s1 s2 s3 : BitVec 7) (ls : BitVec 4) :
    (let (u0, u1, u2, u3, uls) := iq3xxsUnpackAux32 w
     iq3xxsPackAux32 u0 u1 u2 u3 uls = w) ∧
    iq3xxsUnpackAux32 (iq3xxsPackAux32 s0 s1 s2 s3 ls) = (s0, s1, s2, s3, ls) ∧
    ((w >>> 0) &&& 127#32 = (w.extractLsb' 0 7).zeroExtend 32) ∧
    ((w >>> 7) &&& 127#32 = (w.extractLsb' 7 7).zeroExtend 32) ∧
    ((w >>> 14) &&& 127#32 = (w.extractLsb' 14 7).zeroExtend 32) ∧
    ((w >>> 21) &&& 127#32 = (w.extractLsb' 21 7).zeroExtend 32) ∧
    (w >>> 28 = (w.extractLsb' 28 4).zeroExtend 32) := by
  unfold iq3xxsPackAux32 iq3xxsUnpackAux32
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · prove_packed_bits
  · refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_))) <;> prove_packed_bits
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb', BitVec.getLsbD_ofNat,
               testBit_127_lt32 ⟨i, hi⟩]
    grind
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb', BitVec.getLsbD_ofNat,
               testBit_127_lt32 ⟨i, hi⟩]
    grind
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb', BitVec.getLsbD_ofNat,
               testBit_127_lt32 ⟨i, hi⟩]
    grind
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb', BitVec.getLsbD_ofNat,
               testBit_127_lt32 ⟨i, hi⟩]
    grind
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_ushiftRight,
               BitVec.getLsbD_setWidth, BitVec.getLsbD_extractLsb']
    grind

/-- `IQ3_XXS` parity reconstruction theorem across all 128 7-bit sign codes:
    1. 3-step XOR-fold equals `popcount7(s7) % 2` (exact match to GGML `ksigns_iq2xs`).
    2. Reconstructed 8-bit sign byte `sg` ALWAYS has even popcount (`popcount8(sg) % 2 = 0`).
    3. Low 7 bits of `sg` recover `s7` losslessly.
    4. Low/high 4-bit nibbles of `sg` select bits `0..3` and `4..7` identically. -/
theorem iq3xxs_parity_even_and_lossless (s7 : BitVec 7) :
    let sg := iq3xxsSignByte s7
    (iq3xxsParityXor s7).toNat = popcountBits 7 s7.toNat % 2 ∧
    popcountBits 8 sg.toNat % 2 = 0 ∧
    sg.extractLsb' 0 7 = s7 ∧
    ((sg >>> 0) &&& 15#8 = (sg.extractLsb' 0 4).zeroExtend 8) ∧
    ((sg >>> 4) &&& 15#8 = (sg.extractLsb' 4 4).zeroExtend 8) ∧
    (∀ k : Fin 4,
      (sg.extractLsb' 0 4).getLsbD k.val = sg.getLsbD k.val ∧
      (sg.extractLsb' 4 4).getLsbD k.val = sg.getLsbD (4 + k.val)) := by
  revert s7
  decide

/-- `IQ3_XXS` scale algebra & signed integer dequant bounds (`d/4` units):
    scale numerator `2*ls + 1` is strictly positive, odd, bounded in `[1, 31]`, strictly
    monotone over all `a < b : BitVec 4`, and for every grid magnitude `mag ≤ 62`, the signed
    product lies in `[-1922, 1922]` with exact sign symmetry. -/
theorem iq3xxs_scale_and_dequant_bounds (ls : BitVec 4) (mag : Nat) (neg : Bool)
    (hmag : mag ≤ 62) :
    let sc := iq3xxsScaleNum ls
    let val := (if neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    let valNeg := (if !neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    (1 ≤ sc ∧ sc ≤ 31 ∧ sc % 2 = 1) ∧
    (∀ a b : BitVec 4, a < b → iq3xxsScaleNum a < iq3xxsScaleNum b) ∧
    (-1922 ≤ val ∧ val ≤ 1922) ∧
    valNeg = -val := by
  have hls : ls.toNat < 16 := ls.isLt
  dsimp only [iq3xxsScaleNum]
  have hprod : mag * (2 * ls.toNat + 1) ≤ 1922 :=
    Nat.le_trans (Nat.mul_le_mul hmag (show 2 * ls.toNat + 1 ≤ 31 by omega)) (by omega)
  refine ⟨by omega, ?_, signed_prod_bounds mag (2 * ls.toNat + 1) 1922 neg hprod, ?_⟩
  · intro a b hab
    have hlt : a.toNat < b.toNat := hab
    omega
  · cases neg <;> simp [Int.neg_mul]

/-! ### IQ3_S (`block_iq3_s`, GGML type 21: 256 weights, 110 bytes) -/

/-- Pack an `IQ3_S` 9-bit grid index from low byte `qs` and 1-bit high plane `hb`. -/
def iq3sPackGridIdx (qs : BitVec 8) (hb : BitVec 1) : BitVec 9 :=
  qs.zeroExtend 9 ||| (hb.zeroExtend 9 <<< 8)

/-- Unpack an `IQ3_S` 9-bit grid index into `(qs, hb)`. -/
def iq3sUnpackGridIdx (gi : BitVec 9) : BitVec 8 × BitVec 1 :=
  (gi.extractLsb' 0 8, gi.extractLsb' 8 1)

/-- Exact integer sub-scale multiplier `1 + 2 * ls` for `IQ3_S`. -/
def iq3sScaleNum (ls : BitVec 4) : Nat :=
  1 + 2 * ls.toNat

/-- `IQ3_S` (`110 B`, 256 elements) disjoint 5-plane separation & index reconstruction:
    `d ∈ [0,2)`, `qs ∈ [2,66)`, `qh ∈ [66,74)`, `signs ∈ [74,106)`, `scales ∈ [106,110)`. -/
theorem iq3s_layout_planes (j : Nat) (hj : j < 256) :
    let qi := j / 4
    let ib32 := qi / 8
    let l := (qi / 2) % 4
    let half := qi % 2
    let k := j % 4
    let qsOff := 2 + qi
    let qhOff := 66 + ib32
    let signOff := 74 + qi / 2
    let scaleOff := 106 + ib32 / 2
    2 + 64 + 8 + 32 + 4 = 110 ∧
    (2 ≤ qsOff ∧ qsOff < 66) ∧
    (66 ≤ qhOff ∧ qhOff < 74) ∧
    (74 ≤ signOff ∧ signOff < 106) ∧
    (106 ≤ scaleOff ∧ scaleOff < 110) ∧
    signOff = 74 + 4 * ib32 + l ∧
    8 * ib32 + 2 * l + half = qi ∧
    qi % 8 = 2 * l + half ∧
    qi * 4 + k = j := by
  dsimp only
  omega

/-- `IQ3_S` 9-bit grid index lossless bijection (`< 512`) and bit-exact equivalence between
    emitted right-shift `((qh >>> r) &&& 1) <<< 8` and GGML left-shift `(qh <<< (8 - r)) &&& 0x100`. -/
theorem iq3s_grid_index_bijection_and_qh_equiv
    (qs qh : BitVec 8) (hb : BitVec 1) (gi : BitVec 9) (r : Fin 8) :
    iq3sUnpackGridIdx (iq3sPackGridIdx qs hb) = (qs, hb) ∧
    iq3sPackGridIdx (iq3sUnpackGridIdx gi).1 (iq3sUnpackGridIdx gi).2 = gi ∧
    (iq3sPackGridIdx qs hb).toNat < 512 ∧
    (((qh.zeroExtend 16 >>> r.val) &&& 1#16) <<< 8) =
      ((qh.zeroExtend 16 <<< (8 - r.val)) &&& 0x100#16) ∧
    (qs.zeroExtend 16 ||| (((qh.zeroExtend 16 >>> r.val) &&& 1#16) <<< 8)) =
      (iq3sPackGridIdx qs (qh.extractLsb' r.val 1)).zeroExtend 16 := by
  refine ⟨?_, ?_, (iq3sPackGridIdx qs hb).isLt, ?_, ?_⟩
  · unfold iq3sPackGridIdx iq3sUnpackGridIdx
    apply Prod.ext <;> prove_packed_bits
  · unfold iq3sPackGridIdx iq3sUnpackGridIdx
    prove_packed_bits
  · revert qh r
    decide
  · have hhi : ∀ (qh : BitVec 8) (r : Fin 8),
        (((qh.zeroExtend 16 >>> r.val) &&& 1#16) <<< 8) =
          ((qh.extractLsb' r.val 1).zeroExtend 9 <<< 8).zeroExtend 16 := by
      decide
    unfold iq3sPackGridIdx
    rw [hhi qh r]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_or, BitVec.getLsbD_setWidth,
               BitVec.getLsbD_shiftLeft, BitVec.getLsbD_extractLsb']
    grind

/-- `IQ3_S` nibble packing roundtrip and emitted shift-mask equivalence for both the 32-byte
    `signs` plane (`qi < 64`) and the 4-byte `scales` plane (`ib32 < 8`). -/
theorem iq3s_sign_scale_nibble_roundtrip
    (b : BitVec 8) (lo hi : BitVec 4) (qi ib32 : Nat) (hqi : qi < 64) (hib : ib32 < 8) :
    packE2M1x2 (unpackE2M1x2 b).1 (unpackE2M1x2 b).2 = b ∧
    unpackE2M1x2 (packE2M1x2 lo hi) = (lo, hi) ∧
    ((b >>> 0) &&& 15#8 = (unpackE2M1x2 b).1.zeroExtend 8) ∧
    ((b >>> 4) &&& 15#8 = (unpackE2M1x2 b).2.zeroExtend 8) ∧
    ((qi / 2) * 2 + qi % 2 = qi ∧ 74 + qi / 2 < 106) ∧
    ((ib32 / 2) * 2 + ib32 % 2 = ib32 ∧ 106 + ib32 / 2 < 110) := by
  have hnib : ∀ x : BitVec 8,
      ((x >>> 0) &&& 15#8 = (unpackE2M1x2 x).1.zeroExtend 8) ∧
      ((x >>> 4) &&& 15#8 = (unpackE2M1x2 x).2.zeroExtend 8) := by
    decide
  rcases hnib b with ⟨hlo, hhi⟩
  exact ⟨pack_unpack_e2m1x2 b, unpack_pack_e2m1x2 lo hi, hlo, hhi, by omega, by omega⟩

/-- `IQ3_S` scale algebra & signed integer dequant bounds (`d` units):
    scale multiplier `1 + 2*ls` is strictly positive, odd, in `[1, 31]`, strictly monotone over
    all `a < b : BitVec 4`, and for every `IQ3_S` grid magnitude `mag ≤ 15`, the signed product
    lies in `[-465, 465]` with exact sign symmetry. -/
theorem iq3s_scale_and_dequant_bounds (ls : BitVec 4) (mag : Nat) (neg : Bool)
    (hmag : mag ≤ 15) :
    let sc := iq3sScaleNum ls
    let val := (if neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    let valNeg := (if !neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    (1 ≤ sc ∧ sc ≤ 31 ∧ sc % 2 = 1) ∧
    (∀ a b : BitVec 4, a < b → iq3sScaleNum a < iq3sScaleNum b) ∧
    (-465 ≤ val ∧ val ≤ 465) ∧
    valNeg = -val := by
  have hls : ls.toNat < 16 := ls.isLt
  dsimp only [iq3sScaleNum]
  have hprod : mag * (1 + 2 * ls.toNat) ≤ 465 :=
    Nat.le_trans (Nat.mul_le_mul hmag (show 1 + 2 * ls.toNat ≤ 31 by omega)) (by omega)
  refine ⟨by omega, ?_, signed_prod_bounds mag (1 + 2 * ls.toNat) 465 neg hprod, ?_⟩
  · intro a b hab
    have hlt : a.toNat < b.toNat := hab
    omega
  · cases neg <;> simp [Int.neg_mul]

/-! ### IQ2_S (`block_iq2_s`, GGML type 22: 256 weights, 82 bytes) -/

/-- Pack an `IQ2_S` 10-bit grid index from low byte `qs` and 2-bit high plane `h2`. -/
def iq2sPackGridIdx (qs : BitVec 8) (h2 : BitVec 2) : BitVec 10 :=
  qs.zeroExtend 10 ||| (h2.zeroExtend 10 <<< 8)

/-- Unpack an `IQ2_S` 10-bit grid index into `(qs, h2)`. -/
def iq2sUnpackGridIdx (gi : BitVec 10) : BitVec 8 × BitVec 2 :=
  (gi.extractLsb' 0 8, gi.extractLsb' 8 2)

/-- Exact integer numerator of `IQ2_S` sub-scale `d * (0.5 + ls) * 0.25 = d * (2 * ls + 1) / 8`. -/
def iq2sScaleNum (ls : BitVec 4) : Nat :=
  2 * ls.toNat + 1

/-- `IQ2_S` (`82 B`, 256 elements) disjoint 5-plane separation, index reconstruction, and
    equivalence between emitted `(qi >> 2) & 1` and GGML `l < 2 ? 0 : 1` scale-nibble selection. -/
theorem iq2s_layout_planes (j : Nat) (hj : j < 256) :
    let qi := j / 4
    let ib32 := qi / 8
    let l := (qi / 2) % 4
    let half := qi % 2
    let k := j % 4
    let qsOff := 2 + qi / 2
    let signOff := 34 + qi / 2
    let qhOff := 66 + ib32
    let scaleOff := 74 + ib32
    let scNib := (qi / 4) % 2
    2 + 32 + 32 + 8 + 8 = 82 ∧
    (2 ≤ qsOff ∧ qsOff < 34) ∧
    (34 ≤ signOff ∧ signOff < 66) ∧
    (66 ≤ qhOff ∧ qhOff < 74) ∧
    (74 ≤ scaleOff ∧ scaleOff < 82) ∧
    qsOff = 2 + 4 * ib32 + l ∧
    signOff = 34 + 4 * ib32 + l ∧
    scNib = (if l < 2 then 0 else 1) ∧
    (4 * ib32 + l) * 8 + half * 4 + k = j := by
  dsimp only
  split <;> omega

/-- `IQ2_S` 10-bit grid index lossless bijection (`< 1024`), split 2048-entry u32 LUT
    indexing (`(gi <<< 1) ||| half < 2048` / WGSL dual-1024 tables), and bit-exact equivalence
    between emitted right-shift `((qh >>> (2*l)) &&& 3) <<< 8` and GGML left-shift `(qh <<< (8 - 2*l)) &&& 0x300`. -/
theorem iq2s_grid_index_bijection_and_qh_equiv
    (qs qh : BitVec 8) (h2 : BitVec 2) (gi : BitVec 10) (half : Nat) (hhalf : half < 2) (l : Fin 4) :
    iq2sUnpackGridIdx (iq2sPackGridIdx qs h2) = (qs, h2) ∧
    iq2sPackGridIdx (iq2sUnpackGridIdx gi).1 (iq2sUnpackGridIdx gi).2 = gi ∧
    (iq2sPackGridIdx qs h2).toNat < 1024 ∧
    (gi.toNat * 2 + half < 2048 ∧
      (gi.toNat * 2 + half) / 2 = gi.toNat ∧
      (gi.toNat * 2 + half) % 2 = half) ∧
    (((qh.zeroExtend 16 >>> (2 * l.val)) &&& 3#16) <<< 8) =
      ((qh.zeroExtend 16 <<< (8 - 2 * l.val)) &&& 0x300#16) ∧
    (qs.zeroExtend 16 ||| (((qh.zeroExtend 16 >>> (2 * l.val)) &&& 3#16) <<< 8)) =
      (iq2sPackGridIdx qs (qh.extractLsb' (2 * l.val) 2)).zeroExtend 16 := by
  have hgi : gi.toNat < 1024 := gi.isLt
  refine ⟨?_, ?_, (iq2sPackGridIdx qs h2).isLt, by omega, ?_, ?_⟩
  · unfold iq2sPackGridIdx iq2sUnpackGridIdx
    apply Prod.ext <;> prove_packed_bits
  · unfold iq2sPackGridIdx iq2sUnpackGridIdx
    prove_packed_bits
  · revert qh l
    decide
  · have hhi : ∀ (qh : BitVec 8) (l : Fin 4),
        (((qh.zeroExtend 16 >>> (2 * l.val)) &&& 3#16) <<< 8) =
          ((qh.extractLsb' (2 * l.val) 2).zeroExtend 10 <<< 8).zeroExtend 16 := by
      decide
    unfold iq2sPackGridIdx
    rw [hhi qh l]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.zeroExtend, BitVec.getLsbD_or, BitVec.getLsbD_setWidth,
               BitVec.getLsbD_shiftLeft, BitVec.getLsbD_extractLsb']
    grind

/-- `IQ2_S` scale algebra & signed integer dequant bounds (`d/8` units):
    scale numerator `2*ls + 1` is strictly positive, odd, in `[1, 31]`, strictly monotone over
    all `a < b : BitVec 4`, and for every `IQ2_S` grid magnitude `mag ≤ 43`, the signed product
    lies in `[-1333, 1333]` with exact sign symmetry. -/
theorem iq2s_scale_and_dequant_bounds (ls : BitVec 4) (mag : Nat) (neg : Bool)
    (hmag : mag ≤ 43) :
    let sc := iq2sScaleNum ls
    let val := (if neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    let valNeg := (if !neg then -(Int.ofNat mag) else Int.ofNat mag) * Int.ofNat sc
    (1 ≤ sc ∧ sc ≤ 31 ∧ sc % 2 = 1) ∧
    (∀ a b : BitVec 4, a < b → iq2sScaleNum a < iq2sScaleNum b) ∧
    (-1333 ≤ val ∧ val ≤ 1333) ∧
    valNeg = -val := by
  have hls : ls.toNat < 16 := ls.isLt
  dsimp only [iq2sScaleNum]
  have hprod : mag * (2 * ls.toNat + 1) ≤ 1333 :=
    Nat.le_trans (Nat.mul_le_mul hmag (show 2 * ls.toNat + 1 ≤ 31 by omega)) (by omega)
  refine ⟨by omega, ?_, signed_prod_bounds mag (2 * ls.toNat + 1) 1333 neg hprod, ?_⟩
  · intro a b hab
    have hlt : a.toNat < b.toNat := hab
    omega
  · cases neg <;> simp [Int.neg_mul]

/-! ### Row/Block Byte Addressing, Half-Word u32 Lane Extraction & TPU 8B Padding (`98`, `110`, `82`) -/

/-- Universal row/block addressing & alignment theorem for `IQ3_XXS` (`98 B`), `IQ3_S` (`110 B`),
    and `IQ2_S` (`82 B`):
    - Every intra-block byte offset `off < blockBytes` stays strictly inside `n * nb * blockBytes`.
    - `(row, bi, off)` is uniquely recoverable (zero inter-block or inter-row aliasing).
    - GLSL/WGSL `w_u32[addr >>> 2] >>> ((addr &&& 3) * 8)` word/shift extraction is exact and in-bounds.
    - TPU Pallas 8-byte padding `bpad = ((blockBytes + 7) / 8) * 8` yields `104`, `112`, `88` (all `% 8 = 0`). -/
theorem iq_row_byte_and_u32_word_bounds (n nb row bi blockBytes off : Nat)
    (hbb : blockBytes = 98 ∨ blockBytes = 110 ∨ blockBytes = 82)
    (hrow : row < n) (hbi : bi < nb) (hoff : off < blockBytes) :
    let addr := (row * nb + bi) * blockBytes + off
    let totalBytes := n * nb * blockBytes
    let bpad := ((blockBytes + 7) / 8) * 8
    addr < totalBytes ∧
    addr / blockBytes = row * nb + bi ∧
    addr % blockBytes = off ∧
    (addr / blockBytes) / nb = row ∧
    (addr / blockBytes) % nb = bi ∧
    (addr / 4) * 4 + addr % 4 = addr ∧
    (addr % 4) * 8 ≤ 24 ∧
    addr / 4 < (totalBytes + 3) / 4 ∧
    blockBytes ≤ bpad ∧ bpad % 8 = 0 ∧ bpad - blockBytes < 8 := by
  dsimp only
  have hnbpos : 0 < nb := Nat.lt_of_le_of_lt (Nat.zero_le bi) hbi
  have hbbpos : 0 < blockBytes := by rcases hbb with rfl | rfl | rfl <;> omega
  have hblk_lt : row * nb + bi < n * nb := by
    have h1 : (row + 1) * nb ≤ n * nb := Nat.mul_le_mul_right nb hrow
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have haddr_lt : (row * nb + bi) * blockBytes + off < n * nb * blockBytes := by
    have h1 : (row * nb + bi + 1) * blockBytes ≤ (n * nb) * blockBytes :=
      Nat.mul_le_mul_right blockBytes hblk_lt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv_blk : ((row * nb + bi) * blockBytes + off) / blockBytes = row * nb + bi := by
    rw [Nat.mul_comm (row * nb + bi) blockBytes, Nat.mul_add_div hbbpos, Nat.div_eq_of_lt hoff, Nat.add_zero]
  have hmod_blk : ((row * nb + bi) * blockBytes + off) % blockBytes = off := by
    rw [Nat.mul_comm (row * nb + bi) blockBytes, Nat.mul_add_mod, Nat.mod_eq_of_lt hoff]
  have hdiv_row : (row * nb + bi) / nb = row := by
    rw [Nat.mul_comm row nb, Nat.mul_add_div hnbpos, Nat.div_eq_of_lt hbi, Nat.add_zero]
  have hmod_bi : (row * nb + bi) % nb = bi := by
    rw [Nat.mul_comm row nb, Nat.mul_add_mod, Nat.mod_eq_of_lt hbi]
  refine ⟨haddr_lt, hdiv_blk, hmod_blk, ?_, ?_, by omega, by omega, by omega, ?_, ?_, ?_⟩
  · rw [hdiv_blk]; exact hdiv_row
  · rw [hdiv_blk]; exact hmod_bi
  · rcases hbb with rfl | rfl | rfl <;> omega
  · rcases hbb with rfl | rfl | rfl <;> omega
  · rcases hbb with rfl | rfl | rfl <;> omega

/-! ### Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q8_0 / Q8_SPLIT Serving Formats -/

private theorem or_lo4_hi2_toNat (lo : BitVec 4) (hi : BitVec 2) :
    (lo.zeroExtend 8 ||| (hi.zeroExtend 8 <<< 4)).toNat = lo.toNat + hi.toNat * 16 := by
  revert lo hi
  decide

private theorem int_bounds_of_natAbs (x : Int) (B : Nat) (h : x.natAbs ≤ B) :
    -(B : Int) ≤ x ∧ x ≤ (B : Int) := by
  cases x with
  | ofNat n =>
    have : n ≤ B := h
    omega
  | negSucc n =>
    have : n + 1 ≤ B := h
    omega

/-- Exact BitVec equivalence between emitted C/CUDA/GLSL/WGSL `Q4_K`/`Q5_K` 6-bit scale/min
    unpacking (`group < 4` vs `group ≥ 4`) and the arithmetic model `q4k_metadata_roundtrip`,
    with strict `< 64` range bounds for every byte triple `(a, b, hi)`. -/
theorem q4k_q5k_scale_min_bit_equiv (a b hi : BitVec 8) :
    let scLo := a &&& 63#8
    let mnLo := b &&& 63#8
    let scHi := (hi &&& 15#8) ||| ((a >>> 6) <<< 4)
    let mnHi := (hi >>> 4) ||| ((b >>> 6) <<< 4)
    scLo.toNat = a.toNat % 64 ∧
    mnLo.toNat = b.toNat % 64 ∧
    scHi.toNat = hi.toNat % 16 + (a.toNat / 64) * 16 ∧
    mnHi.toNat = hi.toNat / 16 + (b.toNat / 64) * 16 ∧
    scLo.toNat < 64 ∧ mnLo.toNat < 64 ∧ scHi.toNat < 64 ∧ mnHi.toNat < 64 := by
  dsimp only
  have ha : a.toNat < 256 := a.isLt
  have hb : b.toNat < 256 := b.isLt
  have hhi : hi.toNat < 256 := hi.isLt
  have h1 : ∀ x : BitVec 8, (x &&& 63#8).toNat = x.toNat % 64 := by decide
  have hlo : ∀ y : BitVec 8, y &&& 15#8 = (y.extractLsb' 0 4).zeroExtend 8 := by decide
  have hloN : ∀ y : BitVec 8, (y.extractLsb' 0 4).toNat = y.toNat % 16 := by decide
  have hhi4 : ∀ y : BitVec 8, y >>> 4 = (y.extractLsb' 4 4).zeroExtend 8 := by decide
  have hhi4N : ∀ y : BitVec 8, (y.extractLsb' 4 4).toNat = y.toNat / 16 := by decide
  have htop : ∀ x : BitVec 8, (x >>> 6) <<< 4 = (x.extractLsb' 6 2).zeroExtend 8 <<< 4 := by decide
  have htopN : ∀ x : BitVec 8, (x.extractLsb' 6 2).toNat = x.toNat / 64 := by decide
  rw [h1 a, h1 b, hlo hi, hhi4 hi, htop a, htop b,
      or_lo4_hi2_toNat, or_lo4_hi2_toNat, hloN hi, hhi4N hi, htopN a, htopN b]
  omega

/-- Exact integer dequant product range bounds for `Q4_K` (`sc * q4 ≤ 945`) and
    `Q5_K` (`sc * q5 ≤ 1953`) with `mn ≤ 63`. -/
theorem q4k_q5k_dequant_bounds (sc mn q4 q5 : Nat)
    (hsc : sc < 64) (hmn : mn < 64) (hq4 : q4 < 16) (hq5 : q5 < 32) :
    sc * q4 ≤ 945 ∧ sc * q5 ≤ 1953 ∧ mn ≤ 63 := by
  have h1 : sc * q4 ≤ 63 * 15 := Nat.mul_le_mul (by omega) (by omega)
  have h2 : sc * q5 ≤ 63 * 31 := Nat.mul_le_mul (by omega) (by omega)
  omega

/-- Pack a 5-bit `Q5_K` code from low nibble `lo4` and high bit `hi1`. -/
def q5kPackCode (lo4 : BitVec 4) (hi1 : BitVec 1) : BitVec 5 :=
  lo4.zeroExtend 5 ||| (hi1.zeroExtend 5 <<< 4)

/-- Unpack a 5-bit `Q5_K` code into `(lo4, hi1)`. -/
def q5kUnpackCode (c5 : BitVec 5) : BitVec 4 × BitVec 1 :=
  (c5.extractLsb' 0 4, c5.extractLsb' 4 1)

/-- `Q5_K` (`block_q5_K`, GGML type 13: 256 weights, `176 B`) disjoint 5-plane separation
    (`d ∈ [0,2)`, `dmin ∈ [2,4)`, `scales ∈ [4,16)`, `qh ∈ [16,48)`, `qs ∈ [48,176)`)
    and lossless index reconstruction. -/
theorem q5k_layout_planes (j : Nat) (hj : j < 256) :
    let group := j / 32
    let slot := group % 4
    let lane := j % 32
    let qhOff := 16 + lane
    let qsOff := 48 + (group / 2) * 32 + lane
    2 + 2 + 12 + 32 + 128 = 176 ∧
    (4 + slot < 8 ∧ 8 + slot < 12 ∧ 12 + slot < 16) ∧
    (16 ≤ qhOff ∧ qhOff < 48) ∧
    (48 ≤ qsOff ∧ qsOff < 176) ∧
    group < 8 ∧
    ((qsOff - 48) / 32) * 64 + (group % 2) * 32 + (qsOff - 48) % 32 = j := by
  dsimp only
  omega

/-- `Q5_K` 5-bit code lossless bijection (`< 32`) and bit-exact equivalence between emitted
    `((qh >>> group) &&& 1) <<< 4` and `q5kPackCode`. -/
theorem q5k_code5_roundtrip (lo4 : BitVec 4) (hi1 : BitVec 1) (c5 : BitVec 5)
    (qh : BitVec 8) (group : Fin 8) :
    q5kUnpackCode (q5kPackCode lo4 hi1) = (lo4, hi1) ∧
    q5kPackCode (q5kUnpackCode c5).1 (q5kUnpackCode c5).2 = c5 ∧
    (q5kPackCode lo4 hi1).toNat < 32 ∧
    (lo4.zeroExtend 8 ||| (((qh >>> group.val) &&& 1#8) <<< 4)) =
      (q5kPackCode lo4 (qh.extractLsb' group.val 1)).zeroExtend 8 := by
  refine ⟨?_, ?_, (q5kPackCode lo4 hi1).isLt, ?_⟩
  · unfold q5kPackCode q5kUnpackCode
    apply Prod.ext <;> prove_packed_bits
  · unfold q5kPackCode q5kUnpackCode
    prove_packed_bits
  · have hbit : ∀ (qh : BitVec 8) (g : Fin 8),
        (((qh >>> g.val) &&& 1#8) <<< 4) =
          ((qh.extractLsb' g.val 1).zeroExtend 5 <<< 4).zeroExtend 8 := by
      decide
    unfold q5kPackCode
    rw [hbit qh group]
    prove_packed_bits

/-- Pack a 6-bit `Q6_K` / `IQ4_XS` code from low nibble `lo4` and 2-bit high plane `hi2`. -/
def pack6From4And2 (lo4 : BitVec 4) (hi2 : BitVec 2) : BitVec 6 :=
  lo4.zeroExtend 6 ||| (hi2.zeroExtend 6 <<< 4)

/-- Unpack a 6-bit code into `(lo4, hi2)`. -/
def unpack6To4And2 (c6 : BitVec 6) : BitVec 4 × BitVec 2 :=
  (c6.extractLsb' 0 4, c6.extractLsb' 4 2)

/-- `Q6_K` (`block_q6_K`, GGML type 14: 256 weights, `210 B`) disjoint 4-plane separation
    (`ql ∈ [0,128)`, `qh ∈ [128,192)`, `scales ∈ [192,208)`, trailing `d ∈ [208,210)`)
    and exact `(chunk, plane, lane)` index reconstruction matching `_kernel_ir_lower.py`. -/
theorem q6k_layout_planes (j : Nat) (hj : j < 256) :
    let chunk := j / 128
    let plane := (j / 32) % 4
    let lane := j % 32
    let qlOff := 64 * chunk + 32 * (plane % 2) + lane
    let qhOff := 128 + 32 * chunk + lane
    let scOff := 192 + j / 16
    128 + 64 + 16 + 2 = 210 ∧
    qlOff < 128 ∧
    (128 ≤ qhOff ∧ qhOff < 192) ∧
    (192 ≤ scOff ∧ scOff < 208) ∧
    4 * (plane / 2) ≤ 4 ∧
    2 * plane ≤ 6 ∧
    chunk * 128 + plane * 32 + lane = j ∧
    (qlOff / 64) * 128 + ((plane / 2) * 2 + (qlOff / 32) % 2) * 32 + qlOff % 32 = j := by
  dsimp only
  omega

/-- `Q6_K` 6-bit code lossless bijection, signed centered value `c6 - 32 ∈ [-32, 31]`,
    and exact signed `int8_t` scale product range `sc * (c6 - 32) ∈ [-4096, 4096]`. -/
theorem q6k_code6_roundtrip_and_signed_bounds (lo4 : BitVec 4) (hi2 : BitVec 2)
    (c6 : BitVec 6) (sc : BitVec 8) :
    unpack6To4And2 (pack6From4And2 lo4 hi2) = (lo4, hi2) ∧
    pack6From4And2 (unpack6To4And2 c6).1 (unpack6To4And2 c6).2 = c6 ∧
    let q : Int := Int.ofNat c6.toNat - 32
    let prod : Int := sc.toInt * q
    (-32 ≤ q ∧ q ≤ 31) ∧
    (-128 ≤ sc.toInt ∧ sc.toInt ≤ 127) ∧
    (-4096 ≤ prod ∧ prod ≤ 4096) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold pack6From4And2 unpack6To4And2
    apply Prod.ext <;> prove_packed_bits
  · unfold pack6From4And2 unpack6To4And2
    prove_packed_bits
  · dsimp only
    have hc : c6.toNat < 64 := c6.isLt
    have hs1 : -128 ≤ sc.toInt := by revert sc; decide
    have hs2 : sc.toInt ≤ 127 := by revert sc; decide
    have hq_lo : -32 ≤ (c6.toNat : Int) - 32 := by omega
    have hq_hi : (c6.toNat : Int) - 32 ≤ 31 := by omega
    have hna : sc.toInt.natAbs ≤ 128 := by omega
    have hnb : ((c6.toNat : Int) - 32).natAbs ≤ 32 := by omega
    have hmul : sc.toInt.natAbs * ((c6.toNat : Int) - 32).natAbs ≤ 128 * 32 := Nat.mul_le_mul hna hnb
    have habs : (sc.toInt * ((c6.toNat : Int) - 32)).natAbs ≤ 4096 := by
      rw [Int.natAbs_mul]; omega
    have hbnd := int_bounds_of_natAbs (sc.toInt * ((c6.toNat : Int) - 32)) 4096 habs
    simp only [Int.ofNat_eq_natCast]
    exact ⟨⟨hq_lo, hq_hi⟩, ⟨⟨hs1, hs2⟩, ⟨by omega, by omega⟩⟩⟩

/-- `IQ4_XS` (`block_iq4_xs`, GGML type 23: 256 weights, `136 B`) disjoint 4-plane separation
    (`d ∈ [0,2)`, `scales_h ∈ [2,4)`, `scales_l ∈ [4,8)`, `qs ∈ [8,136)`)
    and lossless `(ib, j)` element reconstruction. -/
theorem iq4xs_layout_planes (ib j : Nat) (hib : ib < 8) (hj : j < 32) :
    let scLOff := 4 + ib / 2
    let qsOff := 8 + ib * 16 + j % 16
    let elem := ib * 32 + j
    2 + 2 + 4 + 128 = 136 ∧
    2 * ib + 1 < 16 ∧
    (4 ≤ scLOff ∧ scLOff < 8) ∧
    (8 ≤ qsOff ∧ qsOff < 136) ∧
    (j / 16) * 4 ≤ 4 ∧
    elem < 256 ∧
    elem / 32 = ib ∧ elem % 32 = j ∧
    (qsOff - 8) / 16 = ib ∧
    (j / 16) * 16 + (qsOff - 8) % 16 = j := by
  dsimp only
  omega

/-- `IQ4_XS` 6-bit sub-scale lossless bijection (`lo4 | (hi2 << 4)`), centered signed sub-scale
    `s6 - 32 ∈ [-32, 31]`, and signed product bound `[-4064, 4064]` over all `kvalues_iq4nl ∈ [-127, 113]`. -/
theorem iq4xs_scale6_roundtrip_and_bounds (lo4 : BitVec 4) (hi2 : BitVec 2)
    (s6 : BitVec 6) (w : Int) (hw1 : -127 ≤ w) (hw2 : w ≤ 127) :
    unpack6To4And2 (pack6From4And2 lo4 hi2) = (lo4, hi2) ∧
    pack6From4And2 (unpack6To4And2 s6).1 (unpack6To4And2 s6).2 = s6 ∧
    let sc : Int := Int.ofNat s6.toNat - 32
    let prod : Int := sc * w
    (-32 ≤ sc ∧ sc ≤ 31) ∧
    (-4064 ≤ prod ∧ prod ≤ 4064) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold pack6From4And2 unpack6To4And2
    apply Prod.ext <;> prove_packed_bits
  · unfold pack6From4And2 unpack6To4And2
    prove_packed_bits
  · dsimp only
    have hs : s6.toNat < 64 := s6.isLt
    have hlo : -32 ≤ ((s6.toNat : Int) - 32) := by omega
    have hhi : ((s6.toNat : Int) - 32) ≤ 31 := by omega
    have hna : ((s6.toNat : Int) - 32).natAbs ≤ 32 := by omega
    have hnb : w.natAbs ≤ 127 := by omega
    have hmul : ((s6.toNat : Int) - 32).natAbs * w.natAbs ≤ 32 * 127 := Nat.mul_le_mul hna hnb
    have habs : (((s6.toNat : Int) - 32) * w).natAbs ≤ 4064 := by
      rw [Int.natAbs_mul]; omega
    have hbnd := int_bounds_of_natAbs (((s6.toNat : Int) - 32) * w) 4064 habs
    simp only [Int.ofNat_eq_natCast]
    exact ⟨⟨hlo, hhi⟩, ⟨by omega, by omega⟩⟩

/-- `IQ4_NL` (`block_iq4_nl`, GGML type 20: 32 weights, `18 B`) disjoint 2-plane separation
    (`d ∈ [0,2)`, `qs ∈ [2,18)`), nibble shift, and packed 4-word `EE_LUT` lane indexing. -/
theorem iq4nl_layout_and_nibble_lut_index (j : Nat) (hj : j < 32) (code : BitVec 4) :
    let qsOff := 2 + j % 16
    2 + 16 = 18 ∧
    (2 ≤ qsOff ∧ qsOff < 18) ∧
    (j / 16) * 4 ≤ 4 ∧
    (j / 16) * 16 + (qsOff - 2) = j ∧
    code.toNat / 4 < 4 ∧
    (code.toNat % 4) * 8 ≤ 24 ∧
    (code.toNat / 4) * 4 + code.toNat % 4 = code.toNat := by
  have hc : code.toNat < 16 := code.isLt
  dsimp only
  omega

/-- `Q8_0` (`block_q8_0`, GGML type 8: 32 weights, `34 B`) disjoint 2-plane separation
    (`d ∈ [0,2)`, `qs ∈ [2,34)`), index identity, and signed `int8_t` value bounds `[-128, 127]`. -/
theorem q8_0_layout_planes (j : Nat) (hj : j < 32) (q : BitVec 8) :
    let qsOff := 2 + j
    2 + 32 = 34 ∧
    (2 ≤ qsOff ∧ qsOff < 34) ∧
    qsOff - 2 = j ∧
    (-128 ≤ q.toInt ∧ q.toInt ≤ 127) := by
  have h1 : -128 ≤ q.toInt := by revert q; decide
  have h2 : q.toInt ≤ 127 := by revert q; decide
  dsimp only
  exact ⟨by omega, by omega, by omega, h1, h2⟩

/-- `Q8_SPLIT` (format 101: `blocks * 34 B/row`, 32-byte code plane followed by 2-byte scales)
    multi-row byte addressing, cross-row non-aliasing, and `u32` word-lane extraction bounds. -/
theorem q8Split_row_byte_and_u32_bounds (n blocks row bi j : Nat)
    (hrow : row < n) (hbi : bi < blocks) (hj : j < 32) :
    let rowBytes := blocks * 34
    let totalBytes := n * rowBytes
    let qAddr := row * rowBytes + bi * 32 + j
    let sLoAddr := row * rowBytes + blocks * 32 + bi * 2
    let sHiAddr := sLoAddr + 1
    qAddr < row * rowBytes + blocks * 32 ∧
    row * rowBytes + blocks * 32 ≤ sLoAddr ∧
    sHiAddr < (row + 1) * rowBytes ∧
    sHiAddr < totalBytes ∧
    qAddr / rowBytes = row ∧
    sLoAddr / rowBytes = row ∧
    sHiAddr / 4 < (totalBytes + 3) / 4 := by
  dsimp only
  have hblkpos : 0 < blocks := Nat.lt_of_le_of_lt (Nat.zero_le bi) hbi
  have hrbpos : 0 < blocks * 34 := by omega
  have hq_in : bi * 32 + j < blocks * 32 := by
    have h1 : (bi + 1) * 32 ≤ blocks * 32 := Nat.mul_le_mul_right 32 hbi
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hs_in : blocks * 32 + bi * 2 + 1 < blocks * 34 := by omega
  have hrow_le : (row + 1) * (blocks * 34) ≤ n * (blocks * 34) :=
    Nat.mul_le_mul_right (blocks * 34) hrow
  have hq_div : (row * (blocks * 34) + bi * 32 + j) / (blocks * 34) = row := by
    rw [Nat.add_assoc, Nat.mul_comm row (blocks * 34), Nat.mul_add_div hrbpos,
        Nat.div_eq_of_lt (by omega : bi * 32 + j < blocks * 34), Nat.add_zero]
  have hs_div : (row * (blocks * 34) + blocks * 32 + bi * 2) / (blocks * 34) = row := by
    rw [Nat.add_assoc, Nat.mul_comm row (blocks * 34), Nat.mul_add_div hrbpos,
        Nat.div_eq_of_lt (by omega : blocks * 32 + bi * 2 < blocks * 34), Nat.add_zero]
  have hshi_lt : row * (blocks * 34) + blocks * 32 + bi * 2 + 1 < (row + 1) * (blocks * 34) := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  refine ⟨by omega, by omega, hshi_lt, Nat.lt_of_lt_of_le hshi_lt hrow_le, hq_div, hs_div, by omega⟩

/-- Universal row/block byte addressing, non-aliasing, GLSL/WGSL `u32` word extraction, and
    TPU 8-byte padding for all 6 serving GGML K/IQ4/Q8 block formats:
    `Q4_K` (`144 B`), `Q5_K` (`176 B`), `Q6_K` (`210 B`), `IQ4_XS` (`136 B`), `IQ4_NL` (`18 B`), `Q8_0` (`34 B`). -/
theorem ggml_k_row_byte_and_u32_word_bounds (n nb row bi blockBytes off : Nat)
    (hbb : blockBytes = 144 ∨ blockBytes = 176 ∨ blockBytes = 210 ∨
           blockBytes = 136 ∨ blockBytes = 18 ∨ blockBytes = 34)
    (hrow : row < n) (hbi : bi < nb) (hoff : off < blockBytes) :
    let addr := (row * nb + bi) * blockBytes + off
    let totalBytes := n * nb * blockBytes
    let bpad := ((blockBytes + 7) / 8) * 8
    addr < totalBytes ∧
    addr / blockBytes = row * nb + bi ∧
    addr % blockBytes = off ∧
    (addr / blockBytes) / nb = row ∧
    (addr / blockBytes) % nb = bi ∧
    (addr / 4) * 4 + addr % 4 = addr ∧
    (addr % 4) * 8 ≤ 24 ∧
    addr / 4 < (totalBytes + 3) / 4 ∧
    blockBytes ≤ bpad ∧ bpad % 8 = 0 ∧ bpad - blockBytes < 8 := by
  dsimp only
  have hnbpos : 0 < nb := Nat.lt_of_le_of_lt (Nat.zero_le bi) hbi
  have hbbpos : 0 < blockBytes := by rcases hbb with rfl | rfl | rfl | rfl | rfl | rfl <;> omega
  have hblk_lt : row * nb + bi < n * nb := by
    have h1 : (row + 1) * nb ≤ n * nb := Nat.mul_le_mul_right nb hrow
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have haddr_lt : (row * nb + bi) * blockBytes + off < n * nb * blockBytes := by
    have h1 : (row * nb + bi + 1) * blockBytes ≤ (n * nb) * blockBytes :=
      Nat.mul_le_mul_right blockBytes hblk_lt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv_blk : ((row * nb + bi) * blockBytes + off) / blockBytes = row * nb + bi := by
    rw [Nat.mul_comm (row * nb + bi) blockBytes, Nat.mul_add_div hbbpos, Nat.div_eq_of_lt hoff, Nat.add_zero]
  have hmod_blk : ((row * nb + bi) * blockBytes + off) % blockBytes = off := by
    rw [Nat.mul_comm (row * nb + bi) blockBytes, Nat.mul_add_mod, Nat.mod_eq_of_lt hoff]
  have hdiv_row : (row * nb + bi) / nb = row := by
    rw [Nat.mul_comm row nb, Nat.mul_add_div hnbpos, Nat.div_eq_of_lt hbi, Nat.add_zero]
  have hmod_bi : (row * nb + bi) % nb = bi := by
    rw [Nat.mul_comm row nb, Nat.mul_add_mod, Nat.mod_eq_of_lt hbi]
  refine ⟨haddr_lt, hdiv_blk, hmod_blk, ?_, ?_, by omega, by omega, by omega, ?_, ?_, ?_⟩
  · rw [hdiv_blk]; exact hdiv_row
  · rw [hdiv_blk]; exact hmod_bi
  · rcases hbb with rfl | rfl | rfl | rfl | rfl | rfl <;> omega
  · rcases hbb with rfl | rfl | rfl | rfl | rfl | rfl <;> omega
  · rcases hbb with rfl | rfl | rfl | rfl | rfl | rfl <;> omega

end EurekaQuant.QuantBit
