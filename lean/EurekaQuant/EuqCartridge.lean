/-
  EurekaQuant Formal Proof Core — `.eukc` v1 Universal Quantization Cartridge & EUQ Format Proofs
  Formally certifies the 1:1 layouts, algebraic transforms, swizzle bijections, precision bounds,
  and container partition invariants of `eureka-quant` (`include/` & `src/`):
    - `euq_cartridge.h` (`.eukc` v1 `euq_writer_finalize` layout: 4096 B header, 256 B TOC entries,
      16 KiB `mmap` arena, 256 B-aligned non-overlapping payload spans)
    - `euq_llm.h` / `euq_llm.c` (`EuqBlockQ8_1` 48 B activation block, FWHT-64/128, split-plane LLM)
    - `euq_mm.h` / `euq_mm.c` (`EUQ-MM4` / `EUQ-MM8` outlier-channel-split, `K <= 65535` uint16_t map)
    - `euq_dit.h` / `euq_dit.c` (`EUQ-SVD4` 16x128 1024 B XOR-swizzle + `EUQ-StepMix` +2b residual)

  Registered machine-checked theorems (7 non-vacuous declarations):
    1. `euq_block_q8_1_48b_layout`:
       Exact 48 B `EuqBlockQ8_1` struct layout (`qs[32]` + `d:f32` + `s:f32` + `pad:u64`),
       16 B `LDG.128` alignment (`3 x uint4`), group-32 bijection, payload-vs-metadata isolation,
       and inter-block disjointness.
    2. `euq_fwht_norm_and_involutive`:
       Exact integer Rademacher + Sylvester FWHT orthogonality (`<Fwd x, Fwd y> = 2^k <x, y>`),
       left/right involution (`Inv (Fwd x) = Fwd (Inv x) = 2^k * x`), and radix-2 butterfly
       equivalence for EVERY power-of-2 order `2^k` (covering FWHT-4/8/64/128 at `k = 2, 3, 6, 7`).
    3. `euq_mm4_outlier_partition_bijection`:
       Exact disjoint ascending partition of `[0, K)` (`K <= 65535`, `uint16_t`-safe indices matching
       `euq_mm.c:245`) into FP16 outlier (`K_hot`) + quantized bulk (`K_bulk = K - K_hot`) planes
       with zero double-counting, complete coverage, `Nodup`, 64-element bulk padding, and exact
       split-lane GEMM dot-product conservation `⟨X_hot, W_hot⟩ + ⟨X_bulk, W_bulk⟩ = ⟨X, W⟩`.
    4. `euq_q4_xor_swizzle_16x128_bijection`:
       Exact invertibility of the `16 x 128 -> 1024 B x 2 nibbles` Q4 XOR-swizzle (`euq_dit.h:192`)
       AND companion `16 x 128 -> 512 B x 4 lanes` StepMix 2-bit residual XOR-swizzle.
    5. `euq_stepmix_precision_bounds`:
       Exact `q6 = 4*q4 + (u2 - 2)` nested range `[-30..29]`, lossless pack/unpack roundtrip via
       `euq_floor_div4(q6 + 2)` (`euq_dit.c:471,674-680,866-879`), strict lexicographic monotonicity,
       4x refinement error collapse (`|q6 - 4*q4| <= 2` -> `0`), and non-vacuous refusal witnesses.
    6. `euq_cartridge_contiguous_partition`:
       Strict non-overlapping `euq_writer_finalize` (`euq_cartridge.h:942-984`) layout partition:
       4096 B header, validated `metaOffset`, 256 B TOC, 16 KiB `mmap` arena, 256 B-aligned
       pairwise-disjoint payload table + concrete overlap, unaligned-arena, bad-meta-offset,
       and OOB refusal witnesses (strictly stronger than `euq_open_from_buffer`).
    7. `euq_llm_split_plane_256b_partition`:
       Under real `euq_llm_validate_spec` (`euq_llm.c:155-260`) preconditions (`N > 0`, `K > 0`,
       `K % 256 = 0`, `G ∈ {64, 128}`), proves exact plane counts (`2`/`3`), Plane 1 uniformly
       holding FP16 group scales `N * (K / G) * 2`, exact unpadded `effective_bpw` bit-width
       conservation (`16 * rawBytes * G = N * K * (weightHalfBits * G + 32)`), and 256 B-aligned
       strictly non-overlapping split planes across all 5 LLM `.eukc` formats.

  Zero unproven holes, zero custom assumptions, zero external dependencies.
-/
import EurekaQuant.Hadamard

namespace EurekaQuant.EuqCartridge

open EurekaQuant.Hadamard

/-! ### Core `.eukc` v1 & EUQ Constants (1:1 with `euq_cartridge.h`, `euq_llm.h`, `euq_dit.h`) -/

def EUQ_HEADER_BYTES : Nat := 4096
def EUQ_TENSOR_DESC_BYTES : Nat := 256
def EUQ_TENSOR_ALIGN : Nat := 256
def EUQ_PAGE_ALIGN : Nat := 16384

def EUQ_Q8_1_GROUP_SIZE : Nat := 32
def EUQ_Q8_1_QS_BYTES : Nat := 32
def EUQ_Q8_1_D_BYTES : Nat := 4
def EUQ_Q8_1_S_BYTES : Nat := 4
def EUQ_Q8_1_PAD_BYTES : Nat := 8
def EUQ_Q8_1_BLOCK_BYTES : Nat := 48
def EUQ_Q8_1_LDG128_ALIGN : Nat := 16

def EUQ_MM_MAX_K : Nat := 65535

def EUQ_DIT_TILE_N : Nat := 16
def EUQ_DIT_TILE_K : Nat := 128
def EUQ_DIT_Q4_TILE_BYTES : Nat := 1024
def EUQ_DIT_R2_TILE_BYTES : Nat := 512

/-- Exact alignment helper matching `euq_align_up` (`euq_cartridge.h:315`). -/
def euqAlignUp (v align : Nat) : Nat :=
  if align ≤ 1 then v
  else if v % align = 0 then v
  else v + (align - v % align)

theorem euqAlignUp_ge (v align : Nat) : v ≤ euqAlignUp v align := by
  unfold euqAlignUp
  split <;> try omega
  split <;> omega

theorem euqAlignUp_mod_eq_zero (v align : Nat) (h : 0 < align) :
    euqAlignUp v align % align = 0 := by
  unfold euqAlignUp
  split
  · have h1 : align = 1 := by omega
    subst h1
    exact Nat.mod_one v
  · split
    · assumption
    · have hlt : v % align < align := Nat.mod_lt v h
      have hsum : v + (align - v % align) = (v / align + 1) * align := by
        have hdiv := Nat.div_add_mod v align
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (v / align) align]
        omega
      rw [hsum, Nat.mul_mod_left]

theorem euqAlignUp_lt_add (v align : Nat) (h : 0 < align) :
    euqAlignUp v align < v + align := by
  unfold euqAlignUp
  split
  · omega
  · split
    · omega
    · have hpos : 0 < v % align := by omega
      have hlt : v % align < align := Nat.mod_lt v h
      omega

/-! ### 1. Exact 48 B `EuqBlockQ8_1` Layout & Group-32 Coverage (`euq_llm.h:77-88`) -/

def euqQ8OffQs : Nat := 0
def euqQ8OffD : Nat := euqQ8OffQs + EUQ_Q8_1_QS_BYTES
def euqQ8OffS : Nat := euqQ8OffD + EUQ_Q8_1_D_BYTES
def euqQ8OffPad : Nat := euqQ8OffS + EUQ_Q8_1_S_BYTES
def euqQ8StructEnd : Nat := euqQ8OffPad + EUQ_Q8_1_PAD_BYTES

def euqQ8BlockOf (k : Nat) : Nat := k / EUQ_Q8_1_GROUP_SIZE
def euqQ8LaneOf (k : Nat) : Nat := k % EUQ_Q8_1_GROUP_SIZE
def euqQ8FlatIdx (b lane : Nat) : Nat := b * EUQ_Q8_1_GROUP_SIZE + lane
def euqQ8RowBytes (K : Nat) : Nat := (K / EUQ_Q8_1_GROUP_SIZE) * EUQ_Q8_1_BLOCK_BYTES
def euqQ8ElemByteOff (b lane : Nat) : Nat := b * EUQ_Q8_1_BLOCK_BYTES + lane

/-- Theorem 1: Exact 48-byte `EuqBlockQ8_1` field layout, 16-byte `LDG.128` alignment (`3 x uint4`),
    exact group-32 element-to-(block, lane) bijection, payload-vs-metadata isolation, and
    strict inter-block disjointness across arbitrary `K` divisible by 32. -/
theorem euq_block_q8_1_48b_layout (K : Nat) (hK : K % EUQ_Q8_1_GROUP_SIZE = 0) :
    (euqQ8OffD = 32 ∧ euqQ8OffS = 36 ∧ euqQ8OffPad = 40 ∧
     euqQ8StructEnd = EUQ_Q8_1_BLOCK_BYTES ∧
     euqQ8StructEnd % EUQ_Q8_1_LDG128_ALIGN = 0 ∧
     euqQ8StructEnd / EUQ_Q8_1_LDG128_ALIGN = 3 ∧
     euqQ8OffD % 4 = 0 ∧ euqQ8OffS % 4 = 0 ∧ euqQ8OffPad % 8 = 0) ∧
    (euqQ8RowBytes K % EUQ_Q8_1_LDG128_ALIGN = 0 ∧ 2 * euqQ8RowBytes K = 3 * K) ∧
    (∀ k, k < K →
      euqQ8BlockOf k < K / EUQ_Q8_1_GROUP_SIZE ∧
      euqQ8LaneOf k < EUQ_Q8_1_GROUP_SIZE ∧
      euqQ8FlatIdx (euqQ8BlockOf k) (euqQ8LaneOf k) = k) ∧
    (∀ b lane, b < K / EUQ_Q8_1_GROUP_SIZE → lane < EUQ_Q8_1_GROUP_SIZE →
      euqQ8FlatIdx b lane < K ∧
      euqQ8BlockOf (euqQ8FlatIdx b lane) = b ∧
      euqQ8LaneOf (euqQ8FlatIdx b lane) = lane ∧
      euqQ8ElemByteOff b lane < b * EUQ_Q8_1_BLOCK_BYTES + euqQ8OffD ∧
      b * EUQ_Q8_1_BLOCK_BYTES + EUQ_Q8_1_BLOCK_BYTES ≤ euqQ8RowBytes K) ∧
    (∀ b1 b2, b1 ≠ b2 →
      b1 * EUQ_Q8_1_BLOCK_BYTES + EUQ_Q8_1_BLOCK_BYTES ≤ b2 * EUQ_Q8_1_BLOCK_BYTES ∨
      b2 * EUQ_Q8_1_BLOCK_BYTES + EUQ_Q8_1_BLOCK_BYTES ≤ b1 * EUQ_Q8_1_BLOCK_BYTES) := by
  unfold EUQ_Q8_1_GROUP_SIZE at hK ⊢
  unfold euqQ8OffD euqQ8OffS euqQ8OffPad euqQ8StructEnd
  unfold euqQ8OffQs
  unfold euqQ8BlockOf euqQ8LaneOf euqQ8FlatIdx euqQ8RowBytes euqQ8ElemByteOff
  unfold EUQ_Q8_1_GROUP_SIZE EUQ_Q8_1_QS_BYTES EUQ_Q8_1_D_BYTES EUQ_Q8_1_S_BYTES
  unfold EUQ_Q8_1_PAD_BYTES EUQ_Q8_1_BLOCK_BYTES EUQ_Q8_1_LDG128_ALIGN
  refine ⟨by decide, by omega, ?_, ?_, ?_⟩
  · intro k hk; omega
  · intro b lane hb hlane; omega
  · intro b1 b2 hne; omega

/-! ### 2. Exact Integer Rademacher + FWHT Orthogonality & Involution (`euq_llm.c`, `euq_mm.c`, `euq_dit.c`) -/

/-- Valid Rademacher sign assignment `sgn : Nat → Int` taking values strictly in `{+1, -1}`. -/
def isRademacherSign (sgn : Nat → Int) : Prop :=
  ∀ i, sgn i = 1 ∨ sgn i = -1

private theorem rademacher_sq_one {sgn : Nat → Int} (hs : isRademacherSign sgn) (i : Nat) :
    sgn i * sgn i = 1 := by
  rcases hs i with h | h <;> rw [h] <;> decide

/-- Diagonal Rademacher sign flip `diag(sgn) * v`. -/
def rademacherDiag (sgn : Nat → Int) (v : Nat → Int) : Nat → Int :=
  fun i => sgn i * v i

/-- Forward Rademacher + Sylvester FWHT of order `2^k`: `H_k (diag(sgn) v)`
    (exact integer model of `euq_fwht_forward` in `euq_llm.c:280`, `euq_mm_fwht64_forward` in
    `euq_mm.c:107`, and `euq_dit_rht64_rows` in `euq_dit.c:180`). -/
def euqFwhtFwd (k : Nat) (sgn : Nat → Int) (v : Nat → Int) : Nat → Int :=
  matVec (H k) (2 ^ k) (rademacherDiag sgn v)

/-- Inverse Rademacher + Sylvester FWHT of order `2^k`: `diag(sgn) (H_k v)`
    (exact integer model of `euq_fwht_inverse` in `euq_llm.c:292` and `euq_mm_fwht64_inverse`). -/
def euqFwhtInv (k : Nat) (sgn : Nat → Int) (v : Nat → Int) : Nat → Int :=
  rademacherDiag sgn (matVec (H k) (2 ^ k) v)

/-- Theorem 2: Exact integer Rademacher + Sylvester FWHT orthogonality (`<Fwd x, Fwd y> = 2^k <x, y>`,
    giving L2-norm scaling at `y = x`), left/right involution (`Inv (Fwd x) = Fwd (Inv x) = 2^k * x`),
    and radix-2 butterfly equivalence for EVERY order `2^k` (including FWHT-4/8/64/128 at `k = 2, 3, 6, 7`). -/
theorem euq_fwht_norm_and_involutive (k : Nat) (sgn : Nat → Int) (hs : isRademacherSign sgn) :
    (∀ x y : Nat → Int,
      dot (2 ^ k) (euqFwhtFwd k sgn x) (euqFwhtFwd k sgn y) =
      ((2 ^ k : Nat) : Int) * dot (2 ^ k) x y) ∧
    (∀ (x : Nat → Int) (i : Nat), i < 2 ^ k →
      euqFwhtInv k sgn (euqFwhtFwd k sgn x) i = ((2 ^ k : Nat) : Int) * x i ∧
      euqFwhtFwd k sgn (euqFwhtInv k sgn x) i = ((2 ^ k : Nat) : Int) * x i ∧
      applyStages (List.range k) (rademacherDiag sgn x) i = euqFwhtFwd k sgn x i) := by
  refine ⟨?_, ?_⟩
  · intro x y
    unfold euqFwhtFwd
    rw [hadamard_dot_inv k (rademacherDiag sgn x) (rademacherDiag sgn y)]
    congr 1
    unfold dot rademacherDiag
    apply sumRange_congr
    intro i _
    have hsq : sgn i * sgn i = 1 := rademacher_sq_one hs i
    have hre : sgn i * x i * (sgn i * y i) = (sgn i * sgn i) * (x i * y i) := by
      calc sgn i * x i * (sgn i * y i)
          = sgn i * (x i * (sgn i * y i)) := Int.mul_assoc _ _ _
        _ = sgn i * (sgn i * (x i * y i)) := by
              congr 1
              rw [← Int.mul_assoc, Int.mul_comm (x i) (sgn i), Int.mul_assoc]
        _ = (sgn i * sgn i) * (x i * y i) := (Int.mul_assoc _ _ _).symm
    rw [hre, hsq, Int.one_mul]
  · intro x i hi
    refine ⟨?_, ?_, applyStages_range_eq_H k (rademacherDiag sgn x) i hi⟩
    · unfold euqFwhtInv euqFwhtFwd rademacherDiag
      rw [hadamard_involution k (fun j => sgn j * x j) i hi]
      have hsq : sgn i * sgn i = 1 := rademacher_sq_one hs i
      calc sgn i * (((2 ^ k : Nat) : Int) * (sgn i * x i))
          = ((2 ^ k : Nat) : Int) * (sgn i * (sgn i * x i)) := by
              rw [← Int.mul_assoc, Int.mul_comm (sgn i) ((2 ^ k : Nat) : Int), Int.mul_assoc]
        _ = ((2 ^ k : Nat) : Int) * ((sgn i * sgn i) * x i) := by rw [Int.mul_assoc]
        _ = ((2 ^ k : Nat) : Int) * x i := by rw [hsq, Int.one_mul]
    · unfold euqFwhtFwd euqFwhtInv rademacherDiag
      have hdiag : (fun j => sgn j * (sgn j * matVec (H k) (2 ^ k) x j)) = matVec (H k) (2 ^ k) x := by
        funext j
        have hsq : sgn j * sgn j = 1 := rademacher_sq_one hs j
        rw [← Int.mul_assoc, hsq, Int.one_mul]
      rw [hdiag]
      exact hadamard_involution k x i hi

/-! ### 3. EUQ-MM4 / EUQ-MM8 Outlier + Bulk Channel Partition Bijection (`euq_mm.c:243-323`) -/

/-- Sorted FP16 hot-channel index list (`hot_idx[0..K_hot)` in `euq_mm.c`). -/
def mm4HotChannels (K : Nat) (isHot : Nat → Bool) : List Nat :=
  (List.range K).filter isHot

/-- Sorted quantized bulk-channel index list (`bulk_idx[0..K_bulk)` in `euq_mm.c`). -/
def mm4BulkChannels (K : Nat) (isHot : Nat → Bool) : List Nat :=
  (List.range K).filter (fun k => !isHot k)

/-- Plane 3 concatenated channel permutation map `chan_map = hot_idx ++ bulk_idx`. -/
def mm4ChanMap (K : Nat) (isHot : Nat → Bool) : List Nat :=
  mm4HotChannels K isHot ++ mm4BulkChannels K isHot

/-- Exact finite sum of `f` over an arbitrary channel index list. -/
def sumOverList (xs : List Nat) (f : Nat → Int) : Int :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumOverList rest f

private theorem sumOverList_append (xs ys : List Nat) (f : Nat → Int) :
    sumOverList (xs ++ ys) f = sumOverList xs f + sumOverList ys f := by
  induction xs with
  | nil => simp [sumOverList]
  | cons x rest ih =>
    simp only [List.cons_append, sumOverList, ih]
    omega

private theorem range_pairwise_lt (K : Nat) : List.Pairwise (· < ·) (List.range K) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [List.range_succ, List.pairwise_append]
    refine ⟨ih, by simp, ?_⟩
    intro a ha b hb
    rw [List.mem_range] at ha
    simp only [List.mem_singleton] at hb
    subst hb
    exact ha

private theorem pairwise_lt_filter (p : Nat → Bool) (xs : List Nat)
    (h : List.Pairwise (· < ·) xs) : List.Pairwise (· < ·) (xs.filter p) := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    rw [List.pairwise_cons] at h
    simp only [List.filter]
    cases hp : p x
    · exact ih h.2
    · rw [List.pairwise_cons]
      refine ⟨?_, ih h.2⟩
      intro y hy
      rw [List.mem_filter] at hy
      exact h.1 y hy.1

private theorem pairwise_lt_nodup (xs : List Nat) (h : List.Pairwise (· < ·) xs) : xs.Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons x rest ih =>
    rw [List.pairwise_cons] at h
    rw [List.nodup_cons]
    refine ⟨?_, ih h.2⟩
    intro hx
    have hlt := h.1 x hx
    omega

private theorem filter_split_length (xs : List Nat) (p : Nat → Bool) :
    (xs.filter p).length + (xs.filter (fun k => !p k)).length = xs.length := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.filter, List.length_cons]
    cases hp : p x <;> simp <;> omega

private theorem mm4_split_sum_eq_sumRange (K : Nat) (isHot : Nat → Bool) (f : Nat → Int) :
    sumOverList (mm4HotChannels K isHot) f + sumOverList (mm4BulkChannels K isHot) f =
    sumRange K f := by
  unfold mm4HotChannels mm4BulkChannels
  induction K with
  | zero => simp [sumOverList, sumRange]
  | succ K ih =>
    rw [List.range_succ, List.filter_append, List.filter_append,
        sumOverList_append, sumOverList_append]
    simp only [sumRange, List.filter]
    cases hp : isHot K <;> simp [sumOverList] <;> omega

/-- Theorem 3: EUQ-MM4 / EUQ-MM8 outlier-vs-bulk channel partition (`euq_mm.c:243-295`,
    with `K <= 65535` matching the `uint16_t` `chan_map` guard at `euq_mm.c:245`) is an exact
    bijection between `[0, K)` and `hot_idx ++ bulk_idx` with zero double-counting, complete
    coverage, lossless `uint16_t` index bounds (`< 65536`), `Nodup`, strictly ascending per-plane
    ordering, 64-element bulk padding bound, and exact split-plane GEMM dot-product conservation
    `⟨X_hot, W_hot⟩ + ⟨X_bulk, W_bulk⟩ = ⟨X, W⟩`. -/
theorem euq_mm4_outlier_partition_bijection (K : Nat) (hK : K ≤ EUQ_MM_MAX_K)
    (isHot : Nat → Bool) (x w : Nat → Int) :
    ((mm4HotChannels K isHot).length + (mm4BulkChannels K isHot).length = K ∧
     (mm4ChanMap K isHot).length = K ∧
     (mm4BulkChannels K isHot).length ≤ euqAlignUp (mm4BulkChannels K isHot).length 64 ∧
     euqAlignUp (mm4BulkChannels K isHot).length 64 % 64 = 0) ∧
    (∀ k, ¬ (k ∈ mm4HotChannels K isHot ∧ k ∈ mm4BulkChannels K isHot)) ∧
    ((∀ k, k ∈ mm4ChanMap K isHot ↔ k < K) ∧
     (∀ k, k ∈ mm4ChanMap K isHot → k < 65536)) ∧
    ((mm4HotChannels K isHot).Nodup ∧
     (mm4BulkChannels K isHot).Nodup ∧
     (mm4ChanMap K isHot).Nodup) ∧
    (List.Pairwise (· < ·) (mm4HotChannels K isHot) ∧
     List.Pairwise (· < ·) (mm4BulkChannels K isHot)) ∧
    (sumOverList (mm4HotChannels K isHot) (fun k => x k * w k) +
     sumOverList (mm4BulkChannels K isHot) (fun k => x k * w k) =
     dot K x w) := by
  have hlen : (mm4HotChannels K isHot).length + (mm4BulkChannels K isHot).length = K := by
    unfold mm4HotChannels mm4BulkChannels
    rw [filter_split_length, List.length_range]
  have hdisj : ∀ k, ¬ (k ∈ mm4HotChannels K isHot ∧ k ∈ mm4BulkChannels K isHot) := by
    intro k ⟨hh, hb⟩
    unfold mm4HotChannels at hh
    unfold mm4BulkChannels at hb
    rw [List.mem_filter] at hh hb
    cases hp : isHot k
    · rw [hp] at hh; exact Bool.false_ne_true hh.2
    · rw [hp] at hb; simp at hb
  have hmem : ∀ k, k ∈ mm4ChanMap K isHot ↔ k < K := by
    intro k
    unfold mm4ChanMap mm4HotChannels mm4BulkChannels
    rw [List.mem_append, List.mem_filter, List.mem_filter, List.mem_range]
    cases hp : isHot k <;> simp
  have hpwH : List.Pairwise (· < ·) (mm4HotChannels K isHot) :=
    pairwise_lt_filter isHot (List.range K) (range_pairwise_lt K)
  have hpwB : List.Pairwise (· < ·) (mm4BulkChannels K isHot) :=
    pairwise_lt_filter (fun k => !isHot k) (List.range K) (range_pairwise_lt K)
  have hndH : (mm4HotChannels K isHot).Nodup := pairwise_lt_nodup _ hpwH
  have hndB : (mm4BulkChannels K isHot).Nodup := pairwise_lt_nodup _ hpwB
  have hndMap : (mm4ChanMap K isHot).Nodup := by
    unfold mm4ChanMap
    rw [List.nodup_append]
    refine ⟨hndH, hndB, ?_⟩
    intro a ha b hb hab
    subst hab
    exact hdisj a ⟨ha, hb⟩
  refine ⟨?_, hdisj, ⟨hmem, ?_⟩, ⟨hndH, hndB, hndMap⟩, ⟨hpwH, hpwB⟩, ?_⟩
  · refine ⟨hlen, ?_, euqAlignUp_ge _ 64, euqAlignUp_mod_eq_zero _ 64 (by omega)⟩
    unfold mm4ChanMap
    rw [List.length_append]
    exact hlen
  · intro k hk
    have hlt : k < K := (hmem k).mp hk
    unfold EUQ_MM_MAX_K at hK
    omega
  · unfold dot
    exact mm4_split_sum_eq_sumRange K isHot (fun k => x k * w k)

/-! ### 4. 16x128 1024 B Q4 XOR-Swizzle & 512 B StepMix R2 XOR-Swizzle Bijections (`euq_dit.h:192`) -/

/-- Exact 64-byte row XOR swizzle matching `euq_dit_swiz64_b_host(r, c16)` in `euq_dit.h:192`:
    `(r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4)`. -/
def euqDitSwiz64B (r c16 : Nat) : Nat :=
  (r <<< 6) ||| ((c16 ^^^ ((r >>> 1) &&& 3)) <<< 4)

/-- Byte offset in `[0, 1024)` for logical `(r, j) ∈ [0, 16) × [0, 128)` (`euq_dit.c:686,861`). -/
def euqQ4SwizByteOff (r j : Nat) : Nat :=
  euqDitSwiz64B r (j >>> 5) + ((j &&& 31) >>> 1)

/-- Nibble selector (`0` = low nibble, `1` = high nibble) matching `(in_c16 & 1)` (`euq_dit.c:688,862`). -/
def euqQ4SwizNibSel (j : Nat) : Nat :=
  j &&& 1

/-- Exact inverse of `(euqQ4SwizByteOff, euqQ4SwizNibSel)` mapping `[0, 1024) × [0, 2) → [0, 16) × [0, 128)`. -/
def euqQ4Unswizzle (byteOff nibSel : Nat) : Nat × Nat :=
  let r := byteOff / 64
  let c16Phys := (byteOff / 16) % 4
  let c16Log := c16Phys ^^^ ((r / 2) % 4)
  let byteIn16 := byteOff % 16
  (r, c16Log * 32 + byteIn16 * 2 + nibSel)

/-- StepMix 2-bit residual byte offset in `[0, 512)` (`euq_dit.c:695,875`). -/
def euqR2SwizByteOff (r j : Nat) : Nat :=
  let c16Log := j >>> 5
  let inC16 := j &&& 31
  let c16Phys := c16Log ^^^ ((r >>> 1) &&& 3)
  r * 32 + c16Phys * 8 + (inC16 >>> 2)

/-- StepMix 2-bit residual intra-byte lane in `[0, 4)` (`euq_dit.c:696,876`). -/
def euqR2SwizLane (j : Nat) : Nat :=
  j &&& 3

/-- Exact inverse of `(euqR2SwizByteOff, euqR2SwizLane)` mapping `[0, 512) × [0, 4) → [0, 16) × [0, 128)`. -/
def euqR2Unswizzle (byteOff lane : Nat) : Nat × Nat :=
  let r := byteOff / 32
  let c16Phys := (byteOff / 8) % 4
  let c16Log := c16Phys ^^^ ((r / 2) % 4)
  let byteIn8 := byteOff % 8
  (r, c16Log * 32 + byteIn8 * 4 + lane)

private theorem swiz64_core_facts :
    ∀ r : Fin 16, ∀ c : Fin 4,
      (c.val ^^^ ((r.val >>> 1) &&& 3)) < 4 ∧
      euqDitSwiz64B r.val c.val = r.val * 64 + (c.val ^^^ ((r.val >>> 1) &&& 3)) * 16 ∧
      ((c.val ^^^ ((r.val >>> 1) &&& 3)) ^^^ ((r.val / 2) % 4)) = c.val ∧
      ((c.val ^^^ ((r.val / 2) % 4)) ^^^ ((r.val >>> 1) &&& 3)) = c.val ∧
      (c.val ^^^ ((r.val / 2) % 4)) < 4 := by
  decide

private theorem j_decomp_128 :
    ∀ j : Fin 128,
      j.val >>> 5 = j.val / 32 ∧
      j.val &&& 31 = j.val % 32 ∧
      (j.val &&& 31) >>> 1 = (j.val % 32) / 2 ∧
      (j.val &&& 31) >>> 2 = (j.val % 32) / 4 ∧
      j.val &&& 1 = j.val % 2 ∧
      j.val &&& 3 = j.val % 4 := by
  decide

/-- Theorem 4: Exact bijectivity (bounds + left inverse + right inverse) of the 16x128 1024 B Q4
    XOR-swizzle (`euq_dit_swiz64_b_host`, `euq_dit.h:192`) and companion 16x128 512 B StepMix R2
    XOR-swizzle (`euq_dit.c:694-698,872-877`). -/
theorem euq_q4_xor_swizzle_16x128_bijection :
    (∀ r j, r < EUQ_DIT_TILE_N → j < EUQ_DIT_TILE_K →
      euqQ4SwizByteOff r j < EUQ_DIT_Q4_TILE_BYTES ∧
      euqQ4SwizNibSel j < 2 ∧
      euqQ4Unswizzle (euqQ4SwizByteOff r j) (euqQ4SwizNibSel j) = (r, j)) ∧
    (∀ byteOff nibSel, byteOff < EUQ_DIT_Q4_TILE_BYTES → nibSel < 2 →
      let p := euqQ4Unswizzle byteOff nibSel
      p.1 < EUQ_DIT_TILE_N ∧ p.2 < EUQ_DIT_TILE_K ∧
      euqQ4SwizByteOff p.1 p.2 = byteOff ∧
      euqQ4SwizNibSel p.2 = nibSel) ∧
    (∀ r j, r < EUQ_DIT_TILE_N → j < EUQ_DIT_TILE_K →
      euqR2SwizByteOff r j < EUQ_DIT_R2_TILE_BYTES ∧
      euqR2SwizLane j < 4 ∧
      euqR2Unswizzle (euqR2SwizByteOff r j) (euqR2SwizLane j) = (r, j)) ∧
    (∀ byteOff lane, byteOff < EUQ_DIT_R2_TILE_BYTES → lane < 4 →
      let p := euqR2Unswizzle byteOff lane
      p.1 < EUQ_DIT_TILE_N ∧ p.2 < EUQ_DIT_TILE_K ∧
      euqR2SwizByteOff p.1 p.2 = byteOff ∧
      euqR2SwizLane p.2 = lane) := by
  unfold EUQ_DIT_TILE_N EUQ_DIT_TILE_K EUQ_DIT_Q4_TILE_BYTES EUQ_DIT_R2_TILE_BYTES
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r j hr hj
    have hjf := j_decomp_128 ⟨j, hj⟩
    have hc : j / 32 < 4 := by omega
    have hsw := swiz64_core_facts ⟨r, hr⟩ ⟨j / 32, hc⟩
    unfold euqQ4SwizByteOff euqQ4SwizNibSel euqQ4Unswizzle
    dsimp only at hjf hsw ⊢
    rw [hjf.1, hjf.2.2.1, hjf.2.2.2.2.1, hsw.2.1]
    have hcp : (j / 32) ^^^ ((r >>> 1) &&& 3) < 4 := hsw.1
    have hinv : ((j / 32) ^^^ ((r >>> 1) &&& 3)) ^^^ ((r / 2) % 4) = j / 32 := hsw.2.2.1
    have hoff_div64 : (r * 64 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 16 + (j % 32) / 2) / 64 = r := by omega
    have hoff_div16_mod4 :
        ((r * 64 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 16 + (j % 32) / 2) / 16) % 4 =
        ((j / 32) ^^^ ((r >>> 1) &&& 3)) := by omega
    have hoff_mod16 :
        (r * 64 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 16 + (j % 32) / 2) % 16 = (j % 32) / 2 := by omega
    refine ⟨by omega, by omega, ?_⟩
    rw [hoff_div64, hoff_div16_mod4, hinv, hoff_mod16]
    apply Prod.ext
    · rfl
    · omega
  · intro byteOff nibSel hbo hnib
    unfold euqQ4Unswizzle
    dsimp only
    let r := byteOff / 64
    let cp := (byteOff / 16) % 4
    let cl := cp ^^^ ((r / 2) % 4)
    let b16 := byteOff % 16
    have hr : r < 16 := by omega
    have hcp : cp < 4 := by omega
    have hsw := swiz64_core_facts ⟨r, hr⟩ ⟨cp, hcp⟩
    dsimp only at hsw
    have hcl : cl < 4 := hsw.2.2.2.2
    let j := cl * 32 + b16 * 2 + nibSel
    have hj : j < 128 := by omega
    have hjf := j_decomp_128 ⟨j, hj⟩
    have hsw2 := swiz64_core_facts ⟨r, hr⟩ ⟨cl, hcl⟩
    dsimp only at hjf hsw2
    have hj_div32 : j / 32 = cl := by omega
    have hj_mod32_div2 : (j % 32) / 2 = b16 := by omega
    have hj_mod2 : j % 2 = nibSel := by omega
    refine ⟨hr, hj, ?_, ?_⟩
    · unfold euqQ4SwizByteOff
      change euqDitSwiz64B r (j >>> 5) + ((j &&& 31) >>> 1) = byteOff
      rw [hjf.1, hjf.2.2.1, hj_div32, hj_mod32_div2, hsw2.2.1]
      have hback : cl ^^^ ((r >>> 1) &&& 3) = cp := hsw.2.2.2.1
      rw [hback]
      omega
    · unfold euqQ4SwizNibSel
      change j &&& 1 = nibSel
      rw [hjf.2.2.2.2.1, hj_mod2]
  · intro r j hr hj
    have hjf := j_decomp_128 ⟨j, hj⟩
    have hc : j / 32 < 4 := by omega
    have hsw := swiz64_core_facts ⟨r, hr⟩ ⟨j / 32, hc⟩
    unfold euqR2SwizByteOff euqR2SwizLane euqR2Unswizzle
    dsimp only at hjf hsw ⊢
    rw [hjf.1, hjf.2.2.2.1, hjf.2.2.2.2.2]
    have hcp : (j / 32) ^^^ ((r >>> 1) &&& 3) < 4 := hsw.1
    have hinv : ((j / 32) ^^^ ((r >>> 1) &&& 3)) ^^^ ((r / 2) % 4) = j / 32 := hsw.2.2.1
    have hoff_div32 : (r * 32 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 8 + (j % 32) / 4) / 32 = r := by omega
    have hoff_div8_mod4 :
        ((r * 32 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 8 + (j % 32) / 4) / 8) % 4 =
        ((j / 32) ^^^ ((r >>> 1) &&& 3)) := by omega
    have hoff_mod8 :
        (r * 32 + ((j / 32) ^^^ ((r >>> 1) &&& 3)) * 8 + (j % 32) / 4) % 8 = (j % 32) / 4 := by omega
    refine ⟨by omega, by omega, ?_⟩
    rw [hoff_div32, hoff_div8_mod4, hinv, hoff_mod8]
    apply Prod.ext
    · rfl
    · omega
  · intro byteOff lane hbo hlane
    unfold euqR2Unswizzle
    dsimp only
    let r := byteOff / 32
    let cp := (byteOff / 8) % 4
    let cl := cp ^^^ ((r / 2) % 4)
    let b8 := byteOff % 8
    have hr : r < 16 := by omega
    have hcp : cp < 4 := by omega
    have hsw := swiz64_core_facts ⟨r, hr⟩ ⟨cp, hcp⟩
    dsimp only at hsw
    have hcl : cl < 4 := hsw.2.2.2.2
    let j := cl * 32 + b8 * 4 + lane
    have hj : j < 128 := by omega
    have hjf := j_decomp_128 ⟨j, hj⟩
    dsimp only at hjf
    have hj_div32 : j / 32 = cl := by omega
    have hj_mod32_div4 : (j % 32) / 4 = b8 := by omega
    have hj_mod4 : j % 4 = lane := by omega
    refine ⟨hr, hj, ?_, ?_⟩
    · unfold euqR2SwizByteOff
      change r * 32 + (((j >>> 5) ^^^ ((r >>> 1) &&& 3)) * 8) + ((j &&& 31) >>> 2) = byteOff
      rw [hjf.1, hjf.2.2.2.1, hj_div32, hj_mod32_div4]
      have hback : cl ^^^ ((r >>> 1) &&& 3) = cp := hsw.2.2.2.1
      rw [hback]
      omega
    · unfold euqR2SwizLane
      change j &&& 3 = lane
      rw [hjf.2.2.2.2.2, hj_mod4]

/-! ### 5. EUQ-StepMix Nested 4-bit + 2-bit Residual Precision Bounds (`euq_dit.c:471,674-680,866-879`) -/

def euqClampInt (v lo hi : Int) : Int :=
  if v < lo then lo else if v > hi then hi else v

/-- Exact floor division by 4 matching `euq_floor_div4(x)` in `euq_dit.c:471`. -/
def euqFloorDiv4 (x : Int) : Int :=
  if x ≥ 0 then x / 4 else -((-x + 3) / 4)

/-- Exact StepMix W4+2 register decode matching `euq_unpack_q6` (`euq_dit.c:877`):
    `q6 = 4 * q4 + (u2 - 2)`. -/
def stepMixDecode (q4 : Int) (u2 : Nat) : Int :=
  4 * q4 + ((u2 : Int) - 2)

/-- Exact StepMix pack matching `euq_svd4_pack` (`euq_dit.c:676-679`). -/
def stepMixEncode (q6 : Int) : Int × Nat :=
  let q6c := euqClampInt q6 (-30) 29
  let q4 := euqClampInt (euqFloorDiv4 (q6c + 2)) (-7) 7
  let r2 := euqClampInt (q6c - 4 * q4) (-2) 1
  (q4, (r2 + 2).toNat)

/-- Range guard for valid StepMix `(q4, u2)` code pairs (`q4 ∈ [-7, 7]`, `u2 ∈ [0, 3]`). -/
def stepMixCodeValid (q4 : Int) (u2 : Nat) : Bool :=
  decide (-7 ≤ q4 ∧ q4 ≤ 7 ∧ u2 ≤ 3)

private theorem euqFloorDiv4_exact (x : Int) :
    4 * euqFloorDiv4 x ≤ x ∧ x ≤ 4 * euqFloorDiv4 x + 3 := by
  unfold euqFloorDiv4
  split <;> omega

/-- Theorem 5: EUQ-StepMix 2-bit/4-bit residual range `[-2..1]` & `[-30..29]`, lossless 60-level
    pack/unpack roundtrip, exact 4x residual error collapse (`<= 2 -> 0`), strict lexicographic
    monotonicity/injectivity, and concrete negative refusal witnesses (out-of-range saturation
    and invalid code guard rejection). -/
theorem euq_stepmix_precision_bounds :
    (∀ (q4 : Int) (u2 : Nat), -7 ≤ q4 → q4 ≤ 7 → u2 ≤ 3 →
      -2 ≤ ((u2 : Int) - 2) ∧ ((u2 : Int) - 2) ≤ 1 ∧
      -30 ≤ stepMixDecode q4 u2 ∧ stepMixDecode q4 u2 ≤ 29) ∧
    (∀ q6 : Int, -30 ≤ q6 → q6 ≤ 29 →
      let p := stepMixEncode q6
      stepMixCodeValid p.1 p.2 = true ∧
      stepMixDecode p.1 p.2 = q6 ∧
      -2 ≤ q6 - 4 * p.1 ∧ q6 - 4 * p.1 ≤ 1 ∧
      Int.natAbs (q6 - stepMixDecode p.1 p.2) = 0 ∧
      Int.natAbs (q6 - 4 * p.1) ≤ 2) ∧
    (∀ (q4a q4b : Int) (u2a u2b : Nat),
      -7 ≤ q4a → q4a ≤ 7 → -7 ≤ q4b → q4b ≤ 7 → u2a ≤ 3 → u2b ≤ 3 →
      (q4a < q4b ∨ (q4a = q4b ∧ u2a < u2b)) →
      stepMixDecode q4a u2a < stepMixDecode q4b u2b) ∧
    -- Negative refusal & saturation witnesses (non-vacuous):
    ((∀ (q4 : Int) (u2 : Nat), -7 ≤ q4 → q4 ≤ 7 → u2 ≤ 3 →
        stepMixDecode q4 u2 ≠ 30 ∧ stepMixDecode q4 u2 ≠ -31) ∧
     stepMixDecode (stepMixEncode 30).1 (stepMixEncode 30).2 = 29 ∧
     stepMixDecode (stepMixEncode (-31)).1 (stepMixEncode (-31)).2 = -30 ∧
     stepMixCodeValid 0 4 = false ∧
     stepMixCodeValid 8 0 = false ∧
     stepMixCodeValid (-8) 0 = false) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q4 u2 h1 h2 h3
    unfold stepMixDecode
    omega
  · intro q6 hlo hhi
    unfold stepMixEncode stepMixCodeValid stepMixDecode euqClampInt
    have hfd := euqFloorDiv4_exact (q6 + 2)
    have hfd_lo : -7 ≤ euqFloorDiv4 (q6 + 2) := by omega
    have hfd_hi : euqFloorDiv4 (q6 + 2) ≤ 7 := by omega
    have hrem_lo : -2 ≤ q6 - 4 * euqFloorDiv4 (q6 + 2) := by omega
    have hrem_hi : q6 - 4 * euqFloorDiv4 (q6 + 2) ≤ 1 := by omega
    have hc1 : (if q6 < -30 then -30 else if q6 > 29 then 29 else q6) = q6 := by omega
    dsimp only
    rw [hc1]
    have hc2 : (if euqFloorDiv4 (q6 + 2) < -7 then -7
                else if euqFloorDiv4 (q6 + 2) > 7 then 7
                else euqFloorDiv4 (q6 + 2)) = euqFloorDiv4 (q6 + 2) := by omega
    rw [hc2]
    have hc3 : (if q6 - 4 * euqFloorDiv4 (q6 + 2) < -2 then -2
                else if q6 - 4 * euqFloorDiv4 (q6 + 2) > 1 then 1
                else q6 - 4 * euqFloorDiv4 (q6 + 2)) = q6 - 4 * euqFloorDiv4 (q6 + 2) := by omega
    rw [hc3]
    refine ⟨?_, ?_, hrem_lo, hrem_hi, ?_, ?_⟩
    · simp only [decide_eq_true_eq]
      omega
    · omega
    · omega
    · omega
  · intro q4a q4b u2a u2b _ _ _ _ hu2a hu2b hlt
    unfold stepMixDecode
    rcases hlt with h1 | ⟨h2, h3⟩ <;> omega
  · refine ⟨?_, by decide, by decide, by decide, by decide, by decide⟩
    intro q4 u2 h1 h2 h3
    unfold stepMixDecode
    omega

/-! ### 6. Strict Contiguous Non-Overlapping `.eukc` v1 Writer Partition (`euq_cartridge.h:942-984`) -/

/-- Byte span `[off, off + size)` inside the `.eukc` v1 payload arena. -/
structure PayloadSpan where
  off  : Nat
  size : Nat
deriving Repr, DecidableEq, BEq

/-- Pairwise disjointness predicate for two payload spans. -/
def spansDisjoint (a b : PayloadSpan) : Bool :=
  decide (a.off + a.size ≤ b.off ∨ b.off + b.size ≤ a.off)

/-- Sequential 256 B-aligned arena packer matching `euq_writer_finalize` (`euq_cartridge.h:975-982`). -/
def packArenaSpansAux (cur : Nat) : List Nat → List PayloadSpan × Nat
  | [] => ([], euqAlignUp cur EUQ_TENSOR_ALIGN)
  | sz :: rest =>
      let off := euqAlignUp cur EUQ_TENSOR_ALIGN
      let (tail, total) := packArenaSpansAux (off + sz) rest
      ({ off := off, size := sz } :: tail, total)

def packArenaSpans (sizes : List Nat) : List PayloadSpan × Nat :=
  packArenaSpansAux 0 sizes

/-- Full `.eukc` v1 file section layout produced by `euq_writer_finalize` (`euq_cartridge.h:942-984`). -/
structure EukcLayout where
  metaOffset  : Nat
  metaBytes   : Nat
  tocOffset   : Nat
  tocBytes    : Nat
  arenaOffset : Nat
  arenaBytes  : Nat
  fileBytes   : Nat
  spans       : List PayloadSpan
deriving Repr, DecidableEq

def buildEukcLayout (metaBytes : Nat) (tensorSizes : List Nat) : EukcLayout :=
  let pos0 := EUQ_HEADER_BYTES
  let metaOff := if metaBytes > 0 then pos0 else 0
  let pos1 := pos0 + metaBytes
  let tocOff := euqAlignUp pos1 EUQ_TENSOR_ALIGN
  let tocBytes := tensorSizes.length * EUQ_TENSOR_DESC_BYTES
  let arenaOff := euqAlignUp (tocOff + tocBytes) EUQ_PAGE_ALIGN
  let res := packArenaSpans tensorSizes
  { metaOffset := metaOff
  , metaBytes := metaBytes
  , tocOffset := tocOff
  , tocBytes := tocBytes
  , arenaOffset := arenaOff
  , arenaBytes := res.2
  , fileBytes := arenaOff + res.2
  , spans := res.1 }

/-- Strict monotonic non-overlapping payload table validator (stronger than `euq_open_from_buffer`:
    rejects pairwise overlap in addition to misalignment and OOB). -/
def validatePayloadTableAux (minOff arenaBytes : Nat) : List PayloadSpan → Bool
  | [] => decide (minOff ≤ arenaBytes)
  | s :: rest =>
      decide (minOff ≤ s.off ∧ s.off % EUQ_TENSOR_ALIGN = 0 ∧ s.off + s.size ≤ arenaBytes) &&
      validatePayloadTableAux (s.off + s.size) arenaBytes rest

def validatePayloadTable (spans : List PayloadSpan) (arenaBytes : Nat) : Bool :=
  validatePayloadTableAux 0 arenaBytes spans

/-- Full `.eukc` v1 layout validator enforcing header/metadata/TOC/16 KiB arena ordering,
    exact `metaOffset` placement (`0` iff `metaBytes = 0`, `EUQ_HEADER_BYTES` otherwise),
    alignment, and strict pairwise non-overlapping arena spans. -/
def validateEukcLayout (lay : EukcLayout) : Bool :=
  decide ((if lay.metaBytes = 0 then lay.metaOffset = 0 else lay.metaOffset = EUQ_HEADER_BYTES) ∧
          EUQ_HEADER_BYTES + lay.metaBytes ≤ lay.tocOffset ∧
          lay.tocOffset % EUQ_TENSOR_ALIGN = 0 ∧
          lay.tocBytes = lay.spans.length * EUQ_TENSOR_DESC_BYTES ∧
          lay.tocOffset + lay.tocBytes ≤ lay.arenaOffset ∧
          lay.arenaOffset % EUQ_PAGE_ALIGN = 0 ∧
          lay.arenaOffset + lay.arenaBytes = lay.fileBytes) &&
  validatePayloadTable lay.spans lay.arenaBytes

private theorem packArenaSpansAux_props (cur : Nat) (sizes : List Nat) :
    let res := packArenaSpansAux cur sizes
    res.1.length = sizes.length ∧
    cur ≤ res.2 ∧
    res.2 % EUQ_TENSOR_ALIGN = 0 ∧
    validatePayloadTableAux cur res.2 res.1 = true ∧
    (∀ (i : Nat) (hi : i < res.1.length),
      cur ≤ (res.1[i]'hi).off ∧
      (res.1[i]'hi).off % EUQ_TENSOR_ALIGN = 0 ∧
      (res.1[i]'hi).off + (res.1[i]'hi).size ≤ res.2) ∧
    (∀ (i j : Nat) (hi : i < res.1.length) (hj : j < res.1.length),
      i < j → (res.1[i]'hi).off + (res.1[i]'hi).size ≤ (res.1[j]'hj).off) ∧
    (∀ (i : Nat) (hi1 : i + 1 < res.1.length),
      (res.1[i + 1]'hi1).off =
        euqAlignUp ((res.1[i]'(Nat.lt_of_succ_lt hi1)).off +
                    (res.1[i]'(Nat.lt_of_succ_lt hi1)).size) EUQ_TENSOR_ALIGN) := by
  induction sizes generalizing cur with
  | nil =>
    simp only [packArenaSpansAux, List.length_nil, validatePayloadTableAux, decide_eq_true_eq]
    refine ⟨trivial, euqAlignUp_ge cur EUQ_TENSOR_ALIGN,
            euqAlignUp_mod_eq_zero cur EUQ_TENSOR_ALIGN (by unfold EUQ_TENSOR_ALIGN; omega),
            euqAlignUp_ge cur EUQ_TENSOR_ALIGN, ?_, ?_, ?_⟩
    · intro i hi; omega
    · intro i j hi hj _; omega
    · intro i hi1; omega
  | cons sz rest ih =>
    simp only [packArenaSpansAux]
    have hoff_ge : cur ≤ euqAlignUp cur EUQ_TENSOR_ALIGN := euqAlignUp_ge cur EUQ_TENSOR_ALIGN
    have hoff_mod : euqAlignUp cur EUQ_TENSOR_ALIGN % EUQ_TENSOR_ALIGN = 0 :=
      euqAlignUp_mod_eq_zero cur EUQ_TENSOR_ALIGN (by unfold EUQ_TENSOR_ALIGN; omega)
    have hrec := ih (euqAlignUp cur EUQ_TENSOR_ALIGN + sz)
    dsimp only at hrec
    rcases hrec with ⟨hlen, hge, hmod, hval, hbounds, hpair, hadj⟩
    refine ⟨?_, ?_, hmod, ?_, ?_, ?_, ?_⟩
    · simp only [List.length_cons, hlen]
    · omega
    · simp only [validatePayloadTableAux, Bool.and_eq_true, decide_eq_true_eq]
      exact ⟨⟨hoff_ge, hoff_mod, hge⟩, hval⟩
    · intro i hi
      cases i with
      | zero =>
        simp only [List.getElem_cons_zero]
        exact ⟨hoff_ge, hoff_mod, hge⟩
      | succ i' =>
        simp only [List.getElem_cons_succ]
        have hi' : i' < (packArenaSpansAux (euqAlignUp cur EUQ_TENSOR_ALIGN + sz) rest).1.length := by
          simp only [List.length_cons] at hi; omega
        have hb := hbounds i' hi'
        exact ⟨by omega, hb.2.1, hb.2.2⟩
    · intro i j hi hj hij
      cases i with
      | zero =>
        cases j with
        | zero => omega
        | succ j' =>
          simp only [List.getElem_cons_zero, List.getElem_cons_succ]
          have hj' : j' < (packArenaSpansAux (euqAlignUp cur EUQ_TENSOR_ALIGN + sz) rest).1.length := by
            simp only [List.length_cons] at hj; omega
          exact (hbounds j' hj').1
      | succ i' =>
        cases j with
        | zero => omega
        | succ j' =>
          simp only [List.getElem_cons_succ]
          have hi' : i' < (packArenaSpansAux (euqAlignUp cur EUQ_TENSOR_ALIGN + sz) rest).1.length := by
            simp only [List.length_cons] at hi; omega
          have hj' : j' < (packArenaSpansAux (euqAlignUp cur EUQ_TENSOR_ALIGN + sz) rest).1.length := by
            simp only [List.length_cons] at hj; omega
          exact hpair i' j' hi' hj' (by omega)
    · intro i hi1
      cases i with
      | zero =>
        cases rest with
        | nil =>
          simp only [packArenaSpansAux, List.length_cons, List.length_nil] at hi1
          omega
        | cons sz2 rest2 =>
          simp only [packArenaSpansAux, List.getElem_cons_zero, List.getElem_cons_succ]
      | succ i' =>
        simp only [List.getElem_cons_succ]
        have hi1' : i' + 1 < (packArenaSpansAux (euqAlignUp cur EUQ_TENSOR_ALIGN + sz) rest).1.length := by
          simp only [List.length_cons] at hi1; omega
        exact hadj i' hi1'

/-- Concrete negative overlap witness: two individually in-bounds 256 B-aligned spans `[0,512)`
    and `[256,768)` overlap on `[256,512)` and are rejected by `validatePayloadTable`. -/
def euqOverlapWitnessSpans : List PayloadSpan :=
  [{ off := 0, size := 512 }, { off := 256, size := 512 }]

/-- Concrete negative unaligned-arena witness (`arenaOffset = 4096`, violates 16 KiB page align). -/
def euqUnalignedArenaWitness : EukcLayout :=
  { metaOffset := 0, metaBytes := 0, tocOffset := 4096, tocBytes := 0,
    arenaOffset := 4096, arenaBytes := 256, fileBytes := 4352, spans := [] }

/-- Concrete negative bad-metaOffset witness (`metaBytes = 128` but `metaOffset = 1024 ≠ 4096`). -/
def euqBadMetaOffsetWitness : EukcLayout :=
  { metaOffset := 1024, metaBytes := 128, tocOffset := 4352, tocBytes := 0,
    arenaOffset := 16384, arenaBytes := 0, fileBytes := 16384, spans := [] }

/-- Concrete negative OOB payload witness (`[768, 1280)` exceeds `arenaBytes = 1024`). -/
def euqOobWitnessSpans : List PayloadSpan :=
  [{ off := 768, size := 512 }]

/-- Theorem 6: Strict contiguous non-overlapping `.eukc` v1 writer layout partition
    (`euq_writer_finalize`, `euq_cartridge.h:942-984`): 16 KiB `mmap` arena alignment, validated
    `metaOffset` placement, strict pairwise non-overlapping 256 B-aligned payload table across
    arbitrary tensor lists, tight `< 256 B` inter-tensor padding, AND concrete negative witnesses
    proving overlap, unaligned arena, bad `metaOffset`, and OOB rejection. -/
theorem euq_cartridge_contiguous_partition (metaBytes : Nat) (tensorSizes : List Nat) :
    (let lay := buildEukcLayout metaBytes tensorSizes
     validateEukcLayout lay = true ∧
     lay.spans.length = tensorSizes.length ∧
     (if metaBytes = 0 then lay.metaOffset = 0 else lay.metaOffset = EUQ_HEADER_BYTES) ∧
     EUQ_HEADER_BYTES + metaBytes ≤ lay.tocOffset ∧
     lay.tocOffset % EUQ_TENSOR_ALIGN = 0 ∧
     lay.tocOffset + lay.tocBytes ≤ lay.arenaOffset ∧
     lay.arenaOffset % EUQ_PAGE_ALIGN = 0 ∧
     lay.arenaOffset + lay.arenaBytes = lay.fileBytes ∧
     (∀ (i : Nat) (hi : i < lay.spans.length),
       (lay.spans[i]'hi).off % EUQ_TENSOR_ALIGN = 0 ∧
       lay.arenaOffset + (lay.spans[i]'hi).off + (lay.spans[i]'hi).size ≤ lay.fileBytes) ∧
     (∀ (i j : Nat) (hi : i < lay.spans.length) (hj : j < lay.spans.length),
       i < j →
       (lay.spans[i]'hi).off + (lay.spans[i]'hi).size ≤ (lay.spans[j]'hj).off ∧
       spansDisjoint (lay.spans[i]'hi) (lay.spans[j]'hj) = true) ∧
     (∀ (i : Nat) (hi1 : i + 1 < lay.spans.length),
       (lay.spans[i + 1]'hi1).off =
         euqAlignUp ((lay.spans[i]'(Nat.lt_of_succ_lt hi1)).off +
                     (lay.spans[i]'(Nat.lt_of_succ_lt hi1)).size) EUQ_TENSOR_ALIGN ∧
       (lay.spans[i + 1]'hi1).off -
         ((lay.spans[i]'(Nat.lt_of_succ_lt hi1)).off +
          (lay.spans[i]'(Nat.lt_of_succ_lt hi1)).size) < EUQ_TENSOR_ALIGN)) ∧
    -- Concrete negative refusal witnesses (non-vacuous):
    (validatePayloadTable euqOverlapWitnessSpans 1024 = false ∧
     spansDisjoint { off := 0, size := 512 } { off := 256, size := 512 } = false ∧
     validateEukcLayout euqUnalignedArenaWitness = false ∧
     validateEukcLayout euqBadMetaOffsetWitness = false ∧
     validatePayloadTable euqOobWitnessSpans 1024 = false) := by
  refine ⟨?_, by decide⟩
  unfold buildEukcLayout packArenaSpans
  dsimp only
  have hp := packArenaSpansAux_props 0 tensorSizes
  dsimp only at hp
  rcases hp with ⟨hlen, _, _, hval, hbounds, hpair, hadj⟩
  have hmeta : if metaBytes = 0 then (if metaBytes > 0 then EUQ_HEADER_BYTES else 0) = 0
               else (if metaBytes > 0 then EUQ_HEADER_BYTES else 0) = EUQ_HEADER_BYTES := by
    split <;> split <;> omega
  have htoc_ge : EUQ_HEADER_BYTES + metaBytes ≤ euqAlignUp (EUQ_HEADER_BYTES + metaBytes) EUQ_TENSOR_ALIGN :=
    euqAlignUp_ge _ EUQ_TENSOR_ALIGN
  have htoc_mod : euqAlignUp (EUQ_HEADER_BYTES + metaBytes) EUQ_TENSOR_ALIGN % EUQ_TENSOR_ALIGN = 0 :=
    euqAlignUp_mod_eq_zero _ EUQ_TENSOR_ALIGN (by unfold EUQ_TENSOR_ALIGN; omega)
  have harena_ge :
      euqAlignUp (EUQ_HEADER_BYTES + metaBytes) EUQ_TENSOR_ALIGN + tensorSizes.length * EUQ_TENSOR_DESC_BYTES ≤
      euqAlignUp (euqAlignUp (EUQ_HEADER_BYTES + metaBytes) EUQ_TENSOR_ALIGN +
                  tensorSizes.length * EUQ_TENSOR_DESC_BYTES) EUQ_PAGE_ALIGN :=
    euqAlignUp_ge _ EUQ_PAGE_ALIGN
  have harena_mod :
      euqAlignUp (euqAlignUp (EUQ_HEADER_BYTES + metaBytes) EUQ_TENSOR_ALIGN +
                  tensorSizes.length * EUQ_TENSOR_DESC_BYTES) EUQ_PAGE_ALIGN % EUQ_PAGE_ALIGN = 0 :=
    euqAlignUp_mod_eq_zero _ EUQ_PAGE_ALIGN (by unfold EUQ_PAGE_ALIGN; omega)
  refine ⟨?_, hlen, hmeta, htoc_ge, htoc_mod, harena_ge, harena_mod, rfl, ?_, ?_, ?_⟩
  · unfold validateEukcLayout validatePayloadTable
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨⟨hmeta, htoc_ge, htoc_mod, ?_, harena_ge, harena_mod, trivial⟩, hval⟩
    rw [hlen]
  · intro i hi
    have hb := hbounds i hi
    exact ⟨hb.2.1, by omega⟩
  · intro i j hi hj hij
    have hle := hpair i j hi hj hij
    refine ⟨hle, ?_⟩
    unfold spansDisjoint
    simp only [decide_eq_true_eq]
    exact Or.inl hle
  · intro i hi1
    have heq := hadj i hi1
    have hge_next := euqAlignUp_ge
      (((packArenaSpansAux 0 tensorSizes).1[i]'(Nat.lt_of_succ_lt hi1)).off +
       ((packArenaSpansAux 0 tensorSizes).1[i]'(Nat.lt_of_succ_lt hi1)).size)
      EUQ_TENSOR_ALIGN
    have hlt2 := euqAlignUp_lt_add
      (((packArenaSpansAux 0 tensorSizes).1[i]'(Nat.lt_of_succ_lt hi1)).off +
       ((packArenaSpansAux 0 tensorSizes).1[i]'(Nat.lt_of_succ_lt hi1)).size)
      EUQ_TENSOR_ALIGN (by unfold EUQ_TENSOR_ALIGN; omega)
    refine ⟨heq, ?_⟩
    rw [heq]
    omega

/-! ### 7. LLM `.eukc` v1 Split-Plane 256 B Partition & Exact BPW Conservation (`euq_llm.c:155-260`) -/

inductive EuqLlmFmt where
  | Q8_SPLIT    -- 10: 2 planes (qs[N*K], scales[N*(K/G)*2]), 8.0 + 16/G bpw
  | H4_SWIZZLE  -- 20: 2 planes (qs[N*K/2], scales[N*(K/G)*2]), 4.0 + 16/G bpw
  | NF4_PRMT    -- 22: 2 planes (qs[N*K/2], scales[N*(K/G)*2]), 4.0 + 16/G bpw
  | Q3H         -- 21: 3 planes (q2[N*K/4], scales[N*(K/G)*2], q1[N*K/8]), 3.0 + 16/G bpw
  | Q25H        -- 23: 3 planes (q2[N*K/4], scales[N*(K/G)*2], qm[N*K/16]), 2.5 + 16/G bpw
deriving Repr, DecidableEq, BEq

/-- Twice the payload weight bits-per-element (`2 * bpw_weights`) matching `euq_llm.c:204-230`:
    `Q8_SPLIT=16 (8.0b)`, `H4/NF4=8 (4.0b)`, `Q3H=6 (3.0b)`, `Q25H=5 (2.5b)`. -/
def euqLlmWeightHalfBits : EuqLlmFmt → Nat
  | .Q8_SPLIT   => 16
  | .H4_SWIZZLE => 8
  | .NF4_PRMT   => 8
  | .Q3H        => 6
  | .Q25H       => 5

/-- Plane byte sizes matching `euq_llm_mat_layout` (`euq_llm.c:191-237`), with Plane 1 always scales. -/
def euqLlmPlaneSizes (fmt : EuqLlmFmt) (N K G : Nat) : List Nat :=
  let sc := N * (K / G) * 2
  match fmt with
  | .Q8_SPLIT   => [N * K, sc]
  | .H4_SWIZZLE => [N * (K / 2), sc]
  | .NF4_PRMT   => [N * (K / 2), sc]
  | .Q3H        => [N * (K / 4), sc, N * (K / 8)]
  | .Q25H       => [N * (K / 4), sc, N * (K / 16)]

/-- Total unpadded payload bytes across all planes of an LLM tensor. -/
def euqLlmRawBytes (fmt : EuqLlmFmt) (N K G : Nat) : Nat :=
  match euqLlmPlaneSizes fmt N K G with
  | [p0, p1]     => p0 + p1
  | [p0, p1, p2] => p0 + p1 + p2
  | _            => 0

/-- Theorem 7: Under real `euq_llm_validate_spec` (`euq_llm.c:155-260`) preconditions
    (`0 < N`, `0 < K`, `K % 256 = 0`, `G ∈ {64, 128}`), every LLM `.eukc` v1 format produces:
    - a valid 256 B-aligned, pairwise-disjoint split-plane layout of exact plane count (`2` or `3`),
    - Plane 0 at offset `0` and Plane 1 uniformly carrying FP16 group scales (`size = N*(K/G)*2`,
      `off = euqAlignUp plane0_size 256`),
    - exact unpadded bit-width conservation `16 * rawBytes * G = N * K * (weightHalfBits * G + 32)`
      (proving `8 * rawBytes / (N * K) = bpw_weights + 16 / G` with zero rounding drift). -/
theorem euq_llm_split_plane_256b_partition (fmt : EuqLlmFmt) (N K G : Nat)
    (hN : 0 < N) (hK : 0 < K) (hK256 : K % 256 = 0) (hG : G = 64 ∨ G = 128) :
    let psizes := euqLlmPlaneSizes fmt N K G
    let res := packArenaSpans psizes
    validatePayloadTable res.1 res.2 = true ∧
    res.2 % EUQ_TENSOR_ALIGN = 0 ∧
    (res.1.length = match fmt with | .Q3H | .Q25H => 3 | _ => 2) ∧
    (∃ (h0 : 0 < res.1.length) (h1 : 1 < res.1.length),
      (res.1[0]'h0).off = 0 ∧
      (res.1[1]'h1).off = euqAlignUp (res.1[0]'h0).size EUQ_TENSOR_ALIGN ∧
      (res.1[1]'h1).size = N * (K / G) * 2 ∧
      0 < (res.1[0]'h0).size ∧ 0 < (res.1[1]'h1).size) ∧
    (16 * euqLlmRawBytes fmt N K G * G = N * K * (euqLlmWeightHalfBits fmt * G + 32)) ∧
    (∀ (i j : Nat) (hi : i < res.1.length) (hj : j < res.1.length),
      i < j → spansDisjoint (res.1[i]'hi) (res.1[j]'hj) = true) := by
  dsimp only
  unfold packArenaSpans validatePayloadTable
  have hp := packArenaSpansAux_props 0 (euqLlmPlaneSizes fmt N K G)
  dsimp only at hp
  rcases hp with ⟨hlen, _, hmod, hval, _, hpair, _⟩
  have hKdivG : (K / G) * G = K := by
    rcases hG with rfl | rfl <;> omega
  have hKdivG_pos : 0 < K / G := by
    rcases hG with rfl | rfl <;> omega
  have hsc_pos : 0 < N * (K / G) * 2 := by
    have h1 : 0 < N * (K / G) := Nat.mul_pos hN hKdivG_pos
    omega
  have h0_align : euqAlignUp 0 EUQ_TENSOR_ALIGN = 0 := by decide
  refine ⟨hval, hmod, ?_, ?_, ?_, ?_⟩
  · rw [hlen]; cases fmt <;> rfl
  · cases fmt <;>
    · refine ⟨by simp [euqLlmPlaneSizes, packArenaSpansAux],
              by simp [euqLlmPlaneSizes, packArenaSpansAux], ?_, ?_, ?_, ?_, hsc_pos⟩
      · simp [euqLlmPlaneSizes, packArenaSpansAux, h0_align]
      · simp [euqLlmPlaneSizes, packArenaSpansAux, h0_align]
      · simp [euqLlmPlaneSizes, packArenaSpansAux]
      · simp only [euqLlmPlaneSizes, packArenaSpansAux, List.getElem_cons_zero]
        exact Nat.mul_pos hN (by omega)
  · have hq : K = 256 * (K / 256) := by omega
    have h2 : K / 2 = 128 * (K / 256) := by omega
    have h4 : K / 4 = 64 * (K / 256) := by omega
    have h8 : K / 8 = 32 * (K / 256) := by omega
    have h16 : K / 16 = 16 * (K / 256) := by omega
    have h64 : K / 64 = 4 * (K / 256) := by omega
    have h128 : K / 128 = 2 * (K / 256) := by omega
    have hfac : ∀ c : Nat, N * (c * (K / 256)) = c * (N * (K / 256)) :=
      fun c => Nat.mul_left_comm N c (K / 256)
    rcases hG with rfl | rfl <;> cases fmt <;>
    · unfold euqLlmRawBytes euqLlmPlaneSizes euqLlmWeightHalfBits
      dsimp only
      try rw [h2]
      try rw [h4]
      try rw [h8]
      try rw [h16]
      try rw [h64]
      try rw [h128]
      have hKmul : N * K = 256 * (N * (K / 256)) := by
        calc N * K = N * (256 * (K / 256)) := by rw [← hq]
          _ = 256 * (N * (K / 256)) := hfac 256
      simp only [hfac, hKmul]
      omega
  · intro i j hi hj hij
    unfold spansDisjoint
    simp only [decide_eq_true_eq]
    exact Or.inl (hpair i j hi hj hij)

end EurekaQuant.EuqCartridge
