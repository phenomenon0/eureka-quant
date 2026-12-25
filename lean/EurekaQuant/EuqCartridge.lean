/-
  EurekaQuant Formal Proof Core — `.eukc` v1 Cartridge & LLM Split-Plane Layout Proofs
  Formally certifies the 1:1 layouts, algebraic transforms, and container partition invariants
  of `eureka-quant` (`include/euq_cartridge.h`, `include/euq_llm.h`, `src/euq_llm.c`):

  Registered machine-checked theorems (4 non-vacuous core declarations):
    1. `euq_block_q8_1_48b_layout`:
       Exact 48 B `EuqBlockQ8_1` struct layout (`qs[32]` + `d:f32` + `s:f32` + `pad:u64`),
       16 B `LDG.128` alignment (`3 x uint4`), group-32 bijection, payload-vs-metadata isolation,
       and inter-block disjointness (`include/euq_llm.h:25-37`).
    2. `euq_fwht_norm_and_involutive`:
       Exact integer Rademacher + Sylvester FWHT orthogonality (`<Fwd x, Fwd y> = 2^k <x, y>`),
       left/right involution (`Inv (Fwd x) = Fwd (Inv x) = 2^k * x`), and radix-2 butterfly
       equivalence for EVERY power-of-2 order `2^k` (covering FWHT-16/64/128 at `k = 4, 6, 7`).
    3. `euq_cartridge_contiguous_partition`:
       Strict non-overlapping `euq_writer_finalize` (`include/euq_cartridge.h:976`) layout:
       4096 B header, validated `metaOffset`, 256 B TOC, 16 KiB `mmap` arena, 256 B-aligned
       pairwise-disjoint payload table + concrete overlap, unaligned-arena, bad-meta-offset,
       and OOB refusal witnesses (strictly stronger than `euq_open_from_buffer`).
    4. `euq_llm_split_plane_256b_partition`:
       Under exact `euq_llm_validate_spec` (`src/euq_llm.c:155-185`) preconditions (`N > 0`,
       `K > 0`, `G ∈ {64, 128}`, `K % G = 0`), proves exact plane counts (`2`/`3`), Plane 1
       uniformly holding FP16 group scales `N * (K / G) * 2`, exact unpadded `effective_bpw`
       bit-width conservation (`16 * rawBytes * G = N * K * (weightHalfBits * G + 32)`), and
       256 B-aligned strictly non-overlapping split planes across all 5 LLM `.eukc` formats.

  Zero unproven holes, zero custom assumptions, zero external dependencies.
-/
import EurekaQuant.Hadamard

namespace EurekaQuant.EuqCartridge

open EurekaQuant.Hadamard

/-! ### Core `.eukc` v1 & LLM Constants (1:1 with `include/euq_cartridge.h`, `include/euq_llm.h`) -/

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

private theorem sumRange_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumRange]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

/-- Exact alignment helper matching `euq_align_up` (`include/euq_cartridge.h`). -/
def euqAlignUp (v align : Nat) : Nat :=
  if align ≤ 1 then v
  else if v % align = 0 then v
  else v + (align - v % align)

private theorem euqAlignUp_ge (v align : Nat) : v ≤ euqAlignUp v align := by
  unfold euqAlignUp
  split <;> try omega
  split <;> omega

private theorem euqAlignUp_mod_eq_zero (v align : Nat) (h : 0 < align) :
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

private theorem euqAlignUp_lt_add (v align : Nat) (h : 0 < align) :
    euqAlignUp v align < v + align := by
  unfold euqAlignUp
  split
  · omega
  · split
    · omega
    · have hpos : 0 < v % align := by omega
      have hlt : v % align < align := Nat.mod_lt v h
      omega

/-! ### 1. Exact 48 B `EuqBlockQ8_1` Layout & Group-32 Coverage (`include/euq_llm.h:25-37`) -/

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

/-! ### 2. Exact Integer Rademacher + FWHT Orthogonality & Involution (`src/euq_llm.c`, `src/euq_imix.c`) -/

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
    (exact integer model of `euq_fwht_forward` in `src/euq_llm.c`). -/
def euqFwhtFwd (k : Nat) (sgn : Nat → Int) (v : Nat → Int) : Nat → Int :=
  matVec (H k) (2 ^ k) (rademacherDiag sgn v)

/-- Inverse Rademacher + Sylvester FWHT of order `2^k`: `diag(sgn) (H_k v)`
    (exact integer model of `euq_fwht_inverse` in `src/euq_llm.c`). -/
def euqFwhtInv (k : Nat) (sgn : Nat → Int) (v : Nat → Int) : Nat → Int :=
  rademacherDiag sgn (matVec (H k) (2 ^ k) v)

/-- Theorem 2: Exact integer Rademacher + Sylvester FWHT orthogonality (`<Fwd x, Fwd y> = 2^k <x, y>`,
    giving L2-norm scaling at `y = x`), left/right involution (`Inv (Fwd x) = Fwd (Inv x) = 2^k * x`),
    and radix-2 butterfly equivalence for EVERY order `2^k` (including FWHT-16/64/128 at `k = 4, 6, 7`). -/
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

/-! ### 3. Strict Contiguous Non-Overlapping `.eukc` v1 Writer Partition (`include/euq_cartridge.h:976`) -/

/-- Byte span `[off, off + size)` inside the `.eukc` v1 payload arena. -/
structure PayloadSpan where
  off  : Nat
  size : Nat
deriving Repr, DecidableEq, BEq

/-- Pairwise disjointness predicate for two payload spans. -/
def spansDisjoint (a b : PayloadSpan) : Bool :=
  decide (a.off + a.size ≤ b.off ∨ b.off + b.size ≤ a.off)

/-- Sequential 256 B-aligned arena packer matching `euq_writer_finalize` (`include/euq_cartridge.h:976`). -/
def packArenaSpansAux (cur : Nat) : List Nat → List PayloadSpan × Nat
  | [] => ([], euqAlignUp cur EUQ_TENSOR_ALIGN)
  | sz :: rest =>
      let off := euqAlignUp cur EUQ_TENSOR_ALIGN
      let (tail, total) := packArenaSpansAux (off + sz) rest
      ({ off := off, size := sz } :: tail, total)

def packArenaSpans (sizes : List Nat) : List PayloadSpan × Nat :=
  packArenaSpansAux 0 sizes

/-- Full `.eukc` v1 file section layout produced by `euq_writer_finalize`. -/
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

/-- Theorem 3: Strict contiguous non-overlapping `.eukc` v1 writer layout partition
    (`euq_writer_finalize`, `include/euq_cartridge.h:976`): 16 KiB `mmap` arena alignment,
    validated `metaOffset` placement, strict pairwise non-overlapping 256 B-aligned payload table
    across arbitrary tensor lists, tight `< 256 B` inter-tensor padding, AND concrete negative
    witnesses proving overlap, unaligned arena, bad `metaOffset`, and OOB rejection. -/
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

/-! ### 4. LLM `.eukc` v1 Split-Plane 256 B Partition & Exact BPW Conservation (`src/euq_llm.c:155-237`) -/

inductive EuqLlmFmt where
  | Q8_SPLIT    -- 10: 2 planes (qs[N*K], scales[N*(K/G)*2]), 8.0 + 16/G bpw
  | H4_SWIZZLE  -- 20: 2 planes (qs[N*K/2], scales[N*(K/G)*2]), 4.0 + 16/G bpw
  | NF4_PRMT    -- 22: 2 planes (qs[N*K/2], scales[N*(K/G)*2]), 4.0 + 16/G bpw
  | Q3H         -- 21: 3 planes (q2[N*K/4], scales[N*(K/G)*2], q1[N*K/8]), 3.0 + 16/G bpw
  | Q25H        -- 23: 3 planes (q2[N*K/4], scales[N*(K/G)*2], qm[N*K/16]), 2.5 + 16/G bpw
deriving Repr, DecidableEq, BEq

/-- Twice the payload weight bits-per-element (`2 * bpw_weights`) matching `src/euq_llm.c:186-237`:
    `Q8_SPLIT=16 (8.0b)`, `H4/NF4=8 (4.0b)`, `Q3H=6 (3.0b)`, `Q25H=5 (2.5b)`. -/
def euqLlmWeightHalfBits : EuqLlmFmt → Nat
  | .Q8_SPLIT   => 16
  | .H4_SWIZZLE => 8
  | .NF4_PRMT   => 8
  | .Q3H        => 6
  | .Q25H       => 5

/-- Plane byte sizes matching `euq_llm_mat_layout` (`src/euq_llm.c:186-237`), with Plane 1 always scales. -/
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

/-- Theorem 4: Under exact `euq_llm_validate_spec` (`src/euq_llm.c:155-185`) preconditions
    (`0 < N`, `0 < K`, `G ∈ {64, 128}`, `K % G = 0`), every LLM `.eukc` v1 format produces:
    - a valid 256 B-aligned, pairwise-disjoint split-plane layout of exact plane count (`2` or `3`),
    - Plane 0 at offset `0` and Plane 1 uniformly carrying FP16 group scales (`size = N*(K/G)*2`,
      `off = euqAlignUp plane0_size 256`),
    - exact unpadded bit-width conservation `16 * rawBytes * G = N * K * (weightHalfBits * G + 32)`
      (proving `8 * rawBytes / (N * K) = bpw_weights + 16 / G` with zero rounding drift). -/
theorem euq_llm_split_plane_256b_partition (fmt : EuqLlmFmt) (N K G : Nat)
    (hN : 0 < N) (hK : 0 < K) (hG : G = 64 ∨ G = 128) (hKG : K % G = 0) :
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
        have hKge : 64 ≤ K := by rcases hG with rfl | rfl <;> omega
        exact Nat.mul_pos hN (by omega)
  · rcases hG with rfl | rfl
    · have hq : K = 64 * (K / 64) := by omega
      have h2 : K / 2 = 32 * (K / 64) := by omega
      have h4 : K / 4 = 16 * (K / 64) := by omega
      have h8 : K / 8 = 8 * (K / 64) := by omega
      have h16 : K / 16 = 4 * (K / 64) := by omega
      have hfac : ∀ c : Nat, N * (c * (K / 64)) = c * (N * (K / 64)) :=
        fun c => Nat.mul_left_comm N c (K / 64)
      have hKmul : N * K = 64 * (N * (K / 64)) := by
        calc N * K = N * (64 * (K / 64)) := by rw [← hq]
          _ = 64 * (N * (K / 64)) := hfac 64
      cases fmt <;>
      · unfold euqLlmRawBytes euqLlmPlaneSizes euqLlmWeightHalfBits
        dsimp only
        try rw [h2]
        try rw [h4]
        try rw [h8]
        try rw [h16]
        simp only [hfac, hKmul]
        omega
    · have hq : K = 128 * (K / 128) := by omega
      have h2 : K / 2 = 64 * (K / 128) := by omega
      have h4 : K / 4 = 32 * (K / 128) := by omega
      have h8 : K / 8 = 16 * (K / 128) := by omega
      have h16 : K / 16 = 8 * (K / 128) := by omega
      have hfac : ∀ c : Nat, N * (c * (K / 128)) = c * (N * (K / 128)) :=
        fun c => Nat.mul_left_comm N c (K / 128)
      have hKmul : N * K = 128 * (N * (K / 128)) := by
        calc N * K = N * (128 * (K / 128)) := by rw [← hq]
          _ = 128 * (N * (K / 128)) := hfac 128
      cases fmt <;>
      · unfold euqLlmRawBytes euqLlmPlaneSizes euqLlmWeightHalfBits
        dsimp only
        try rw [h2]
        try rw [h4]
        try rw [h8]
        try rw [h16]
        simp only [hfac, hKmul]
        omega
  · intro i j hi hj hij
    unfold spansDisjoint
    simp only [decide_eq_true_eq]
    exact Or.inl (hpair i j hi hj hij)

end EurekaQuant.EuqCartridge
