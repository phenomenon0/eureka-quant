/-
  EurekaQuant Formal Proof Core — Sylvester Hadamard Orthogonality & Subgroup-Portable Factoring
  Proves (complete machine-checked Lean 4 stdlib proofs):
  1. Recursive Sylvester matrix H_k (2^k x 2^k) symmetry: (H k)^T = H k
  2. Orthogonality / involution: H k * H k = (2^k) • I
  3. Attention dot-product invariance: ⟨H_k q, H_k k⟩ = 2^k ⟨q, k⟩
  4. Value-accumulation linearity: H_k (∑ p_t (H_k v_t)) = 2^k ∑ p_t v_t
  5. Radix-2 butterfly stage commutativity & equivalence to H_k
  6. General subgroup-size Kronecker factoring equivalence for ALL subgroup_size = 2^s
     (s ∈ {3,4,5,6,7}: Intel Xe 8, Mali 16, CUDA/Metal/RDNA 32, CDNA/Adreno 64, Adreno a7xx 128)
-/

namespace EurekaQuant.Hadamard

/-- Exact finite sum over `[0, n)`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

theorem sumRange_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumRange]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem sumRange_zero (n : Nat) : sumRange n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]

theorem sumRange_add_fn (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_neg (n : Nat) (f : Nat → Int) :
    sumRange n (fun i => -(f i)) = -(sumRange n f) := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.mul_add]

theorem sumRange_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.add_mul]

theorem sumRange_append (a b : Nat) (f : Nat → Int) :
    sumRange (a + b) f = sumRange a f + sumRange b (fun i => f (a + i)) := by
  induction b with
  | zero => simp [sumRange]
  | succ b ih =>
    rw [Nat.add_succ]
    simp only [sumRange, ih]
    omega

theorem sumRange_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumRange m (fun i => sumRange n (fun j => f i j)) =
    sumRange n (fun j => sumRange m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [sumRange, sumRange_zero]
  | succ m ih =>
    simp only [sumRange, ih, sumRange_add_fn]

theorem sumRange_ite_eq (n k : Nat) (c : Int) :
    sumRange n (fun i => if i = k then c else 0) = if k < n then c else 0 := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    by_cases hk : k < n
    · have hne : n ≠ k := by omega
      have hk' : k < n + 1 := by omega
      simp [hk, hne, hk']
    · by_cases heq : n = k
      · subst heq
        simp
      · have hk' : ¬(k < n + 1) := by omega
        simp [hk, heq, hk']

theorem sumRange_ite_eq_right (n k : Nat) (c : Int) :
    sumRange n (fun i => if k = i then c else 0) = if k < n then c else 0 := by
  rw [sumRange_congr (g := fun i => if i = k then c else 0)]
  · exact sumRange_ite_eq n k c
  · intro i _
    by_cases h : k = i
    · subst h; simp
    · have h' : i ≠ k := fun he => h he.symm
      simp [h, h']

/-- Recursive Sylvester integer Hadamard matrix `H k` of order `2^k`:
    `H 0 = [[1]]`, `H (k+1) = [[H k, H k], [H k, -H k]]`. -/
def H : Nat → Nat → Nat → Int
  | 0, _, _ => 1
  | k + 1, i, j =>
      let half := 2 ^ k
      if i < half then
        H k (i % half) (j % half)
      else if j < half then
        H k (i % half) (j % half)
      else
        -(H k (i % half) (j % half))

/-- Typed `Fin (2^k) × Fin (2^k)` view of `H k`. -/
def HMat (k : Nat) : Fin (2 ^ k) → Fin (2 ^ k) → Int :=
  fun i j => H k i.val j.val

/-- Matrix-vector product `(M * v) i` over dimension `n`. -/
def matVec (M : Nat → Nat → Int) (n : Nat) (v : Nat → Int) : Nat → Int :=
  fun i => sumRange n (fun j => M i j * v j)

/-- Exact integer inner product over dimension `n`. -/
def dot (n : Nat) (u v : Nat → Int) : Int :=
  sumRange n (fun i => u i * v i)

/-- Theorem 1: Sylvester Hadamard matrices are symmetric (`(H k)^T = H k`). -/
theorem hadamard_symm (k i j : Nat) : H k i j = H k j i := by
  induction k generalizing i j with
  | zero => rfl
  | succ k ih =>
    simp only [H]
    by_cases hi : i < 2 ^ k <;> by_cases hj : j < 2 ^ k <;> simp [hi, hj, ih]

theorem hadamard_mat_symm (k : Nat) (i j : Fin (2 ^ k)) : HMat k i j = HMat k j i :=
  hadamard_symm k i.val j.val

private theorem mod_eq_iff_eq_of_lt_half {a b h : Nat} (ha : a < h) (hb : b < h) :
    a % h = b % h ↔ a = b := by
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]

private theorem mod_eq_iff_eq_of_ge_half {a b h : Nat}
    (ha1 : h ≤ a) (ha2 : a < h + h) (hb1 : h ≤ b) (hb2 : b < h + h) :
    a % h = b % h ↔ a = b := by
  have ha' : a % h = a - h :=
    calc a % h = (h + (a - h)) % h := by rw [Nat.add_sub_cancel' ha1]
      _ = (a - h) % h := Nat.add_mod_left h (a - h)
      _ = a - h := Nat.mod_eq_of_lt (by omega)
  have hb' : b % h = b - h :=
    calc b % h = (h + (b - h)) % h := by rw [Nat.add_sub_cancel' hb1]
      _ = (b - h) % h := Nat.add_mod_left h (b - h)
      _ = b - h := Nat.mod_eq_of_lt (by omega)
  rw [ha', hb']
  omega

/-- Theorem 2: Sylvester Hadamard orthogonality & scaled involution:
    `H_k * H_k = (2^k) • I` for every `k : Nat`. -/
theorem hadamard_sq (k i j : Nat) (hi : i < 2 ^ k) (hj : j < 2 ^ k) :
    sumRange (2 ^ k) (fun m => H k i m * H k m j) =
    if i = j then ((2 ^ k : Nat) : Int) else 0 := by
  induction k generalizing i j with
  | zero =>
    have hi0 : i = 0 := by omega
    have hj0 : j = 0 := by omega
    subst hi0; subst hj0
    simp [sumRange, H]
  | succ k ih =>
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
      rw [Nat.pow_succ]; omega
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have hi' : i % 2 ^ k < 2 ^ k := Nat.mod_lt i hpos
    have hj' : j % 2 ^ k < 2 ^ k := Nat.mod_lt j hpos
    rw [hpow, sumRange_append]
    -- Left half: m < 2^k
    have hleft :
        sumRange (2 ^ k) (fun m => H (k + 1) i m * H (k + 1) m j) =
        sumRange (2 ^ k) (fun m => H k (i % 2 ^ k) m * H k m (j % 2 ^ k)) := by
      apply sumRange_congr
      intro m hm
      have hmmod : m % 2 ^ k = m := Nat.mod_eq_of_lt hm
      by_cases hil : i < 2 ^ k <;> simp [H, hil, hm, hmmod]
    -- Right half: 2^k + m with m < 2^k
    have hright_mod : ∀ m, m < 2 ^ k → (2 ^ k + m) % 2 ^ k = m := fun m hm => by
      rw [Nat.add_mod_left, Nat.mod_eq_of_lt hm]
    have hih := ih (i % 2 ^ k) (j % 2 ^ k) hi' hj'
    rw [hleft, hih]
    by_cases hil : i < 2 ^ k
    · by_cases hjl : j < 2 ^ k
      · have hright :
            sumRange (2 ^ k) (fun m => H (k + 1) i (2 ^ k + m) * H (k + 1) (2 ^ k + m) j) =
            sumRange (2 ^ k) (fun m => H k (i % 2 ^ k) m * H k m (j % 2 ^ k)) := by
          apply sumRange_congr
          intro m hm
          have hge : ¬(2 ^ k + m < 2 ^ k) := by omega
          simp [H, hil, hjl, hge, hright_mod m hm]
        rw [hright, hih]
        have heq_iff := mod_eq_iff_eq_of_lt_half hil hjl
        by_cases hij : i = j
        · simp [hij]
        · have hmod : i % 2 ^ k ≠ j % 2 ^ k := fun hc => hij (heq_iff.mp hc)
          simp [hij, hmod]
      · have hright :
            sumRange (2 ^ k) (fun m => H (k + 1) i (2 ^ k + m) * H (k + 1) (2 ^ k + m) j) =
            -(sumRange (2 ^ k) (fun m => H k (i % 2 ^ k) m * H k m (j % 2 ^ k))) := by
          rw [← sumRange_neg]
          apply sumRange_congr
          intro m hm
          have hge : ¬(2 ^ k + m < 2 ^ k) := by omega
          simp [H, hil, hjl, hge, hright_mod m hm, Int.mul_neg]
        rw [hright, hih]
        have hne : i ≠ j := by omega
        simp [hne, Int.add_right_neg]
    · by_cases hjl : j < 2 ^ k
      · have hright :
            sumRange (2 ^ k) (fun m => H (k + 1) i (2 ^ k + m) * H (k + 1) (2 ^ k + m) j) =
            -(sumRange (2 ^ k) (fun m => H k (i % 2 ^ k) m * H k m (j % 2 ^ k))) := by
          rw [← sumRange_neg]
          apply sumRange_congr
          intro m hm
          have hge : ¬(2 ^ k + m < 2 ^ k) := by omega
          simp [H, hil, hjl, hge, hright_mod m hm, Int.neg_mul]
        rw [hright, hih]
        have hne : i ≠ j := by omega
        simp [hne, Int.add_right_neg]
      · have hright :
            sumRange (2 ^ k) (fun m => H (k + 1) i (2 ^ k + m) * H (k + 1) (2 ^ k + m) j) =
            sumRange (2 ^ k) (fun m => H k (i % 2 ^ k) m * H k m (j % 2 ^ k)) := by
          apply sumRange_congr
          intro m hm
          have hge : ¬(2 ^ k + m < 2 ^ k) := by omega
          simp [H, hil, hjl, hge, hright_mod m hm, Int.neg_mul_neg]
        rw [hright, hih]
        have heq_iff := @mod_eq_iff_eq_of_ge_half i j (2 ^ k) (by omega) (by omega) (by omega) (by omega)
        by_cases hij : i = j
        · simp [hij]
        · have hmod : i % 2 ^ k ≠ j % 2 ^ k := fun hc => hij (heq_iff.mp hc)
          simp [hij, hmod]

/-- Theorem 3: Involution on vectors: `H_k (H_k v) = 2^k • v`. -/
theorem hadamard_involution (k : Nat) (v : Nat → Int) (i : Nat) (hi : i < 2 ^ k) :
    matVec (H k) (2 ^ k) (matVec (H k) (2 ^ k) v) i = ((2 ^ k : Nat) : Int) * v i := by
  unfold matVec
  have h1 :
      sumRange (2 ^ k) (fun m => H k i m * sumRange (2 ^ k) (fun j => H k m j * v j)) =
      sumRange (2 ^ k) (fun m => sumRange (2 ^ k) (fun j => (H k i m * H k m j) * v j)) := by
    apply sumRange_congr
    intro m _
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro j _
    rw [Int.mul_assoc]
  rw [h1, sumRange_swap]
  have h2 :
      sumRange (2 ^ k) (fun j => sumRange (2 ^ k) (fun m => (H k i m * H k m j) * v j)) =
      sumRange (2 ^ k) (fun j => if i = j then ((2 ^ k : Nat) : Int) * v i else 0) := by
    apply sumRange_congr
    intro j hj
    rw [sumRange_mul_right, hadamard_sq k i j hi hj]
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  rw [h2, sumRange_ite_eq_right]
  simp [hi]

/-- Theorem 4: Attention dot-product invariance:
    `⟨H_k q, H_k kv⟩ = 2^k ⟨q, kv⟩`.
    For normalized `Ĥ_256 = H_8 / 16`, `⟨Ĥ_256 q, Ĥ_256 kv⟩ = (256 / 256) ⟨q, kv⟩ = ⟨q, kv⟩`. -/
theorem hadamard_dot_inv (k : Nat) (q kv : Nat → Int) :
    dot (2 ^ k) (matVec (H k) (2 ^ k) q) (matVec (H k) (2 ^ k) kv) =
    ((2 ^ k : Nat) : Int) * dot (2 ^ k) q kv := by
  unfold dot matVec
  have h1 :
      sumRange (2 ^ k) (fun m => sumRange (2 ^ k) (fun i => H k m i * q i) *
                                 sumRange (2 ^ k) (fun j => H k m j * kv j)) =
      sumRange (2 ^ k) (fun m => sumRange (2 ^ k) (fun i =>
        H k m i * q i * sumRange (2 ^ k) (fun j => H k m j * kv j))) := by
    apply sumRange_congr
    intro m _
    rw [← sumRange_mul_right]
  rw [h1, sumRange_swap]
  have h2 :
      sumRange (2 ^ k) (fun i => sumRange (2 ^ k) (fun m =>
        H k m i * q i * sumRange (2 ^ k) (fun j => H k m j * kv j))) =
      sumRange (2 ^ k) (fun i => q i *
        sumRange (2 ^ k) (fun m => H k i m * sumRange (2 ^ k) (fun j => H k m j * kv j))) := by
    apply sumRange_congr
    intro i _
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro m _
    rw [hadamard_symm k m i]
    have hcomm : H k i m * q i = q i * H k i m := Int.mul_comm _ _
    rw [hcomm, Int.mul_assoc]
  rw [h2, ← sumRange_mul_left]
  apply sumRange_congr
  intro i hi
  have hinv := hadamard_involution k kv i hi
  unfold matVec at hinv
  rw [hinv]
  have hassoc : q i * (((2 ^ k : Nat) : Int) * kv i) = ((2 ^ k : Nat) : Int) * (q i * kv i) := by
    rw [← Int.mul_assoc, Int.mul_comm (q i), Int.mul_assoc]
  exact hassoc

/-- Theorem 5: Value-weighted sum linearity & inverse recovery:
    `H_k (∑_{t < T} p_t · H_k v_t) = 2^k • (∑_{t < T} p_t · v_t)`.
    Proves K8V4 attention can accumulate rotated V directly and apply `Ĥ_256` ONCE before `sigmoid(gate)`. -/
theorem hadamard_linear_inv (k T : Nat) (ps : Nat → Int) (vs : Nat → Nat → Int)
    (i : Nat) (hi : i < 2 ^ k) :
    matVec (H k) (2 ^ k) (fun d => sumRange T (fun t => ps t * matVec (H k) (2 ^ k) (vs t) d)) i =
    ((2 ^ k : Nat) : Int) * sumRange T (fun t => ps t * vs t i) := by
  unfold matVec
  have h1 :
      sumRange (2 ^ k) (fun d => H k i d * sumRange T (fun t => ps t * sumRange (2 ^ k) (fun j => H k d j * vs t j))) =
      sumRange (2 ^ k) (fun d => sumRange T (fun t => ps t * (H k i d * sumRange (2 ^ k) (fun j => H k d j * vs t j)))) := by
    apply sumRange_congr
    intro d _
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro t _
    rw [← Int.mul_assoc, Int.mul_comm (H k i d) (ps t), Int.mul_assoc]
  rw [h1, sumRange_swap, ← sumRange_mul_left]
  apply sumRange_congr
  intro t _
  rw [sumRange_mul_left]
  have hinv := hadamard_involution k (vs t) i hi
  unfold matVec at hinv
  rw [hinv]
  rw [← Int.mul_assoc, Int.mul_comm (ps t), Int.mul_assoc]

/-! ### Radix-2 Butterfly Stages & Arbitrary Subgroup-Size Kronecker Factoring -/

/-- Single radix-2 Walsh-Hadamard butterfly stage on bit `b` (`shfl_xor` stride `2^b`). -/
def butterflyStage (b : Nat) (x : Nat → Int) : Nat → Int := fun i =>
  let p := i ^^^ (1 <<< b)
  if i.testBit b = false then x i + x p else x p - x i

/-- Apply a list of butterfly stages in order (left-to-right). -/
def applyStages : List Nat → (Nat → Int) → (Nat → Int)
  | [], x => x
  | b :: bs, x => applyStages bs (butterflyStage b x)

theorem applyStages_append (bs1 bs2 : List Nat) (x : Nat → Int) :
    applyStages (bs1 ++ bs2) x = applyStages bs2 (applyStages bs1 x) := by
  induction bs1 generalizing x with
  | nil => rfl
  | cons b bs1 ih => exact ih (butterflyStage b x)

private theorem testBit_one_shiftLeft (b c : Nat) :
    (1 <<< b).testBit c = decide (b = c) := by
  rw [Nat.testBit_shiftLeft]
  by_cases h : b = c
  · subst h; simp
  · by_cases hlt : c ≥ b
    · have hpos : c - b ≥ 1 := by omega
      have htb : (1 : Nat).testBit (c - b) = false := by
        rw [Nat.testBit]
        have : 1 >>> (c - b) = 0 := by
          rw [Nat.shiftRight_eq_div_pow]
          exact Nat.div_eq_of_lt (Nat.one_lt_two_pow (by omega))
        simp [this]
      simp [h, hlt, htb]
    · simp [h, hlt]

private theorem testBit_xor_bit (i b c : Nat) :
    (i ^^^ (1 <<< b)).testBit c = (i.testBit c != decide (b = c)) := by
  rw [Nat.testBit_xor, testBit_one_shiftLeft]

private theorem xor_bit_involutive (i b : Nat) :
    (i ^^^ (1 <<< b)) ^^^ (1 <<< b) = i := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

private theorem xor_bit_comm (i b1 b2 : Nat) :
    (i ^^^ (1 <<< b1)) ^^^ (1 <<< b2) = (i ^^^ (1 <<< b2)) ^^^ (1 <<< b1) := by
  rw [Nat.xor_assoc, Nat.xor_comm (1 <<< b1) (1 <<< b2), ← Nat.xor_assoc]

/-- Any two distinct butterfly stages commute identically (zero rounding/order dependence). -/
theorem butterflyStage_comm (b1 b2 : Nat) (hne : b1 ≠ b2) (x : Nat → Int) :
    butterflyStage b1 (butterflyStage b2 x) = butterflyStage b2 (butterflyStage b1 x) := by
  funext i
  have h12 : decide (b1 = b2) = false := decide_eq_false hne
  have h21 : decide (b2 = b1) = false := decide_eq_false (Ne.symm hne)
  unfold butterflyStage
  simp only [testBit_xor_bit, h12, h21, Bool.bne_false, xor_bit_comm i b1 b2]
  cases hb1 : i.testBit b1 <;> cases hb2 : i.testBit b2 <;> simp <;> omega

theorem applyStages_stage_comm (b : Nat) (bs : List Nat) (h : ∀ c ∈ bs, b ≠ c) (x : Nat → Int) :
    applyStages bs (butterflyStage b x) = butterflyStage b (applyStages bs x) := by
  induction bs generalizing x with
  | nil => rfl
  | cons c cs ih =>
    have hbc : b ≠ c := h c (by simp)
    have hcs : ∀ d ∈ cs, b ≠ d := fun d hd => h d (by simp [hd])
    simp only [applyStages]
    rw [butterflyStage_comm c b (Ne.symm hbc) x]
    exact ih hcs (butterflyStage c x)

/-- Disjoint stage partitions commute: `(intra-lane) ∘ (warp shfl)` = `(warp shfl) ∘ (intra-lane)`. -/
theorem applyStages_append_comm (bs1 bs2 : List Nat)
    (hdisj : ∀ a ∈ bs1, ∀ b ∈ bs2, a ≠ b) (x : Nat → Int) :
    applyStages (bs1 ++ bs2) x = applyStages (bs2 ++ bs1) x := by
  induction bs1 generalizing x with
  | nil => simp
  | cons a as ih =>
    have ha : ∀ b ∈ bs2, a ≠ b := fun b hb => hdisj a (by simp) b hb
    have has : ∀ a' ∈ as, ∀ b ∈ bs2, a' ≠ b := fun a' ha' b hb => hdisj a' (by simp [ha']) b hb
    rw [List.cons_append, applyStages, ih has (butterflyStage a x)]
    rw [applyStages_append, applyStages_append]
    rw [applyStages_stage_comm a bs2 ha x]
    rfl

private theorem testBit_add_two_pow {k b m : Nat} (hb : b < k) (_hm : m < 2 ^ k) :
    (2 ^ k + m).testBit b = m.testBit b := by
  simp only [Nat.testBit]
  have hd : (2 ^ k + m) / 2 ^ b = 2 ^ (k - b) + m / 2 ^ b := by
    have hk : 2 ^ k = 2 ^ b * 2 ^ (k - b) := by
      rw [← Nat.pow_add, Nat.add_sub_cancel' (Nat.le_of_lt hb)]
    rw [hk, Nat.mul_add_div (Nat.two_pow_pos b)]
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, hd]
  have heven : 2 ^ (k - b) % 2 = 0 := by
    have hge : k - b ≥ 1 := by omega
    rw [← Nat.sub_add_cancel hge, Nat.pow_succ]
    omega
  have hmod : (2 ^ (k - b) + m / 2 ^ b) % 2 = (m / 2 ^ b) % 2 := by omega
  simp [hmod]

private theorem two_pow_lt_two_pow {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b := by
  have hle : 2 ^ (a + 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by omega) h
  have hlt : 2 ^ a < 2 ^ (a + 1) := by
    rw [Nat.pow_succ]
    have := Nat.two_pow_pos a
    omega
  omega

private theorem xor_bit_lt_two_pow {k b m : Nat} (hb : b < k) (hm : m < 2 ^ k) :
    m ^^^ (1 <<< b) < 2 ^ k := by
  apply Nat.xor_lt_two_pow hm
  rw [Nat.shiftLeft_eq, Nat.one_mul]
  exact two_pow_lt_two_pow hb

private theorem xor_bit_add_two_pow {k b m : Nat} (hb : b < k) (hm : m < 2 ^ k) :
    (2 ^ k + m) ^^^ (1 <<< b) = 2 ^ k + (m ^^^ (1 <<< b)) := by
  apply Nat.eq_of_testBit_eq
  intro c
  by_cases hck : c < k
  · rw [Nat.testBit_xor, testBit_add_two_pow hck hm,
        testBit_add_two_pow hck (xor_bit_lt_two_pow hb hm), Nat.testBit_xor]
  · have h1 : (1 <<< b).testBit c = false := by
      rw [testBit_one_shiftLeft]; exact decide_eq_false (by omega)
    have hxm : (m ^^^ (1 <<< b)) < 2 ^ k := xor_bit_lt_two_pow hb hm
    rw [Nat.testBit_xor, h1, Bool.xor_false]
    by_cases hceq : c = k
    · subst hceq
      have hdiv1 : (2 ^ c + m) / 2 ^ c = 1 := by
        rw [Nat.add_div_left _ (Nat.two_pow_pos c), Nat.div_eq_of_lt hm]
      have hdiv2 : (2 ^ c + (m ^^^ (1 <<< b))) / 2 ^ c = 1 := by
        rw [Nat.add_div_left _ (Nat.two_pow_pos c), Nat.div_eq_of_lt hxm]
      simp [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv1, hdiv2]
    · have hcgt : k + 1 ≤ c := by omega
      have hlt1 : 2 ^ k + m < 2 ^ c := by
        calc 2 ^ k + m < 2 ^ k + 2 ^ k := by omega
          _ = 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
          _ ≤ 2 ^ c := Nat.pow_le_pow_right (by omega) hcgt
      have hlt2 : 2 ^ k + (m ^^^ (1 <<< b)) < 2 ^ c := by
        calc 2 ^ k + (m ^^^ (1 <<< b)) < 2 ^ k + 2 ^ k := by omega
          _ = 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
          _ ≤ 2 ^ c := Nat.pow_le_pow_right (by omega) hcgt
      simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt1, Nat.div_eq_of_lt hlt2]

private theorem applyStages_lower_half (k : Nat) (bs : List Nat) (hbs : ∀ b ∈ bs, b < k)
    (x y : Nat → Int) (hxy : ∀ m, m < 2 ^ k → x m = y m) :
    ∀ m, m < 2 ^ k → applyStages bs x m = applyStages bs y m := by
  induction bs generalizing x y with
  | nil => exact hxy
  | cons b bs ih =>
    have hb : b < k := hbs b (by simp)
    have hbs' : ∀ c ∈ bs, c < k := fun c hc => hbs c (by simp [hc])
    intro m hm
    apply ih hbs' (butterflyStage b x) (butterflyStage b y)
    · intro u hu
      unfold butterflyStage
      dsimp only
      have hp : u ^^^ (1 <<< b) < 2 ^ k := xor_bit_lt_two_pow hb hu
      rw [hxy u hu, hxy _ hp]
    · exact hm

private theorem applyStages_upper_half (k : Nat) (bs : List Nat) (hbs : ∀ b ∈ bs, b < k)
    (x : Nat → Int) :
    ∀ m, m < 2 ^ k →
      applyStages bs x (2 ^ k + m) = applyStages bs (fun u => x (2 ^ k + u)) m := by
  induction bs generalizing x with
  | nil => intro m _; rfl
  | cons b bs ih =>
    have hb : b < k := hbs b (by simp)
    have hbs' : ∀ c ∈ bs, c < k := fun c hc => hbs c (by simp [hc])
    intro m hm
    simp only [applyStages]
    rw [ih hbs' (butterflyStage b x) m hm]
    apply applyStages_lower_half k bs hbs'
    · intro u hu
      unfold butterflyStage
      rw [testBit_add_two_pow hb hu, xor_bit_add_two_pow hb hu]
    · exact hm

/-- Theorem 6: Radix-2 butterfly stages `[0, 1, ..., k-1]` compute exact `H_k * x`. -/
theorem applyStages_range_eq_H (k : Nat) (x : Nat → Int) (i : Nat) (hi : i < 2 ^ k) :
    applyStages (List.range k) x i = matVec (H k) (2 ^ k) x i := by
  induction k generalizing x i with
  | zero =>
    have hi0 : i = 0 := by omega
    subst hi0
    simp [applyStages, matVec, sumRange, H]
  | succ k ih =>
    rw [List.range_succ, applyStages_append]
    simp only [applyStages]
    have hbs : ∀ b ∈ List.range k, b < k := fun b hb => List.mem_range.mp hb
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    unfold butterflyStage
    by_cases hil : i < 2 ^ k
    · have hbit : i.testBit k = false := by
        simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hil]
      have hpart : i ^^^ (1 <<< k) = 2 ^ k + i := by
        apply Nat.eq_of_testBit_eq
        intro c
        rw [testBit_xor_bit]
        by_cases hck : c < k
        · have hne : decide (k = c) = false := decide_eq_false (by omega)
          rw [hne, Bool.bne_false, testBit_add_two_pow hck hil]
        · by_cases hceq : c = k
          · subst hceq
            have hdiv : (2 ^ c + i) / 2 ^ c = 1 := by
              rw [Nat.add_div_left _ (Nat.two_pow_pos c), Nat.div_eq_of_lt hil]
            simp [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv, Nat.div_eq_of_lt hil]
          · have hne : decide (k = c) = false := decide_eq_false (by omega)
            have hcgt : k + 1 ≤ c := by omega
            have hlt1 : i < 2 ^ c := Nat.lt_of_lt_of_le hil (Nat.pow_le_pow_right (by omega) (by omega))
            have hlt2 : 2 ^ k + i < 2 ^ c := by
              calc 2 ^ k + i < 2 ^ k + 2 ^ k := by omega
                _ = 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
                _ ≤ 2 ^ c := Nat.pow_le_pow_right (by omega) hcgt
            simp [hne, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt1, Nat.div_eq_of_lt hlt2]
      rw [hbit, hpart]
      simp only [ite_true]
      rw [ih x i hil, applyStages_upper_half k (List.range k) hbs x i hil,
          ih (fun u => x (2 ^ k + u)) i hil]
      unfold matVec
      rw [hpow, sumRange_append]
      congr 1
      · apply sumRange_congr; intro m hm
        simp [H, hil, Nat.mod_eq_of_lt hil, Nat.mod_eq_of_lt hm]
      · apply sumRange_congr; intro m hm
        simp [H, hil, Nat.mod_eq_of_lt hil, Nat.add_mod_left, Nat.mod_eq_of_lt hm]
    · have him : i - 2 ^ k < 2 ^ k := by omega
      have hieq : i = 2 ^ k + (i - 2 ^ k) := by omega
      have hbit : i.testBit k = true := by
        have hdiv : i / 2 ^ k = 1 := by
          rw [hieq, Nat.add_div_left _ (Nat.two_pow_pos k), Nat.div_eq_of_lt him]
        simp [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv]
      have hpart : i ^^^ (1 <<< k) = i - 2 ^ k := by
        apply Nat.eq_of_testBit_eq
        intro c
        rw [testBit_xor_bit]
        by_cases hck : c < k
        · have hne : decide (k = c) = false := decide_eq_false (by omega)
          rw [hne, Bool.bne_false]
          exact calc i.testBit c = (2 ^ k + (i - 2 ^ k)).testBit c := by rw [← hieq]
            _ = (i - 2 ^ k).testBit c := testBit_add_two_pow hck him
        · by_cases hceq : c = k
          · subst hceq
            have hzero : (i - 2 ^ c).testBit c = false := by
              simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt him]
            simp [hbit, hzero]
          · have hne : decide (k = c) = false := decide_eq_false (by omega)
            have hcgt : k + 1 ≤ c := by omega
            have hlt1 : i < 2 ^ c := by
              calc i < 2 ^ (k + 1) := hi
                _ ≤ 2 ^ c := Nat.pow_le_pow_right (by omega) hcgt
            have hlt2 : i - 2 ^ k < 2 ^ c :=
              Nat.lt_of_lt_of_le him (Nat.pow_le_pow_right (by omega) (by omega))
            simp [hne, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt1, Nat.div_eq_of_lt hlt2]
      rw [hbit, hpart]
      simp only [Bool.true_eq_false, ite_false]
      have h1_eval : applyStages (List.range k) x (i - 2 ^ k) = matVec (H k) (2 ^ k) x (i - 2 ^ k) :=
        ih x (i - 2 ^ k) him
      have h2_eval : applyStages (List.range k) x i = matVec (H k) (2 ^ k) (fun u => x (2 ^ k + u)) (i - 2 ^ k) :=
        calc applyStages (List.range k) x i
            = applyStages (List.range k) x (2 ^ k + (i - 2 ^ k)) := by rw [← hieq]
          _ = applyStages (List.range k) (fun u => x (2 ^ k + u)) (i - 2 ^ k) :=
                applyStages_upper_half k (List.range k) hbs x (i - 2 ^ k) him
          _ = matVec (H k) (2 ^ k) (fun u => x (2 ^ k + u)) (i - 2 ^ k) :=
                ih (fun u => x (2 ^ k + u)) (i - 2 ^ k) him
      rw [h1_eval, h2_eval]
      unfold matVec
      rw [hpow, sumRange_append]
      have hmod_i : i % 2 ^ k = i - 2 ^ k :=
        calc i % 2 ^ k = (2 ^ k + (i - 2 ^ k)) % 2 ^ k := by rw [← hieq]
          _ = (i - 2 ^ k) % 2 ^ k := Nat.add_mod_left _ _
          _ = i - 2 ^ k := Nat.mod_eq_of_lt him
      have hleft :
          sumRange (2 ^ k) (fun m => H (k + 1) i m * x m) =
          sumRange (2 ^ k) (fun m => H k (i - 2 ^ k) m * x m) := by
        apply sumRange_congr; intro m hm
        simp [H, hil, hm, hmod_i, Nat.mod_eq_of_lt hm]
      have hright :
          sumRange (2 ^ k) (fun m => H (k + 1) i (2 ^ k + m) * x (2 ^ k + m)) =
          -(sumRange (2 ^ k) (fun m => H k (i - 2 ^ k) m * x (2 ^ k + m))) := by
        rw [← sumRange_neg]
        apply sumRange_congr; intro m hm
        have hge2 : ¬(2 ^ k + m < 2 ^ k) := by omega
        simp [H, hil, hge2, hmod_i, Nat.add_mod_left, Nat.mod_eq_of_lt hm, Int.neg_mul]
      rw [hleft, hright]
      dsimp only
      omega

private theorem range_split (a b : Nat) :
    List.range (a + b) = List.range a ++ (List.range b).map (· + a) := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [Nat.add_succ, List.range_succ, List.range_succ, List.map_append,
        List.map_singleton, ih, List.append_assoc]
    simp [Nat.add_comm]

/-- Theorem 7: Universal Subgroup-Size Kronecker Factoring Equivalence.
    For ANY dimension `2^k` and ANY subgroup size `2^s` (`s ≤ k`, e.g., `k=8` and `s ∈ {3,4,5,6,7}`
    covering Intel Xe `sg=8`, Mali `sg=16`, CUDA/Metal/RDNA `sg=32`, CDNA/Adreno `sg=64`, Adreno a7xx `sg=128`):
    - Intra-lane stages `[0..k-s-1]` followed by subgroup `shfl_xor` stages `[k-s..k-1]`
    - Subgroup `shfl_xor` stages `[k-s..k-1]` followed by intra-lane stages `[0..k-s-1]`
    - Subgroup `shfl_xor` stages `[0..s-1]` followed by shared-memory stages `[s..k-1]`
    ALL produce the **BIT-IDENTICAL** output `H_k * x`! -/
theorem hadamard_factor_equiv (k s : Nat) (hs : s ≤ k) (x : Nat → Int) (i : Nat) (hi : i < 2 ^ k) :
    let intraStages := List.range (k - s)
    let shflHighStages := (List.range s).map (· + (k - s))
    let shflLowStages := List.range s
    let smemHighStages := (List.range (k - s)).map (· + s)
    applyStages (intraStages ++ shflHighStages) x i = matVec (H k) (2 ^ k) x i ∧
    applyStages (shflHighStages ++ intraStages) x i = matVec (H k) (2 ^ k) x i ∧
    applyStages (shflLowStages ++ smemHighStages) x i = matVec (H k) (2 ^ k) x i := by
  have hk1 : (k - s) + s = k := Nat.sub_add_cancel hs
  have hk2 : s + (k - s) = k := by omega
  have h1 : List.range (k - s) ++ (List.range s).map (· + (k - s)) = List.range k := by
    rw [← range_split, hk1]
  have h2 : List.range s ++ (List.range (k - s)).map (· + s) = List.range k := by
    rw [← range_split, hk2]
  have hdisj : ∀ a ∈ List.range (k - s), ∀ b ∈ (List.range s).map (· + (k - s)), a ≠ b := by
    intro a ha b hb
    rw [List.mem_range] at ha
    rw [List.mem_map] at hb
    rcases hb with ⟨c, _, rfl⟩
    omega
  refine ⟨?_, ?_, ?_⟩
  · rw [h1]; exact applyStages_range_eq_H k x i hi
  · rw [← applyStages_append_comm _ _ hdisj x, h1]
    exact applyStages_range_eq_H k x i hi
  · rw [h2]; exact applyStages_range_eq_H k x i hi

/-- Concrete instantiation for Wave-12 `H_256` (`k = 8`) across all 5 GPU subgroup sizes (`8,16,32,64,128`). -/
theorem hadamard_256_all_subgroups (s : Nat) (hs : 3 ≤ s ∧ s ≤ 7) (x : Nat → Int) (i : Nat) (hi : i < 256) :
    applyStages (List.range (8 - s) ++ (List.range s).map (· + (8 - s))) x i =
    applyStages (List.range s ++ (List.range (8 - s)).map (· + s)) x i := by
  have h := hadamard_factor_equiv 8 s (by omega) x i hi
  rw [h.1, h.2.2]

end EurekaQuant.Hadamard
