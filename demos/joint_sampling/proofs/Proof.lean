import demos.joint_sampling.Spec
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.MeasureTheory.Integral.Lebesgue.Countable
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Probability.ProductMeasure

/-!
# The proof

The cache records the context of each batched model prediction. A label is
committed only using a table for the labels already committed. Thus the sampler
agrees pointwise with the sequential inverse-CDF process, whose law is the
product of the model's conditional probabilities. Each point triggers at most
one cache refresh.
-/

/-! ## 1. Reading a label by the inverse CDF

`Methods.lean` reads a label from a prediction `p`, given as a list, with
`inverseCDF`. The proof works with `classOf`, on a prediction given as a function
`Fin C → ℝ`. Over `ℝ`, they agree (`inverseCDF_ofFn`). For a probability distribution
`p`, the random numbers in `[0, 1)` whose class is `c` form the interval
`[p 0 + … + p (c - 1), p 0 + … + p c)`, of length `p c` (`uniform_classOf`).
-/

namespace JointSampling

open Finset

variable {C : ℕ}

/-- The class whose interval contains `x`, when `[0, 1)` is cut into consecutive
intervals of lengths `p 0, p 1, …, p (C - 1)` (the inverse of the CDF): the number of
classes `c`, before the last, whose interval ends at or before `x`, that is, with
`p 0 + … + p c ≤ x`. -/
noncomputable def classOf (p : Fin C → ℝ) (x : ℝ) : ℕ :=
  ((List.finRange C).filter fun c => c.val + 1 < C ∧ ∑ i ∈ Finset.Iic c, p i ≤ x).length

/-- `upTo l c` is the sum of the first `c + 1` entries of `l`. -/
theorem upTo_eq_sum (l : List ℝ) (c : ℕ) : upTo l c = (l.take (c + 1)).sum := by
  unfold upTo
  rw [List.sum_eq_foldl]

/-- The end of the interval of class `c`, from the list of probabilities, is
`p 0 + … + p c`. -/
theorem upTo_ofFn (p : Fin C → ℝ) (c : Fin C) :
    upTo (List.ofFn p) c = ∑ i ∈ Iic c, p i := by
  rw [upTo_eq_sum, List.sum_take_ofFn]
  congr 1
  ext j
  simp only [Finset.mem_Iic, Finset.mem_filter, Finset.mem_univ, true_and, Fin.le_iff_val_le_val]
  omega

/-- **The inverse CDF of `Methods.lean` is the one of `Spec.lean`.** -/
theorem inverseCDF_ofFn (p : Fin C → ℝ) (x : ℝ) :
    inverseCDF (List.ofFn p) x = classOf p x := by
  unfold inverseCDF classOf
  rw [List.length_ofFn, ← List.countP_eq_length_filter, ← List.countP_eq_length_filter]
  -- Both count classes `c` with `c + 1 < C` whose interval ends at or before `x`: one
  -- over `0, …, C - 2`, the other over `0, …, C - 1`, where `C - 1` never counts.
  set Q : ℕ → Bool := fun n => decide (n + 1 < C ∧ ¬ x < upTo (List.ofFn p) n) with hQ
  have h1 :
      (List.finRange C).countP (fun c : Fin C => decide (↑c + 1 < C ∧ ∑ i ∈ Iic c, p i ≤ x)) =
        (List.range C).countP Q := by
    rw [← List.map_coe_finRange_eq_range, List.countP_map]
    apply List.countP_congr
    intro c _
    simp [hQ, upTo_ofFn]
  rw [h1]
  cases C with
  | zero => simp
  | succ m =>
    rw [List.range_succ, List.countP_append]
    simp only [Nat.add_sub_cancel]
    have h2 : List.countP Q [m] = 0 := by simp [hQ]
    rw [h2, Nat.add_zero (List.countP Q (List.range m))]
    apply List.countP_congr
    intro n hn
    simp only [List.mem_range] at hn
    simp [hQ, hn]

end JointSampling

namespace JointSampling

open Finset MeasureTheory

variable {C : ℕ}

/-! ### One label -/

/-- `classOf p x` counts the classes, before the last, whose interval ends at or before
`x`. -/
theorem classOf_eq_card (p : Fin C → ℝ) (x : ℝ) :
    classOf p x = #{c | c.val + 1 < C ∧ ∑ i ∈ Iic c, p i ≤ x} := by
  unfold classOf
  rw [Fin.univ_def]
  rfl

/-- For a property `P` of classes that holds for all classes before any class it holds
for, the number of classes with `P` is `c` exactly when `P` holds before `c` and not at
`c`. -/
theorem card_filter_eq_iff (P : Fin C → Prop) [DecidablePred P]
    (hP : ∀ i j, i ≤ j → P j → P i) (c : Fin C) :
    #{j | P j} = (c : ℕ) ↔ (∀ j < c, P j) ∧ ¬ P c := by
  constructor
  · intro h
    refine ⟨fun j hj => ?_, fun hc => ?_⟩
    · by_contra hPj
      have hsub : ({j | P j} : Finset (Fin C)) ⊆ Iio j := by
        intro i hi
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
        simp only [Finset.mem_Iio]
        by_contra hij
        exact hPj (hP j i (not_lt.mp hij) hi)
      have := Finset.card_le_card hsub
      rw [Fin.card_Iio, h] at this
      exact absurd hj (not_lt.mpr (Fin.le_iff_val_le_val.mpr this))
    · have hsub : Iic c ⊆ ({j | P j} : Finset (Fin C)) := by
        intro i hi
        simp only [Finset.mem_Iic] at hi
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        exact hP i c hi hc
      have := Finset.card_le_card hsub
      rw [Fin.card_Iic, h] at this
      omega
  · rintro ⟨h1, h2⟩
    have : ({j | P j} : Finset (Fin C)) = Iio c := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_Iio]
      constructor
      · intro hj
        by_contra hjc
        exact h2 (hP c j (not_lt.mp hjc) hj)
      · exact h1 j
    rw [this, Fin.card_Iio]

/-- For `p ≥ 0`, the ends of the intervals increase with the class. -/
theorem sum_Iic_mono (p : Fin C → ℝ) (hp : ∀ c, 0 ≤ p c) {i j : Fin C} (h : i ≤ j) :
    ∑ k ∈ Iic i, p k ≤ ∑ k ∈ Iic j, p k :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.Iic_subset_Iic.mpr h) (fun k _ _ => hp k)

/-- For a probability distribution, every interval ends at or before `1`. -/
theorem sum_Iic_le_one (p : Fin C → ℝ) (hp : ∀ c, 0 ≤ p c) (hsum : ∑ c, p c = 1)
    (c : Fin C) : ∑ k ∈ Iic c, p k ≤ 1 := by
  rw [← hsum]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun k _ _ => hp k)

/-- For a probability distribution `p` and `x` in `[0, 1)`: `x` is in the interval of
class `c` exactly when `p 0 + … + p (c - 1) ≤ x < p 0 + … + p c`. -/
theorem classOf_eq_iff (p : Fin C → ℝ) (hp : ∀ c, 0 ≤ p c) (hsum : ∑ c, p c = 1)
    (c : Fin C) {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x < 1) :
    classOf p x = c ↔ ∑ i ∈ Iio c, p i ≤ x ∧ x < ∑ i ∈ Iic c, p i := by
  rw [classOf_eq_card, card_filter_eq_iff]
  · apply and_congr
    · -- the classes before `c`
      by_cases h0 : c.val = 0
      · have hempty : Iio c = ∅ := by
          ext j
          simp only [Finset.mem_Iio, Finset.notMem_empty, iff_false, not_lt,
            Fin.le_iff_val_le_val]
          omega
        rw [hempty, Finset.sum_empty]
        refine iff_of_true (fun j hj => ?_) hx0
        rw [Fin.lt_def] at hj
        omega
      · obtain ⟨m, hm⟩ : ∃ m, c.val = m + 1 := ⟨c.val - 1, by omega⟩
        have hmC : m < C := by omega
        have hIio : Iio c = Iic (⟨m, hmC⟩ : Fin C) := by
          ext j
          simp only [Finset.mem_Iio, Finset.mem_Iic, Fin.lt_def, Fin.le_iff_val_le_val]
          omega
        rw [hIio]
        constructor
        · intro h
          exact (h ⟨m, hmC⟩ (by rw [Fin.lt_def, Fin.val_mk]; omega)).2
        · intro h j hj
          refine ⟨by rw [Fin.lt_def] at hj; omega, le_trans (sum_Iic_mono p hp ?_) h⟩
          show j.val ≤ m
          rw [Fin.lt_def] at hj
          omega
    · -- the class `c` itself
      by_cases hc : c.val + 1 < C
      · simp [hc]
      · have huniv : Iic c = univ := by
          ext j
          simp only [Finset.mem_Iic, Finset.mem_univ, iff_true, Fin.le_iff_val_le_val]
          omega
        rw [huniv, hsum]
        simp [hc, hx1]
  · intro i j hij hj
    exact ⟨by rw [Fin.le_iff_val_le_val] at hij; omega, le_trans (sum_Iic_mono p hp hij) hj.2⟩

/-- **One label.** For a probability distribution `p`, a uniform random number on
`[0, 1)` falls in the interval of class `c` with probability `p c`. -/
theorem uniform_classOf (p : Fin C → ℝ) (hp : ∀ c, 0 ≤ p c) (hsum : ∑ c, p c = 1)
    (c : Fin C) :
    volume.restrict (Set.Ico (0 : ℝ) 1) {x | classOf p x = c} = ENNReal.ofReal (p c) := by
  rw [Measure.restrict_apply' measurableSet_Ico]
  have hset : {x | classOf p x = c} ∩ Set.Ico 0 1 =
      Set.Ico (∑ i ∈ Iio c, p i) (∑ i ∈ Iic c, p i) := by
    ext x
    simp only [Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_Ico]
    constructor
    · rintro ⟨h, h0, h1⟩
      exact (classOf_eq_iff p hp hsum c h0 h1).mp h
    · rintro ⟨h0, h1⟩
      have hx0 : 0 ≤ x := le_trans (Finset.sum_nonneg fun i _ => hp i) h0
      have hx1 : x < 1 := lt_of_lt_of_le h1 (sum_Iic_le_one p hp hsum c)
      exact ⟨(classOf_eq_iff p hp hsum c hx0 hx1).mpr ⟨h0, h1⟩, hx0, hx1⟩
  rw [hset, Real.volume_Ico, ← Finset.Iio_insert, Finset.sum_insert Finset.notMem_Iio_self]
  congr 1
  ring

end JointSampling

/-! ## 2. Labelling the points one after the other

A *point process* labels test points one after the other. Its state `s` knows the
labels so far (`H s`); at each point it reads that point's own noise `x`, decides an
outcome `D s x` (a label and a flag), and moves to the state `N s (D s x)`, whose
labels are those of `s` followed by the new label.

`runProcess_law`: if, from every state, the label of the next point has the law
`π (H s)` when its noise has the law `μX`, then with independent noise for the points
(`Measure.pi`), the labels of `n` points are a given list with the product of `π`
along it (`pathProb`). The proof splits off the first point's noise (Fubini) and
inducts on the number of points.
-/

namespace JointSampling

open MeasureTheory

section Process

variable {X St : Type} [MeasurableSpace X]

/-- The labels after `n` more points from the state `s`, with noise `ω i` for the
`i`-th of them. -/
def runProcess (H : St → List ℕ) (D : St → X → ℕ × Bool) (N : St → ℕ × Bool → St) :
    (n : ℕ) → St → (Fin n → X) → List ℕ
  | 0, s, _ => H s
  | n + 1, s, ω => runProcess H D N n (N s (D s (ω 0))) (Fin.tail ω)

/-- The probability that `n` more labels after the labels `h` give the labels `Y`:
the product of `π` along `Y`, if `Y` is `h` followed by `n` labels, and `0` otherwise. -/
noncomputable def pathProb (π : List ℕ → ℕ → ENNReal) (n : ℕ) (h Y : List ℕ) : ENNReal :=
  if h <+: Y ∧ Y.length = h.length + n then
    ∏ i ∈ Finset.range n, π (Y.take (h.length + i)) (Y.getD (h.length + i) 0)
  else 0

/-- Only the next label of `Y` continues towards `Y`. -/
theorem pathProb_ne (π : List ℕ → ℕ → ENNReal) (n : ℕ) (h Y : List ℕ) (c : ℕ)
    (hc : c ≠ Y.getD h.length 0) : pathProb π n (h ++ [c]) Y = 0 := by
  unfold pathProb
  rw [ite_eq_right]
  rintro ⟨⟨t, rfl⟩, _⟩
  apply hc
  simp

/-- One more label: the next label of `Y`, then `n` more. -/
theorem pathProb_succ (π : List ℕ → ℕ → ENNReal) (n : ℕ) (h Y : List ℕ) :
    pathProb π (n + 1) h Y =
      pathProb π n (h ++ [Y.getD h.length 0]) Y * π h (Y.getD h.length 0) := by
  unfold pathProb
  by_cases hp : h <+: Y ∧ Y.length = h.length + (n + 1)
  · obtain ⟨⟨t, rfl⟩, hlen⟩ := hp
    obtain ⟨c, t, rfl⟩ : ∃ c t', t = c :: t' := by
      cases t with
      | nil => simp at hlen
      | cons c t' => exact ⟨c, t', rfl⟩
    have hget : (h ++ c :: t).getD h.length 0 = c := by simp
    rw [hget, ite_eq_left ⟨List.prefix_append _ _, hlen⟩, ite_eq_left]
    · rw [Finset.prod_range_succ']
      congr 1
      · refine Finset.prod_congr rfl fun i _ => ?_
        simp only [List.length_append, List.length_singleton]
        rw [show h.length + 1 + i = h.length + (i + 1) by omega]
      · simp
    · refine ⟨⟨t, by simp⟩, ?_⟩
      simp only [List.length_append, List.length_cons, List.length_nil] at hlen ⊢
      omega
  · rw [ite_eq_right hp, ite_eq_right, zero_mul]
    rintro ⟨hpre, hlen⟩
    apply hp
    refine ⟨(List.prefix_append h [Y.getD h.length 0]).trans hpre, ?_⟩
    simp only [List.length_append, List.length_singleton] at hlen
    omega

variable (H : St → List ℕ) (D : St → X → ℕ × Bool) (N : St → ℕ × Bool → St)

/-- The noise of the first point, and that of the others. -/
theorem piFinSuccAbove_zero_apply (n : ℕ) (ω : Fin (n + 1) → X) :
    MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => X) 0 ω = (ω 0, Fin.tail ω) := by
  simp [MeasurableEquiv.piFinSuccAbove_apply, Fin.insertNthEquiv]

/-- The noise of the first point, and that of the others, that lead to the labels `Y`:
a countable union of products, one for each outcome of the first point. -/
theorem measurableSet_runProcess_step (hD : ∀ s, Measurable (D s)) (n : ℕ) (s : St)
    (Y : List ℕ) (hn : ∀ s', MeasurableSet {ω : Fin n → X | runProcess H D N n s' ω = Y}) :
    MeasurableSet {p : X × (Fin n → X) | runProcess H D N n (N s (D s p.1)) p.2 = Y} := by
  have : {p : X × (Fin n → X) | runProcess H D N n (N s (D s p.1)) p.2 = Y} =
      ⋃ e : ℕ × Bool, (D s ⁻¹' {e}) ×ˢ {ω | runProcess H D N n (N s e) ω = Y} := by
    ext ⟨x, ω⟩
    simp
  rw [this]
  exact MeasurableSet.iUnion fun e =>
    ((hD s) (measurableSet_singleton e)).prod (hn (N s e))

/-- The noise that leads to the labels `Y` is measurable. -/
theorem measurableSet_runProcess (hD : ∀ s, Measurable (D s)) :
    ∀ (n : ℕ) (s : St) (Y : List ℕ), MeasurableSet {ω : Fin n → X | runProcess H D N n s ω = Y}
  | 0, s, Y => by
    by_cases h : H s = Y
    · simp [runProcess, h]
    · simp [runProcess, h]
  | n + 1, s, Y => by
    have hE := measurableSet_runProcess_step H D N hD n s Y
      (fun s' => measurableSet_runProcess hD n s' Y)
    have : {ω : Fin (n + 1) → X | runProcess H D N (n + 1) s ω = Y} =
        MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => X) 0 ⁻¹'
          {p : X × (Fin n → X) | runProcess H D N n (N s (D s p.1)) p.2 = Y} := by
      ext ω
      simp only [Set.mem_ofPred_eq, Set.mem_preimage, piFinSuccAbove_zero_apply]
      rfl
    rw [this]
    exact (MeasurableEquiv.measurable _) hE

/-- **One label per point.** If each step appends one label, and from every state the
next label is `c` with probability `π (H s) c` under the noise `μX` of the point, then
with independent noise for `n` points, the labels are `Y` with the probability
`pathProb π n (H s) Y`. -/
theorem runProcess_law (μX : Measure X) [IsProbabilityMeasure μX]
    (π : List ℕ → ℕ → ENNReal)
    (hN : ∀ s e, H (N s e) = H s ++ [e.1]) (hD : ∀ s, Measurable (D s))
    (hlaw : ∀ s c, μX {x | (D s x).1 = c} = π (H s) c) :
    ∀ (n : ℕ) (s : St) (Y : List ℕ),
      Measure.pi (fun _ : Fin n => μX) {ω | runProcess H D N n s ω = Y} = pathProb π n (H s) Y
  | 0, s, Y => by
    rw [Measure.pi_of_empty]
    by_cases h : H s = Y
    · simp [runProcess, h, pathProb]
    · simp only [runProcess, h, Set.ofPred_false, measure_empty, pathProb, Nat.add_zero,
        Finset.range_zero, Finset.prod_empty]
      rw [ite_eq_right]
      exact fun ⟨hp, hl⟩ => h (hp.eq_of_length hl.symm)
  | n + 1, s, Y => by
    have hE := measurableSet_runProcess_step H D N hD n s Y
      (fun s' => measurableSet_runProcess H D N hD n s' Y)
    have hmp := measurePreserving_piFinSuccAbove (fun _ : Fin (n + 1) => μX) 0
    have hset : {ω : Fin (n + 1) → X | runProcess H D N (n + 1) s ω = Y} =
        MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => X) 0 ⁻¹'
          {p : X × (Fin n → X) | runProcess H D N n (N s (D s p.1)) p.2 = Y} := by
      ext ω
      simp only [Set.mem_ofPred_eq, Set.mem_preimage, piFinSuccAbove_zero_apply]
      rfl
    rw [hset, hmp.measure_preimage hE.nullMeasurableSet, Measure.prod_apply hE]
    -- The rest of the noise, given the first point's: by induction.
    have hinner : ∀ x, Measure.pi (fun _ : Fin n => μX)
        (Prod.mk x ⁻¹' {p : X × (Fin n → X) | runProcess H D N n (N s (D s p.1)) p.2 = Y}) =
          (fun c => pathProb π n (H s ++ [c]) Y) (D s x).1 := by
      intro x
      have := runProcess_law μX π hN hD hlaw n (N s (D s x)) Y
      rw [hN] at this
      exact this
    simp_rw [hinner]
    -- The first point's label.
    have hL : Measurable fun x => (D s x).1 := measurable_fst.comp (hD s)
    rw [← lintegral_map (f := fun c => pathProb π n (H s ++ [c]) Y) measurable_from_nat hL,
      lintegral_countable']
    simp_rw [Measure.map_apply hL (measurableSet_singleton _)]
    rw [tsum_eq_single (Y.getD (H s).length 0)]
    · rw [pathProb_succ]
      congr 1
      exact hlaw s _
    · intro c hc
      rw [pathProb_ne π n (H s) Y c hc, zero_mul]

end Process

end JointSampling

/-! ## 3. The batched sampler and its sequential law

`sample` (in `Methods.lean`) labels the test points in order. Point `k` reads its label
from the model's prediction given the labels before it, at its first random number, by
the inverse CDF (`seqDecide`). So the label has the model's prediction as its law
(`seqDecide_law`, from section 1). The code is the point process of section 2 with this
step (`run_eq`), and the random numbers, grouped by point, are independent across
points (`measurePreserving_byPoint`), so section 2 gives the joint distribution
(`exact`). Each point makes at most one call of the model (`calls_le`).
-/

namespace JointSampling

open Finset MeasureTheory

noncomputable section

variable {K C : ℕ}

/-- The uniform distribution on `[0, 1)`. -/
abbrev unif : Measure ℝ := volume.restrict (Set.Ico 0 1)

theorem isProbabilityMeasure_unif : IsProbabilityMeasure unif := ⟨by simp⟩

/-- The random numbers of one point. -/
abbrev unifPoint : Measure (Fin draws → ℝ) := Measure.pi fun _ => unif

theorem inverseCDF_mono (l : List ℝ) : Monotone (inverseCDF l) := by
  intro x y hxy
  unfold inverseCDF
  rw [← List.countP_eq_length_filter, ← List.countP_eq_length_filter]
  apply List.countP_mono_left
  intro c _ hc
  simp only [decide_eq_true_eq, not_lt] at hc ⊢
  exact le_trans hc hxy

theorem measurable_inverseCDF (l : List ℝ) : Measurable (inverseCDF l) :=
  (inverseCDF_mono l).measurable

theorem inverseCDF_lt (l : List ℝ) (hl : 0 < l.length) (x : ℝ) : inverseCDF l x < l.length := by
  unfold inverseCDF
  have := List.length_filter_le (fun c => decide ¬ x < upTo l c) (List.range (l.length - 1))
  rw [List.length_range] at this
  omega

theorem classOf_lt (hC : 0 < C) (p : Fin C → ℝ) (x : ℝ) : classOf p x < C := by
  rw [← inverseCDF_ofFn]
  simpa using inverseCDF_lt (List.ofFn p) (by simpa using hC) x

/-- A valid model has at least one class. -/
theorem valid_pos {q : Model C} (hq : q.Valid) : 0 < C := by
  rcases Nat.eq_zero_or_pos C with h0 | h0
  · subst h0
    have := (hq [] 0).2
    simp at this
  · exact h0

/-! ### One point -/

/-- The index of a point's first random number, which sequential sampling reads. -/
def firstDraw : Fin draws := ⟨0, by decide⟩

/-- What sequential sampling does at the next point, `h.length`: read its label from the
model's prediction given the labels `h`, at the point's first random number. -/
def seqDecide (q : Model C) (h : List ℕ) (x : Fin draws → ℝ) : ℕ × Bool :=
  (inverseCDF (List.ofFn (q h h.length)) (x firstDraw), false)

/-- The labels after a point: its label appended. -/
def seqNext (h : List ℕ) (e : ℕ × Bool) : List ℕ := h ++ [e.1]

theorem measurable_seqDecide (q : Model C) (h : List ℕ) : Measurable (seqDecide q h) :=
  ((measurable_inverseCDF _).comp (measurable_pi_apply _)).prodMk measurable_const

/-- The law of the next label after the labels `h`: the model's prediction. -/
def seqLaw (q : Model C) (h : List ℕ) (c : ℕ) : ENNReal :=
  ENNReal.ofReal (if hc : c < C then q h h.length ⟨c, hc⟩ else 0)

/-- **One point.** The label of the next point has the model's prediction as its law. -/
theorem seqDecide_law (q : Model C) (hq : q.Valid) (h : List ℕ) (c : ℕ) :
    unifPoint {x | (seqDecide q h x).1 = c} = seqLaw q h c := by
  have := isProbabilityMeasure_unif
  have hC := valid_pos hq
  have hset : {x | (seqDecide q h x).1 = c} =
      Function.eval firstDraw ⁻¹' {y | inverseCDF (List.ofFn (q h h.length)) y = c} := rfl
  have hms : MeasurableSet {y | inverseCDF (List.ofFn (q h h.length)) y = c} :=
    (measurable_inverseCDF _) (measurableSet_singleton c)
  rw [hset, (measurePreserving_eval (fun _ : Fin draws => unif) firstDraw).measure_preimage
    hms.nullMeasurableSet]
  simp only [inverseCDF_ofFn]
  by_cases hc : c < C
  · simp only [seqLaw, hc, ↓reduceDIte]
    exact uniform_classOf _ (hq _ _).1 (hq _ _).2 ⟨c, hc⟩
  · have hempty : {y | classOf (q h h.length) y = c} = ∅ := by
      ext y
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      have := classOf_lt hC (q h h.length) y
      omega
    simp [hempty, seqLaw, hc]

/-! ### The code -/

/-- The random numbers grouped by point: those of point `k` are `u (k, i)`. -/
def byPoint (u : Fin K × Fin draws → ℝ) : Fin K → Fin draws → ℝ := fun k i => u (k, i)

/-- Grouped by point, independent uniforms are independent across points. -/
theorem measurePreserving_byPoint :
    MeasurePreserving (byPoint (K := K)) (uniforms K) (Measure.pi fun _ : Fin K => unifPoint) := by
  have := isProbabilityMeasure_unif
  refine ⟨(MeasurableEquiv.curry (Fin K) (Fin draws) ℝ).measurable, ?_⟩
  have := Measure.infinitePi_map_curry (fun (_ : Fin K) (_ : Fin draws) => unif)
  simp only [Measure.infinitePi_eq_pi] at this
  exact this

/-- One point of the code, over `ℝ`, with the model answering as `answer` says. -/
def seqStep (K : ℕ) (q : Model C) (noise : List (List ℝ)) (labels : List ℕ) (k : ℕ) :
    List ℕ :=
  labels ++ [inverseCDF (((answer K q [labels]).headD []).getD k []) ((noise.getD k []).headD 0)]

/-- Prediction table returned for a given context. -/
private def modelTable (K : ℕ) (q : Model C) (ys : List ℕ) : Predictions ℝ :=
  (List.range K).map fun k => List.ofFn (q ys k)

private def CacheOK (K : ℕ) (q : Model C) (cache : Cache ℝ) : Prop :=
  ∀ ys table, (ys, table) ∈ cache → table = modelTable K q ys

private theorem fresh_ok (K : ℕ) (q : Model C) (ps : List (List ℕ)) :
    CacheOK K q (ps.zip (answer K q ps)) := by
  induction ps with
  | nil => simp [CacheOK]
  | cons p ps ih =>
    intro ys table hm
    change (ys, table) ∈ (p, modelTable K q p) :: ps.zip (answer K q ps) at hm
    rcases List.mem_cons.mp hm with he | he
    · cases he
      rfl
    · exact ih _ _ he

private theorem hit_ok {q : Model C} {cache : Cache ℝ} {ys : List ℕ}
    {hit : Predictions ℝ × Cache ℝ} (hc : CacheOK K q cache)
    (hh : cacheHit ys cache = some hit) :
    hit.1 = modelTable K q ys ∧ CacheOK K q hit.2 := by
  cases cache with
  | nil => simp [cacheHit] at hh
  | cons entry rest =>
    rcases entry with ⟨p, table⟩
    by_cases he : p = ys
    · subst p
      simp [cacheHit] at hh
      subst hit
      exact ⟨hc _ _ (by simp), fun _ _ hm => hc _ _ (List.mem_cons_of_mem _ hm)⟩
    · simp [cacheHit, he] at hh

private abbrev plainAsk (K : ℕ) (q : Model C) (ps : List (List ℕ)) :
    Id (List (Predictions ℝ)) := pure (answer K q ps)

private theorem fetch_ok (q : Model C) (width : ℕ) (noise prev : Predictions ℝ)
    (ys : List ℕ) (k : ℕ) (cache : Cache ℝ) (hc : CacheOK K q cache) :
    let hit := Id.run (fetch (plainAsk K q) width noise prev ys k cache)
    hit.1 = modelTable K q ys ∧ CacheOK K q hit.2 := by
  cases hh : cacheHit ys cache with
  | none =>
    simp only [fetch, hh]
    exact ⟨rfl, fresh_ok K q _⟩
  | some hit =>
    simp only [fetch, hh]
    exact hit_ok hc hh

private theorem sampleFrom_fold (q : Model C) (width : ℕ) (noise : Predictions ℝ)
    (ks ys : List ℕ) (prev : Predictions ℝ) (cache : Cache ℝ) (hc : CacheOK K q cache) :
    Id.run (sampleFrom (plainAsk K q) width noise ks ys prev cache) =
      ks.foldl (seqStep K q noise) ys := by
  induction ks generalizing ys prev cache with
  | nil => rfl
  | cons k ks ih =>
    let hit := Id.run (fetch (plainAsk K q) width noise prev ys k cache)
    obtain ⟨ht, hr⟩ := fetch_ok q width noise prev ys k cache hc
    change hit.1 = modelTable K q ys at ht
    change Id.run (sampleFrom _ _ _ ks
      (ys ++ [inverseCDF (hit.1.getD k []) ((noise.getD k []).headD 0)]) hit.1 hit.2) = _
    rw [ih _ _ _ hr]
    rw [ht]
    rfl

/-- The verified labels coincide pointwise with the sequential fold. -/
theorem run_eq_foldl (q : Model C) (settings : List ℕ) (u : Fin K × Fin draws → ℝ) :
    run K q settings u = (List.range (noiseList u).length).foldl (seqStep K q (noiseList u)) [] :=
  sampleFrom_fold q _ _ _ _ _ _ (by simp [CacheOK])

/-- Folding `seqStep` over the points `s, s + 1, …` is the point process, when the first
random number of point `k` is `w k`. -/
theorem foldl_eq_runProcess (q : Model C) (noise : List (List ℝ)) (w : ℕ → ℝ)
    (hw : ∀ k < K, (noise.getD k []).headD 0 = w k) :
    ∀ (n s : ℕ) (labels : List ℕ) (ω : Fin n → Fin draws → ℝ), labels.length = s → s + n ≤ K →
      (∀ i : Fin n, ω i firstDraw = w (s + i)) →
      (List.range' s n).foldl (seqStep K q noise) labels =
        runProcess id (seqDecide q) seqNext n labels ω
  | 0, _, _, _, _, _, _ => rfl
  | n + 1, s, labels, ω, hlen, hsn, hω => by
    rw [List.range'_succ, List.foldl_cons]
    simp only [runProcess]
    have hstep : seqStep K q noise labels s = seqNext labels (seqDecide q labels (ω 0)) := by
      simp only [seqStep, seqNext, seqDecide, answer, List.map_cons, List.map_nil,
        List.headD_cons, hw s (by omega), hω 0, Fin.val_zero, Nat.add_zero, hlen]
      rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega)]
      rfl
    rw [hstep]
    apply foldl_eq_runProcess q noise w hw n (s + 1)
    · simp [seqNext, hlen]
    · omega
    · intro i
      rw [Fin.tail, hω i.succ]
      simp only [Fin.val_succ]
      congr 1
      omega

/-- The labels of `run` are those of the point process. -/
theorem run_eq (q : Model C) (settings : List ℕ) (u : Fin K × Fin draws → ℝ) :
    run K q settings u = runProcess id (seqDecide q) seqNext K [] (byPoint u) := by
  have hK : (noiseList u).length = K := by simp [noiseList]
  rw [run_eq_foldl, hK, List.range_eq_range']
  refine foldl_eq_runProcess q (noiseList u) (fun k => if h : k < K then u (⟨k, h⟩, firstDraw) else 0)
    ?_ K 0 [] (byPoint u) rfl (by omega) ?_
  · intro k hk
    simp [noiseList, hk, List.getD_eq_getElem?_getD, draws, firstDraw]
  · intro i
    simp [byPoint]

/-- **The labels have the model's joint distribution.** -/
theorem exact (q : Model C) (hq : q.Valid) (settings : List ℕ) (y : Fin K → Fin C) :
    uniforms K {u | run K q settings u = labelList y} = ENNReal.ofReal (joint q y) := by
  have := isProbabilityMeasure_unif
  have hset : {u | run K q settings u = labelList y} = byPoint ⁻¹'
      {ω | runProcess id (seqDecide q) seqNext K [] ω = labelList y} := by
    ext u
    simp [run_eq]
  rw [hset, measurePreserving_byPoint.measure_preimage
      (measurableSet_runProcess _ _ _ (measurable_seqDecide q) K _ _).nullMeasurableSet,
    runProcess_law id (seqDecide q) seqNext unifPoint (seqLaw q) (fun _ _ => rfl)
      (measurable_seqDecide q) (fun h c => seqDecide_law q hq h c) K [] (labelList y)]
  unfold pathProb
  rw [ite_eq_left ⟨List.nil_prefix, by simp [labelList]⟩, joint,
    ENNReal.ofReal_prod_of_nonneg (fun k _ => (hq _ _).1 _), Finset.prod_range]
  refine Finset.prod_congr rfl fun k _ => ?_
  simp [seqLaw, labelList]

/-! ### The calls -/

/-- The model, answering as `answer` says, and counting its calls. -/
abbrev countingAsk (K : ℕ) (q : Model C) : List (List ℕ) → StateM ℕ (List (List (List ℝ))) :=
  fun prefixes => do modify (· + 1); pure (answer K q prefixes)

private theorem sampleFrom_calls (K : ℕ) (q : Model C) (width : ℕ) (noise : Predictions ℝ)
    (ks ys : List ℕ) (prev : Predictions ℝ) (cache : Cache ℝ) (c : ℕ) :
    ((sampleFrom (countingAsk K q) width noise ks ys prev cache).run c).2 ≤ c + ks.length := by
  induction ks generalizing ys prev cache c with
  | nil => exact Nat.le_refl _
  | cons k ks ih =>
    cases hh : cacheHit ys cache with
    | none =>
      simp only [sampleFrom, fetch, hh, List.length_cons]
      exact (ih _ _ _ (c + 1)).trans (by omega)
    | some hit =>
      simp only [sampleFrom, fetch, hh, List.length_cons]
      exact (ih _ _ _ c).trans (by omega)

/-- A cache miss makes one call and a hit makes none. -/
theorem calls_le (K : ℕ) (q : Model C) (settings : List ℕ) (u : Fin K × Fin draws → ℝ) :
    calls K q settings u ≤ K := by
  calc
    _ ≤ 0 + (List.range (noiseList u).length).length :=
      sampleFrom_calls K q _ _ _ [] [] [] 0
    _ = K := by simp [noiseList]

end

theorem proof : Spec := fun _ _ q hq settings =>
  ⟨fun y => exact q hq settings y, fun u => calls_le _ q settings u⟩

end JointSampling
