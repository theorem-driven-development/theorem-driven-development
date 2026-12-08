import demos.adam.Spec
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The coordinate bounds imply the notebook's regret guarantee. -/

/-! Coordinate-wise regret for projected updates with a monotone metric and momentum. -/

section

namespace Adam

open Finset

lemma clamp_mem {D y : ℝ} (hD : 0 ≤ D) : clamp D y ∈ Set.Icc (-D) D :=
  ⟨le_max_left .., max_le (by linarith) (min_le_left ..)⟩

lemma clamp_dist {D y u : ℝ} (hu : u ∈ Set.Icc (-D) D) :
    |clamp D y - u| ≤ |y - u| := by
  rcases hu with ⟨hul, huur⟩
  unfold clamp
  rcases le_total y D with hy | hy
  · rw [min_eq_right hy]
    rcases le_total (-D) y with h | h
    · rw [max_eq_right h]
    · rw [max_eq_left h, abs_of_nonpos (sub_nonpos.mpr hul),
        abs_of_nonpos (sub_nonpos.mpr (h.trans hul))]
      linarith
  · rw [min_eq_left hy, max_eq_right (hul.trans huur),
      abs_of_nonneg (sub_nonneg.mpr huur),
      abs_of_nonneg (sub_nonneg.mpr (huur.trans hy))]
    linarith

lemma sqrt_increment (k : ℕ) :
    1 / Real.sqrt (k + 1 : ℕ) ≤ 2 * (Real.sqrt (k + 1 : ℕ) - Real.sqrt k) := by
  have hp : 0 < Real.sqrt (k + 1 : ℕ) := Real.sqrt_pos.2 (by positivity)
  have h₁ := Real.sq_sqrt (show 0 ≤ (↑(k + 1) : ℝ) by positivity)
  have h₂ := Real.sq_sqrt (show 0 ≤ (k : ℝ) by positivity)
  rw [div_le_iff₀ hp]
  rw [show (↑(k + 1) : ℝ) = (k : ℝ) + 1 by push_cast; rfl] at h₁ ⊢
  nlinarith [sq_nonneg (Real.sqrt (k + 1 : ℕ) - Real.sqrt (k : ℝ))]

lemma abs_mul_bound {x y X Y : ℝ} (hx : |x| ≤ X) (hy : |y| ≤ Y) :
    |x * y| ≤ X * Y := by
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg _).trans hx)

lemma scalar_step {D u x y a m G : ℝ} (hu : u ∈ Set.Icc (-D) D)
    (hx : x ∈ Set.Icc (-D) D) (ha : 0 < a) (hm : |m| ≤ G)
    (hy : y = clamp D (x - m / a)) :
    m * (x-u) ≤ a / 2 * ((x-u)^2 - (y-u)^2) + G^2 / (2*a) ∧
      |x-y| ≤ G / a := by
  have hd := clamp_dist (y := x - m / a) hu
  rw [← hy] at hd
  have hs := mul_le_mul hd hd (abs_nonneg _) ((abs_nonneg _).trans hd)
  simp only [← pow_two, sq_abs] at hs
  have hms := mul_le_mul hm hm (abs_nonneg _) ((abs_nonneg _).trans hm)
  simp only [← pow_two, sq_abs] at hms
  constructor
  · have hh : a * (y-u)^2 ≤ a * (x-u)^2 - 2 * m * (x-u) + m^2/a := by
      calc
        _ ≤ a * (x - m / a - u)^2 := mul_le_mul_of_nonneg_left hs ha.le
        _ = _ := by field_simp; ring
    have hh' := div_le_div_of_nonneg_right hms ha.le
    rw [show G^2 / (2*a) = (G^2 / a) / 2 by ring]
    linarith
  · have hd' := clamp_dist (y := x - m / a) hx
    rw [← hy, show x - m/a - x = -(m/a) by ring, abs_neg, abs_div,
      abs_of_pos ha] at hd'
    rw [abs_sub_comm]
    exact hd'.trans (div_le_div_of_nonneg_right hm ha.le)

/-- Summation by parts for momentum, with distance measured in the changing metric. -/
lemma scalar_regret
    {D G A B Q u : ℝ} {x m a q g : ℕ → ℝ}
    (hD : 0 ≤ D) (hG : 0 ≤ G) (hB : 0 < B)
    (hu : u ∈ Set.Icc (-D) D)
    (hx : ∀ k, x k ∈ Set.Icc (-D) D)
    (hm : ∀ k, |m k| ≤ G)
    (ha : ∀ k, 0 ≤ a k ∧ a k ≤ a (k+1) ∧ a k ≤ A * Real.sqrt k)
    (ha' : ∀ k, B * Real.sqrt (k+1 : ℕ) ≤ a (k+1))
    (hq : ∀ k, 0 ≤ q k ∧ q (k+1) ≤ q k ∧ q k ≤ Q)
    (hm₀ : m 0 = 0) (hq₀ : q 0 = Q)
    (hg : ∀ k, g k = m (k+1) + q k * (m (k+1) - m k))
    (step_eq : ∀ k, x (k+1) = clamp D (x k - m (k+1) / a (k+1)))
    (T : ℕ) :
    (∑ k ∈ range T, g k * (x k - u)) ≤
      (A / 2 * (2*D)^2 + 2 * (G^2 * (1/2 + Q) / B) + 4 * Q * G * D) *
        Real.sqrt T := by
  let z k := x k - u
  let L := 2 * D
  let K := G^2 * (1/2 + Q) / B
  have hQ : 0 ≤ Q := (hq 0).1.trans (hq 0).2.2
  have hK : 0 ≤ K := by dsimp [K]; positivity
  have hz k : |z k| ≤ L := by
    have ⟨hl, hr⟩ := hx k
    have ⟨ul, ur⟩ := hu
    exact abs_le.mpr ⟨by dsimp [z, L]; linarith, by dsimp [z, L]; linarith⟩
  have hzsq k : (z k)^2 ≤ L^2 := by
    simpa only [← pow_two, sq_abs] using mul_le_mul (hz k) (hz k)
      (abs_nonneg _) ((abs_nonneg _).trans (hz k))
  have hmz k : |m k * z k| ≤ G * L := abs_mul_bound (hm k) (hz k)
  -- The potential absorbs the changes in both the metric and the momentum ratio.
  have energy (n : ℕ) :
      (∑ k ∈ range n, g k * z k) ≤
        a n / 2 * (L^2 - z n ^ 2) + q n * (m n * z n) +
          (Q - q n) * (G * L) + 2*K * Real.sqrt n := by
    induction n with
    | zero =>
        simp [hm₀, hq₀]
        exact mul_nonneg (by linarith [(ha 0).1]) (sub_nonneg.mpr (hzsq 0))
    | succ k ih =>
        have hr : 0 < Real.sqrt (k+1 : ℕ) := Real.sqrt_pos.2 (by positivity)
        have hap : 0 < a (k+1) := (mul_pos hB hr).trans_le (ha' k)
        obtain ⟨descent, move⟩ := scalar_step hu (hx k) hap (hm (k+1)) (step_eq k)
        change m (k+1) * z k ≤ _ at descent
        have descent' : m (k+1) * z k ≤
            a (k+1) / 2 * (z k ^ 2 - z (k+1) ^ 2) + G^2 / (2*a (k+1)) :=
          descent
        have move' : |z k - z (k+1)| ≤ G / a (k+1) := by
          dsimp [z]
          rwa [sub_sub_sub_cancel_right]
        have cross := (le_abs_self _).trans (abs_mul_bound (hm (k+1)) move')
        have cross' := mul_le_mul_of_nonneg_left cross (hq k).1
        have variation := mul_le_mul_of_nonneg_left
          ((le_abs_self _).trans (hmz (k+1))) (sub_nonneg.mpr (hq k).2.1)
        have metric := mul_le_mul_of_nonneg_right
          (show a k / 2 ≤ a (k+1) / 2 by linarith [(ha k).2.1])
          (sub_nonneg.mpr (hzsq k))
        have kinetic : G^2 / (2*a (k+1)) + q k * (G * (G / a (k+1))) ≤
            2*K * (Real.sqrt (k+1 : ℕ) - Real.sqrt k) := by
          calc
            _ = (G^2 * (1/2 + q k)) / a (k+1) := by ring
            _ ≤ (G^2 * (1/2 + Q)) / a (k+1) :=
              div_le_div_of_nonneg_right
                (mul_le_mul_of_nonneg_left (by linarith [(hq k).2.2]) (sq_nonneg _)) hap.le
            _ ≤ (G^2 * (1/2 + Q)) / (B * Real.sqrt (k+1 : ℕ)) :=
              div_le_div_of_nonneg_left (by positivity) (mul_pos hB hr) (ha' k)
            _ = K * (1 / Real.sqrt (k+1 : ℕ)) := by dsimp [K]; ring
            _ ≤ _ := by
              simpa only [← mul_assoc, mul_comm K 2] using
                mul_le_mul_of_nonneg_left (sqrt_increment k) hK
        rw [sum_range_succ, hg]
        linarith only [ih, descent', cross', variation, metric, kinetic]
  have finish := energy T
  have metricBound : a T / 2 * (L ^ 2 - z T ^ 2) ≤ A / 2 * L ^ 2 * Real.sqrt T := by
    calc
      _ ≤ a T / 2 * L^2 := mul_le_mul_of_nonneg_left
        (sub_le_self _ (sq_nonneg _)) (by linarith [(ha T).1])
      _ ≤ (A * Real.sqrt T) / 2 * L^2 := by gcongr; exact (ha T).2.2
      _ = _ := by ring
  have momBound := mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hmz T)) (hq T).1
  by_cases ht : T = 0
  · simp [ht]
  · have hs : 1 ≤ Real.sqrt (T : ℝ) := by
      rw [← Real.sqrt_one]
      exact Real.sqrt_le_sqrt (by exact_mod_cast (show 1 ≤ T by omega))
    have htail : Q * (G*L) ≤ 4 * Q * G * D * Real.sqrt T := by
      have hnon : 0 ≤ Q * G * D := by positivity
      dsimp [L]
      nlinarith only [mul_nonneg hnon (sub_nonneg.mpr hs), hnon]
    linarith only [finish, metricBound, momBound, htail]

end Adam

end

/-! Bounds on the moments and identification of each projected AMSGrad step. -/

section

namespace Adam

noncomputable section

open Real

@[simp] lemma vector_get_ofFn {α : Type} {n : ℕ} (f : Fin n → α) (i : Fin n) :
    (Vector.ofFn f).get i = f i := by
  change (Vector.ofFn f)[i.val] = f i
  simp

@[simp] lemma vector_get_replicate {α : Type} {n : ℕ} (v : α) (i : Fin n) :
    (Vector.replicate n v).get i = v := by
  change (Vector.replicate n v)[i.val] = v
  simp

private lemma real_pow (x : ℝ) (n : ℕ) : Bridge.Elementary.pow x n = x ^ n := rfl
private lemma real_sqrt (x : ℝ) : Bridge.Elementary.sqrt x = sqrt x := rfl

variable {d : ℕ} {D G : ℝ} {h : Hyper ℝ}
variable {g : ℕ → (Fin d → ℝ) → Fin d → ℝ} {x₁ : Fin d → ℝ}

def momentumWeight (h : Hyper ℝ) (k : ℕ) : ℝ :=
  h.β₁ * h.decay ^ k

def momentumRatio (h : Hyper ℝ) (k : ℕ) : ℝ :=
  momentumWeight h k / (1 - momentumWeight h k)

def metric (h : Hyper ℝ) (k : ℕ) (vMax : ℝ) : ℝ :=
  sqrt k * (1 - h.β₁ ^ k) * (sqrt vMax + h.ε) / h.α

lemma momentum_weight_bounds (hv : Valid h) (k : ℕ) :
    0 ≤ momentumWeight h k ∧ momentumWeight h k ≤ h.β₁ := by
  obtain ⟨_, hβ₁₀, _, _, hdecay₀, hdecay₁, _⟩ := hv
  unfold momentumWeight
  exact ⟨mul_nonneg hβ₁₀ (pow_nonneg hdecay₀ _),
    mul_le_of_le_one_right hβ₁₀ (pow_le_one₀ hdecay₀ hdecay₁)⟩

lemma ratio_zero : momentumRatio h 0 = h.β₁ / (1 - h.β₁) := by
  simp [momentumRatio, momentumWeight]

lemma ratio_bounds (hv : Valid h) (k : ℕ) :
    0 ≤ momentumRatio h k ∧ momentumRatio h (k+1) ≤ momentumRatio h k ∧
      momentumRatio h k ≤ h.β₁ / (1 - h.β₁) := by
  have bh := momentum_weight_bounds hv k
  have bh' := momentum_weight_bounds hv (k+1)
  obtain ⟨_, hβ₁₀, hβ₁₁, _, hdecay₀, hdecay₁, _⟩ := hv
  have hp : momentumWeight h (k+1) ≤ momentumWeight h k := by
    unfold momentumWeight
    exact mul_le_mul_of_nonneg_left
      (pow_le_pow_of_le_one hdecay₀ hdecay₁ (Nat.le_succ k)) hβ₁₀
  have mono {b c : ℝ} (hb : b ≤ c) (hc : c < 1) :
      b / (1-b) ≤ c / (1-c) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith only [hb]
  exact ⟨div_nonneg bh.1 (by linarith [bh.2, hβ₁₁]),
    mono hp (bh.2.trans_lt hβ₁₁), mono bh.2 hβ₁₁⟩

lemma convex_mix_bounds {a u v lo hi : ℝ}
    (ha : 0 ≤ a) (ha' : a ≤ 1)
    (hu : u ∈ Set.Icc lo hi) (hv : v ∈ Set.Icc lo hi) :
    a*u + (1-a)*v ∈ Set.Icc lo hi := by
  refine ⟨?_, ?_⟩
  · have h₁ := mul_le_mul_of_nonneg_left hu.1 ha
    have h₂ := mul_le_mul_of_nonneg_left hv.1 (sub_nonneg.mpr ha')
    linarith only [h₁, h₂]
  · have h₁ := mul_le_mul_of_nonneg_left hu.2 ha
    have h₂ := mul_le_mul_of_nonneg_left hv.2 (sub_nonneg.mpr ha')
    linarith only [h₁, h₂]

lemma run_time (k : ℕ) : (run D h g x₁ k).1.t = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [run, step, ih]

lemma run_bounds (hv : Valid h) (hD : 0 ≤ D) (hG : 0 ≤ G)
    (hg : ∀ t, ∀ x ∈ box D, ∀ i, |g t x i| ≤ G) (hx₁ : x₁ ∈ box D) (k : ℕ) :
    let r := run D h g x₁ k
    r.2.get ∈ box D ∧ 0 < r.1.fresh ∧
      (∀ i : Fin d, |r.1.m.get i| ≤ G) ∧
      (∀ i : Fin d, r.1.v.get i ∈ Set.Icc 0 (G^2)) ∧
      (∀ i : Fin d, r.1.vMax.get i ∈ Set.Icc 0 (G^2)) := by
  induction k with
  | zero => simpa [run, init, hG, sq_nonneg, show (Vector.ofFn x₁).get = x₁ from
      funext (vector_get_ofFn x₁)] using hx₁
  | succ k ih =>
    obtain ⟨hx, hw, hm, hvs, hvMax⟩ := ih
    have hb := momentum_weight_bounds hv k
    obtain ⟨_, _, hβ₁₁, hβ₂₀, _, _, _⟩ := hv
    let r := run D h g x₁ k
    let p := if r.1.t = 0 then 1 else r.1.fresh / (r.1.fresh + h.β₂)
    have hden : 0 < r.1.fresh + h.β₂ := add_pos_of_pos_of_nonneg hw hβ₂₀
    have hp : 0 < p ∧ p ≤ 1 := by
      dsimp only [p]
      split
      · norm_num
      · exact ⟨div_pos hw hden, (div_le_one hden).2 (le_add_of_nonneg_right hβ₂₀)⟩
    have hv' (i : Fin d) :
        (1-p) * r.1.v.get i + p * (g (k+1) r.2.get i * g (k+1) r.2.get i)
          ∈ Set.Icc 0 (G^2) := by
      have hg' := hg (k+1) r.2.get hx i
      have hsq : g (k+1) r.2.get i * g (k+1) r.2.get i ≤ G^2 := by
        simpa only [← pow_two, sq_abs] using
          mul_le_mul hg' hg' (abs_nonneg _) hG
      simpa only [sub_sub_cancel] using
        convex_mix_bounds (sub_nonneg.mpr hp.2) (sub_le_self _ hp.1.le) (hvs i)
          ⟨mul_self_nonneg _, hsq⟩
    refine ⟨?_, hp.1, ?_, ?_, ?_⟩
    · intro i
      simp only [run, step, vector_get_ofFn]
      exact clamp_mem hD
    · intro i
      have bound := convex_mix_bounds hb.1 (hb.2.trans hβ₁₁.le)
        (abs_le.mp (hm i) : r.1.m.get i ∈ Set.Icc (-G) G) (abs_le.mp (hg (k+1) r.2.get hx i))
      simpa only [run, step, vector_get_ofFn, run_time, Nat.add_sub_cancel, momentumWeight, real_pow]
        using abs_le.mpr bound
    · intro i
      simpa only [run, step, vector_get_ofFn] using hv' i
    · intro i
      simp only [run, step, vector_get_ofFn]
      exact ⟨(hvMax i).1.trans (le_max_left _ _), max_le (hvMax i).2 (hv' i).2⟩

lemma vMax_mono (k : ℕ) (i : Fin d) :
    (run D h g x₁ k).1.vMax.get i ≤ (run D h g x₁ (k+1)).1.vMax.get i := by
  simp only [run, step, vector_get_ofFn]
  exact le_max_left ..

lemma metric_nonneg (hv : Valid h) (k : ℕ) (v : ℝ) : 0 ≤ metric h k v := by
  obtain ⟨hα, hβ₁₀, hβ₁₁, _, _, _, hε⟩ := hv
  have hc := sub_nonneg.mpr (pow_le_one₀ hβ₁₀ hβ₁₁.le (n := k))
  unfold metric
  exact div_nonneg (mul_nonneg (mul_nonneg (sqrt_nonneg _) hc)
    (add_nonneg (sqrt_nonneg _) hε.le)) hα.le

lemma metric_mono (hv : Valid h) (k : ℕ) {v w : ℝ} (hvw : v ≤ w) :
    metric h k v ≤ metric h (k+1) w := by
  obtain ⟨hα, hβ₁₀, hβ₁₁, _, _, _, hε⟩ := hv
  have hc := sub_nonneg.mpr (pow_le_one₀ hβ₁₀ hβ₁₁.le (n := k))
  have hc' : 1 - h.β₁ ^ k ≤ 1 - h.β₁ ^ (k+1) := sub_le_sub_left
    (pow_le_pow_of_le_one hβ₁₀ hβ₁₁.le (Nat.le_succ k)) 1
  have hs : sqrt (k : ℝ) ≤ sqrt (k+1 : ℕ) := sqrt_le_sqrt (by exact_mod_cast Nat.le_succ k)
  unfold metric
  exact div_le_div_of_nonneg_right
    (mul_le_mul (mul_le_mul hs hc' hc (sqrt_nonneg _))
      (add_le_add_left (sqrt_le_sqrt hvw) _) (add_nonneg (sqrt_nonneg _) hε.le)
      (mul_nonneg (sqrt_nonneg _) (hc.trans hc'))) hα.le

lemma metric_upper (hv : Valid h) (hG : 0 ≤ G) (k : ℕ) {v : ℝ} (hvg : v ≤ G^2) :
    metric h k v ≤ ((G+h.ε)/h.α) * sqrt k := by
  obtain ⟨hα, hβ₁₀, _, _, _, _, hε⟩ := hv
  have hc₁ : 1 - h.β₁ ^ k ≤ 1 := sub_le_self _ (pow_nonneg hβ₁₀ _)
  have hvg' := sqrt_le_sqrt hvg
  rw [sqrt_sq hG] at hvg'
  unfold metric
  calc
    _ ≤ (sqrt k * 1 * (G+h.ε)) / h.α := by
      exact div_le_div_of_nonneg_right
        (mul_le_mul (mul_le_mul_of_nonneg_left hc₁ (sqrt_nonneg _))
          (add_le_add_left hvg' _) (add_nonneg (sqrt_nonneg _) hε.le) (by positivity)) hα.le
    _ = _ := by ring

lemma metric_lower (hv : Valid h) (k : ℕ) (v : ℝ) :
    ((1-h.β₁)*h.ε/h.α) * sqrt (k+1 : ℕ) ≤ metric h (k+1) v := by
  obtain ⟨hα, hβ₁₀, hβ₁₁, _, _, _, hε⟩ := hv
  have hc : 1-h.β₁ ≤ 1-h.β₁^(k+1) := by
    have hb := pow_le_pow_of_le_one hβ₁₀ hβ₁₁.le (show 1 ≤ k+1 by omega)
    simpa using sub_le_sub_left hb (1 : ℝ)
  unfold metric
  calc
    _ = (sqrt (k+1 : ℕ) * (1-h.β₁) * h.ε) / h.α := by ring
    _ ≤ _ := div_le_div_of_nonneg_right
      (mul_le_mul (mul_le_mul_of_nonneg_left hc (sqrt_nonneg _))
        (le_add_of_nonneg_left (sqrt_nonneg _)) hε.le
        (mul_nonneg (sqrt_nonneg _) (sub_nonneg.mpr (pow_le_one₀ hβ₁₀ hβ₁₁.le)))) hα.le

lemma run_momentum (hv : Valid h) (k : ℕ) (i : Fin d) :
    g (k+1) (run D h g x₁ k).2.get i =
      (run D h g x₁ (k+1)).1.m.get i + momentumRatio h k *
        ((run D h g x₁ (k+1)).1.m.get i - (run D h g x₁ k).1.m.get i) := by
  have hb := (momentum_weight_bounds hv k).2.trans_lt hv.2.2.1
  simp only [run, step, vector_get_ofFn, run_time, Nat.add_sub_cancel, real_pow]
  unfold momentumRatio momentumWeight at *
  field_simp [ne_of_gt (sub_pos.mpr hb)]
  ring

lemma run_step (k : ℕ) (i : Fin d) :
    (run D h g x₁ (k+1)).2.get i =
      clamp D ((run D h g x₁ k).2.get i - (run D h g x₁ (k+1)).1.m.get i /
        metric h (k+1) ((run D h g x₁ (k+1)).1.vMax.get i)) := by
  simp only [run, step, vector_get_ofFn, run_time, metric, real_pow, real_sqrt,
    div_div_eq_mul_div]
  rw [mul_comm h.α]

end

end Adam

end

namespace Adam

open Finset

theorem proof : Spec := by
  constructor
  · refine ⟨⟨1, 0, 0, 1, 1⟩, ?_⟩
    norm_num [Valid]
  intro h hv d D G hD hG
  let A := (G+h.ε)/h.α
  let B := (1-h.β₁)*h.ε/h.α
  let Q := h.β₁ / (1-h.β₁)
  let C := A / 2 * (2*D)^2 + 2 * (G^2 * (1/2 + Q) / B) + 4 * Q * G * D
  have hB : 0 < B := by
    obtain ⟨hα, _, hβ, _, _, _, hε⟩ := hv
    exact div_pos (mul_pos (sub_pos.mpr hβ) hε) hα
  refine ⟨(d : ℝ) * C, ?_⟩
  intro f g _ hsub hg x₁ hx₁ T
  let r := run D h g x₁
  have bounds (k : ℕ) := run_bounds hv hD.le hG hg hx₁ k
  have : Nonempty (box (d := d) D) := ⟨⟨x₁, hx₁⟩⟩
  unfold regret
  apply sub_le_comm.mp
  apply le_ciInf
  intro u
  apply sub_le_comm.mp
  rw [← sum_sub_distrib]
  have reindex (F : ℕ → ℝ) :
      (∑ t ∈ Icc 1 T, F t) = ∑ k ∈ range T, F (k+1) := by
    apply sum_bij (fun t _ => t-1)
    · intro t ht
      have ht' := mem_Icc.mp ht
      exact mem_range.mpr (by omega)
    · intro t ht s hs eq
      have ht' := mem_Icc.mp ht
      have hs' := mem_Icc.mp hs
      omega
    · intro k hk
      refine ⟨k+1, mem_Icc.mpr ⟨by omega, ?_⟩, by omega⟩
      have := mem_range.mp hk
      omega
    · intro t ht
      have ht' := mem_Icc.mp ht
      rw [show t - 1 + 1 = t by omega]
  rw [reindex]
  simp only [iterate, Nat.add_sub_cancel]
  calc
    _ ≤ ∑ k ∈ range T, ∑ i, g (k+1) (r k).2.get i * ((r k).2.get i - u.val i) := by
      apply sum_le_sum
      intro k _
      have hstep := hsub (k+1) (r k).2.get (bounds k).1 u.val u.property
      rw [show (∑ i, g (k+1) (r k).2.get i * (u.val i - (r k).2.get i)) =
          -(∑ i, g (k+1) (r k).2.get i * ((r k).2.get i - u.val i)) by
        rw [← sum_neg_distrib]
        apply sum_congr rfl
        intro i _
        ring] at hstep
      linarith only [hstep]
    _ = ∑ i, ∑ k ∈ range T, g (k+1) (r k).2.get i * ((r k).2.get i - u.val i) :=
      sum_comm
    _ ≤ ∑ _i : Fin d, C * Real.sqrt T := by
      apply sum_le_sum
      intro i _
      exact scalar_regret (A := A) (B := B) (Q := Q)
        (m := fun k => (r k).1.m.get i)
        (a := fun k => metric h k ((r k).1.vMax.get i))
        hD.le hG hB (u.property i)
        (fun k => (bounds k).1 i) (fun k => (bounds k).2.2.1 i)
        (fun k => ⟨metric_nonneg hv k _, metric_mono hv k (vMax_mono k i),
          metric_upper hv hG k ((bounds k).2.2.2.2 i).2⟩)
        (fun k => metric_lower hv k _) (ratio_bounds hv)
        (by simp [r, run, init]) ratio_zero (fun k => run_momentum hv k i)
        (fun k => run_step k i) T
    _ = _ := by simp [mul_assoc]

end Adam
