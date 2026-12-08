import demos.active_learning.proofs.Mixture

/-!
# Proof: with noise that converges to normal noise, the score converges (claim 4)

At `point θ z`, `mixturePMI` is continuous and grows at most quadratically, so the
hypothesis applies to each of the score's finitely many integrals.
-/

namespace ActiveLearning

open MeasureTheory Filter
open scoped Topology

/-- **Claim 4.** With noise that converges to normal noise, the score converges, almost surely. -/
theorem score_tendsto {K N : ℕ} (w : Fin K → ℝ) (p : Predictive K N) (hw : Posterior w)
    (hp : p.Valid) {Ω : Type} [MeasurableSpace Ω] (P : Measure Ω)
    (ρ : ℕ → Ω → Measure (ℝ × ℝ)) (hρ : ConvergesToNormal P ρ) :
    ∀ᵐ ω ∂P, Tendsto (fun r => score (ρ r ω) w p) atTop (𝓝 (hpEpigTrue w p)) := by
  have h : ∀ᵐ ω ∂P, ∀ θ n,
      Tendsto (fun r => ∫ z, mixturePMI w p n (point p θ n z) ∂(ρ r ω)) atTop
        (𝓝 (∫ z, mixturePMI w p n (point p θ n z) ∂normal)) :=
    eventually_all.2 fun θ => eventually_all.2 fun n =>
      hρ _ ((continuous_mixturePMI hw hp n).comp (continuous_point p θ n))
        ((quad_mixturePMI hw hp n).comp_point p θ n)
  filter_upwards [h] with ω hω
  rw [← (score_normal w p hw hp).2]
  exact (tendsto_finsetSum _ fun n _ => tendsto_finsetSum _ fun θ _ =>
    (hω θ n).const_mul (w θ)).div_const _

end ActiveLearning
