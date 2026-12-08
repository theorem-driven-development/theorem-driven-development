import demos.active_learning.proofs.Consistency
import demos.active_learning.proofs.ExtraTerm
import demos.active_learning.proofs.Impossibility
import demos.active_learning.proofs.MonteCarlo
import demos.active_learning.proofs.Positivity
import demos.active_learning.proofs.Rules

/-!
# The proof

`proof` proves `Spec`, one file for each claim: the model and claim 5 in `Law.lean`;
claims 1 to 4 in `Mixture.lean`, `Decomposition.lean`, `ExtraTerm.lean` and
`Consistency.lean`; claim 6 in `Code.lean` and `Rules.lean` (with `Limit.lean`); claim 7
in `MonteCarlo.lean`; claim 8 in `Positivity.lean`; claim 9 in `Impossibility.lean`
(with `Estimator.lean` and `FwdDiff.lean`). Claims 2 to 4 and 7 to 9 use claim 1.
-/

namespace ActiveLearning

theorem proof : Spec :=
  ⟨fun _ _ p hp θ n => law_moments p hp θ n,
    fun _ _ w p hw hp =>
      ⟨score_normal w p hw hp,
        score_standardised w p hw hp,
        extraTerm_normal w p hw hp,
        fun _ _ P ρ hρ => score_tendsto w p hw hp P ρ hρ⟩,
    standardised_normal,
    fun _ _ _ q w p hq hw hp => code_score q w p hq hw hp,
    exists_rules,
    convergesToNormal_empirical,
    fun _ _ w p hw hp => monteCarlo_unbiased w p hw hp,
    thetaAveraged_zero_hpEpigTrue_pos,
    no_unbiased_estimator⟩

end ActiveLearning
