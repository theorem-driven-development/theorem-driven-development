import demos.rotated_mnist.Spec
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.Group.Fin.Basic

/-! The packed weights represent the filters at orientation zero. Rotating the input
rotates every term of the convolution, and an equivariant convolution is determined
by its output at orientation zero. -/

namespace RotatedMNIST
namespace Verification

variable {inOrientations inChannels outChannels : Nat}

abbrev Filters (inOrientations inChannels outChannels : Nat) :=
  Fin outChannels → Fin inChannels → Fin inOrientations → Fin 3 → Fin 3 → ℝ

/-- Add a patch coordinate to a valid-convolution output coordinate. -/
def atOffset {n : Nat} (i : Fin n) (a : Fin 3) : Fin (n + 2) :=
  ⟨i.val + a.val, by omega⟩

noncomputable def slide (W : Filters inOrientations inChannels outChannels) :
    Layer ℝ inOrientations inChannels outChannels :=
  fun _ x d t i j => ∑ c, ∑ o, ∑ a, ∑ b,
    W d c o a b * x c (rotateOrientation t.val o)
      (atOffset i (rotateOffset t.val a b).1) (atOffset j (rotateOffset t.val a b).2)

private theorem fold_eq_sum (n : Nat) (f : Fin n → ℝ) : sum n f = ∑ i, f i := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, sum, Fin.foldl_succ_last]
    exact congrArg (· + f (Fin.last n)) (ih _)

private abbrev groupIdx (d : Fin outChannels) (c : Fin inChannels) (o : Fin inOrientations) :=
  finProdFinEquiv (finProdFinEquiv (d, c), o)

private theorem group_val (d : Fin outChannels) (c : Fin inChannels) (o : Fin inOrientations) :
    (groupIdx d c o).val = (d.val * inChannels + c.val) * inOrientations + o.val := by
  change o.val + inOrientations * (c.val + inChannels * d.val) = _
  ac_rfl

private abbrev flatIdx (d : Fin outChannels) (c : Fin inChannels)
    (o : Fin inOrientations) (a b : Fin 3) :
    Fin (params inOrientations inChannels outChannels) :=
  finProdFinEquiv (groupIdx d c o, finProdFinEquiv (a, b))

def unpack (w : Vector ℝ (params inOrientations inChannels outChannels)) :
    Filters inOrientations inChannels outChannels :=
  fun d c o a b => w[(flatIdx d c o a b).val]

noncomputable def pack (W : Filters inOrientations inChannels outChannels) :
    Vector ℝ (params inOrientations inChannels outChannels) :=
  Vector.ofFn fun k =>
    let (g, ab) := (@finProdFinEquiv (outChannels * inChannels * inOrientations) 9).symm k
    let (dc, o) := (@finProdFinEquiv (outChannels * inChannels) inOrientations).symm g
    let (d, c) := (@finProdFinEquiv outChannels inChannels).symm dc
    let (a, b) := (@finProdFinEquiv 3 3).symm ab
    W d c o a b

theorem unpack_pack (W : Filters inOrientations inChannels outChannels) : unpack (pack W) = W := by
  funext d c o a b
  simp only [unpack, pack, Vector.getElem_ofFn, flatIdx, groupIdx, Fin.eta, Equiv.symm_apply_apply]

theorem forward_eq (w : Vector ℝ (params inOrientations inChannels outChannels)) :
    forward (arrays ℝ) inOrientations inChannels outChannels w.toArray = slide (unpack w) := by
  funext n x d t i j
  unfold forward slide
  simp only [fold_eq_sum]
  apply Finset.sum_congr rfl; intro c _
  apply Finset.sum_congr rfl; intro o _
  have bound := (groupIdx d c o).isLt
  rw [group_val] at bound
  have h : kernelStart inChannels inOrientations d.val c.val o.val + 9 ≤ w.toArray.size := by
    rw [w.size_toArray]
    unfold kernelStart params
    omega
  rw [dite_eq_left h]
  apply Finset.sum_congr rfl; intro a _
  apply Finset.sum_congr rfl; intro b _
  congr 1
  have eqIdx : (flatIdx d c o a b).val = kernelStart inChannels inOrientations d.val c.val o.val
      + 3 * a.val + b.val := by
    change b.val + 3 * a.val + 9 * (groupIdx d c o).val = _
    rw [group_val]
    unfold kernelStart
    omega
  change w.toArray[_] = w.toArray[(flatIdx d c o a b).val]
  simp only [eqIdx]

end Verification

open Verification

variable {inOrientations inChannels outChannels : Nat}

private abbrev Equivariant (f : Layer ℝ inOrientations inChannels outChannels) : Prop :=
  ∀ n x, f n (rotate x) = rotate (f n x)

private theorem spin_image : ∀ (t : Fin 4) (o : Fin 1),
    rotateOrientation t.val o - 1 = rotateOrientation (t - 1 : Fin 4).val o := by decide

private theorem spin_hidden : ∀ (t o : Fin 4),
    rotateOrientation t.val o - 1 = rotateOrientation (t - 1 : Fin 4).val o := by decide

private theorem spin_prev [NeZero inOrientations] (hs : inOrientations = 1 ∨ inOrientations = 4)
    (t : Fin 4) (o : Fin inOrientations) :
    rotateOrientation t.val o - 1 = rotateOrientation (t - 1 : Fin 4).val o := by
  revert t o
  rcases hs with rfl | rfl
  · exact spin_image
  · exact spin_hidden

private theorem offsets_prev : ∀ (t : Fin 4) (a b : Fin 3),
    ((rotateOffset t.val a b).2, (rotateOffset t.val a b).1.rev) =
      rotateOffset (t - 1 : Fin 4).val a b := by decide

private theorem reverse_patch {n : Nat} (i : Fin n) (a : Fin 3) :
    (atOffset i a).rev = atOffset i.rev a.rev := by
  apply Fin.ext
  simp only [atOffset, Fin.rev]
  omega

private theorem slide_equivariant [NeZero inOrientations] (hs : inOrientations = 1 ∨ inOrientations = 4)
    (W : Filters inOrientations inChannels outChannels) : Equivariant (slide W) := by
  intro n x
  funext d t i j
  simp only [rotate, slide]
  apply Finset.sum_congr rfl; intro c _
  apply Finset.sum_congr rfl; intro o _
  apply Finset.sum_congr rfl; intro a _
  apply Finset.sum_congr rfl; intro b _
  rw [spin_prev hs, reverse_patch, ← offsets_prev t a b]

/-- Every input is the rotation of another input. -/
private theorem rotate_surjective [NeZero inOrientations] {n : Nat}
    (x : Maps ℝ inChannels inOrientations n) :
    ∃ y, rotate y = x := by
  refine ⟨fun c o i j => x c (o + 1) j.rev i, ?_⟩
  funext c o i j
  simp [rotate]

private theorem determined_by_zero [NeZero inOrientations]
    {f g : Layer ℝ inOrientations inChannels outChannels}
    (hf : Equivariant f) (hg : Equivariant g)
    (h0 : ∀ n x d i j, f n x d 0 i j = g n x d 0 i j) : f = g := by
  let Agree (t : Fin 4) := ∀ n x d i j, f n x d t i j = g n x d t i j
  have step (t : Fin 4) (prev : Agree (t - 1)) : Agree t := by
    intro n x d i j
    obtain ⟨y, rfl⟩ := rotate_surjective x
    rw [hf n y, hg n y]
    exact prev n y d j i.rev
  have h1 : Agree 1 := step 1 h0
  have h2 : Agree 2 := step 2 h1
  have h3 : Agree 3 := step 3 h2
  funext n x d t i j
  fin_cases t
  · exact h0 n x d i j
  · exact h1 n x d i j
  · exact h2 n x d i j
  · exact h3 n x d i j

-- The two requirements for a fixed number of input orientations and channels.
private def LayerSpec (inOrientations inChannels outChannels : ℕ) : Prop :=
  let layer (w : Vector ℝ (params inOrientations inChannels outChannels)) :=
    forward (arrays ℝ) inOrientations inChannels outChannels w.toArray
  (∀ w, Equivariant (layer w)) ∧
  (∀ K, Equivariant (conv K) → ∃ w, layer w = conv K)

private theorem layer_spec [NeZero inOrientations] (hs : inOrientations = 1 ∨ inOrientations = 4) :
    LayerSpec inOrientations inChannels outChannels := by
  constructor
  · intro w
    change Equivariant (forward (arrays ℝ) inOrientations inChannels outChannels w.toArray)
    rw [forward_eq w]
    exact slide_equivariant hs _
  · intro K hK
    let W : Filters inOrientations inChannels outChannels := fun d => K d 0
    refine ⟨pack W, ?_⟩
    change forward (arrays ℝ) inOrientations inChannels outChannels (pack W).toArray = conv K
    rw [forward_eq (pack W), unpack_pack]
    apply determined_by_zero (slide_equivariant hs W) hK
    intro n x d i j
    have spin_zero (o : Fin inOrientations) : rotateOrientation 0 o = o := by
      apply Fin.ext
      simp [Nat.mod_eq_of_lt o.isLt]
    simp [W, slide, conv, rotateOffset, spin_zero, atOffset]

theorem proof : Spec := by
  intro inOrientations hs inChannels outChannels
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl
  · exact layer_spec (Or.inl rfl)
  · exact layer_spec (Or.inr rfl)

end RotatedMNIST
