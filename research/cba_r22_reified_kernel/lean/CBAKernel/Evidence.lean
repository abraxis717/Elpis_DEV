import CBAKernel.Syntax
import EvidencePair

/-!
# Four-valued evidence for an exact fragment, connected to the classical semantics

`ev` evaluates the *ground, quantifier-free, implication-free, equality-free* fragment of
the reified syntax in the historical Belnap/FDE algebra `CHAD.E` (unchanged). Outside the
fragment it returns `none` — implication is deliberately not given an FDE meaning, because
material implication in FDE does not support modus ponens (see `fde_material_mp_fails`).

* `ev_classical`: for a classical evidence valuation (every atom `t` or `f`), designation
  coincides with the classical `denote` in the induced term model — the exact bridge
  between evidence evaluation and the Prop semantics, for this fragment only;
* `fde_nonexplosion`, `unknown_not_false`: contradiction does not explode and lack of
  evidence is not refutation;
* `Store`: provenance-bearing evidence records; duplicates are idempotent, other atoms are
  isolated, and the evidence value does not determine the number of independent sources;
  attestation and endorsement live in separate channels.
-/

namespace CBA.Kernel
open CBA.Framework

/-- A ground atom: predicate key and the constant keys of its arguments. -/
structure GAtom where
  pred : PredicateKey
  args : List ConstantKey
  deriving DecidableEq

def Args.ground? {Γ : Ctx} : {ss : List SortTag} → Args Γ ss → Option (List ConstantKey)
  | _, .nil => some []
  | _, .cons (.const k) ts => (Args.ground? ts).map (k :: ·)
  | _, .cons (.var _) _ => none

/-- FDE evaluation of the delimited fragment (`none` outside it). -/
def ev (V : GAtom → CHAD.E) : {Γ : Ctx} → Formula Γ → Option CHAD.E
  | _, .atom p as => (as.ground?).map (fun ks => V ⟨p, ks⟩)
  | _, .not φ => (ev V φ).map CHAD.neg
  | _, .and φ ψ =>
    match ev V φ, ev V ψ with
    | some x, some y => some (CHAD.conj x y)
    | _, _ => none
  | _, .or φ ψ =>
    match ev V φ, ev V ψ with
    | some x, some y => some (CHAD.disj x y)
    | _, _ => none
  | _, .eq _ _ => none
  | _, .imp _ _ => none
  | _, .iff _ _ => none
  | _, .all _ _ _ => none
  | _, .ex _ _ _ => none

/-! ## Classical collapse: the exact bridge to `denote` -/

/-- Term-model carrier: the constant keys of each sort (mentions as referents). -/
def TermD : Domain := fun s => { k : ConstantKey // k.sort = s }

def curryRel (f : List ConstantKey → Prop) : (ss : List SortTag) → Rel TermD ss
  | [] => f []
  | _ :: ss => fun x => curryRel (fun ks => f (x.1 :: ks)) ss

/-- The interpretation induced by an evidence valuation: an atom holds iff it is `t`. -/
def termI (V : GAtom → CHAD.E) : Interpretation TermD :=
  ⟨fun p => curryRel (fun ks => V ⟨p, ks⟩ = .t) p.sorts, fun k => ⟨k, rfl⟩⟩

theorem apply_curryRel {Γ : Ctx} (ρ : Env TermD Γ) (V : GAtom → CHAD.E) :
    ∀ {ss : List SortTag} (as : Args Γ ss) (ks : List ConstantKey) (f : List ConstantKey → Prop),
      as.ground? = some ks → (as.apply (termI V) ρ (curryRel f ss) ↔ f ks)
  | [], .nil, ks, f, h => by
    simp only [Args.ground?, Option.some.injEq] at h
    subst h; exact Iff.rfl
  | _ :: _, .cons (.const k) ts, ks, f, h => by
    simp only [Args.ground?] at h
    cases hts : Args.ground? ts with
    | none => rw [hts] at h; cases h
    | some ks' =>
      rw [hts] at h
      have hk : k :: ks' = ks := Option.some.inj h
      subst hk
      exact apply_curryRel ρ V ts ks' (fun l => f (k :: l)) hts
  | _ :: _, .cons (.var _) _, _, _, h => by simp [Args.ground?] at h

def Classical (V : GAtom → CHAD.E) : Prop := ∀ g, V g = .t ∨ V g = .f

/-- **Classical collapse.** For a classical evidence valuation and every formula of the
fragment, the evidence value is classical and designated exactly when the formula holds in
the induced interpretation (any environment, since the fragment is ground). -/
theorem ev_classical (V : GAtom → CHAD.E) (hV : Classical V) :
    ∀ {Γ : Ctx} (φ : Formula Γ) (ρ : Env TermD Γ) (e : CHAD.E), ev V φ = some e →
      (e = .t ∨ e = .f) ∧ (CHAD.designated e = true ↔ denote (termI V) φ ρ)
  | _, .atom p as, ρ, e, h => by
    simp only [ev] at h
    cases hg : as.ground? with
    | none => rw [hg] at h; cases h
    | some ks =>
      rw [hg] at h
      have he : V ⟨p, ks⟩ = e := Option.some.inj h
      subst he
      refine ⟨hV _, ?_⟩
      show CHAD.designated (V ⟨p, ks⟩) = true ↔
        as.apply (termI V) ρ (curryRel (fun ks => V ⟨p, ks⟩ = .t) p.sorts)
      rw [apply_curryRel ρ V as ks _ hg]
      rcases hV ⟨p, ks⟩ with h1 | h1 <;> rw [h1] <;> decide
  | _, .not φ, ρ, e, h => by
    simp only [ev] at h
    cases h1 : ev V φ with
    | none => rw [h1] at h; cases h
    | some x =>
      rw [h1] at h
      have he : CHAD.neg x = e := Option.some.inj h
      subst he
      have ih := ev_classical V hV φ ρ x h1
      simp only [denote]
      rw [← ih.2]
      rcases ih.1 with hx | hx <;> subst hx <;> decide
  | _, .and φ ψ, ρ, e, h => by
    simp only [ev] at h
    cases h1 : ev V φ with
    | none => rw [h1] at h; cases h
    | some x =>
      cases h2 : ev V ψ with
      | none => rw [h1, h2] at h; cases h
      | some y =>
        rw [h1, h2] at h
        have he : CHAD.conj x y = e := Option.some.inj h
        subst he
        have ihx := ev_classical V hV φ ρ x h1
        have ihy := ev_classical V hV ψ ρ y h2
        simp only [denote]
        rw [← ihx.2, ← ihy.2]
        rcases ihx.1 with hx | hx <;> rcases ihy.1 with hy | hy <;> subst hx <;> subst hy <;> decide
  | _, .or φ ψ, ρ, e, h => by
    simp only [ev] at h
    cases h1 : ev V φ with
    | none => rw [h1] at h; cases h
    | some x =>
      cases h2 : ev V ψ with
      | none => rw [h1, h2] at h; cases h
      | some y =>
        rw [h1, h2] at h
        have he : CHAD.disj x y = e := Option.some.inj h
        subst he
        have ihx := ev_classical V hV φ ρ x h1
        have ihy := ev_classical V hV ψ ρ y h2
        simp only [denote]
        rw [← ihx.2, ← ihy.2]
        rcases ihx.1 with hx | hx <;> rcases ihy.1 with hy | hy <;> subst hx <;> subst hy <;> decide
  | _, .eq _ _, _, _, h => by simp [ev] at h
  | _, .imp _ _, _, _, h => by simp [ev] at h
  | _, .iff _ _, _, _, h => by simp [ev] at h
  | _, .all _ _ _, _, _, h => by simp [ev] at h
  | _, .ex _ _ _, _, _, h => by simp [ev] at h

/-! ## Paraconsistency and ignorance, on reified ground atoms -/

/-- Valuation that is conflicting (`b`) on the predicate key `p` and refuted elsewhere. -/
def conflictOn (p : PredicateKey) : GAtom → CHAD.E := fun g => if g.pred = p then .b else .f

/-- **Non-explosion.** A designated contradiction `A ∧ ¬A` does not designate an unrelated `B`. -/
theorem fde_nonexplosion (p q : PredicateKey) (hpq : q ≠ p) (as : Args [] p.sorts) (bs : Args [] q.sorts)
    (ks ls : List ConstantKey) (ha : as.ground? = some ks) (hb : bs.ground? = some ls) :
    ev (conflictOn p) (.and (.atom p as) (.not (.atom p as))) = some .b ∧
    ev (conflictOn p) (.atom q bs) = some .f := by
  constructor
  · simp [ev, ha, conflictOn, CHAD.neg, CHAD.conj, CHAD.mkE, CHAD.pos, CHAD.refut]
  · simp [ev, hb, conflictOn, hpq]

/-- **Unknown is not false.** With no evidence at all, neither `A` nor `¬A` is designated. -/
theorem unknown_not_false (p : PredicateKey) (as : Args [] p.sorts) (ks : List ConstantKey)
    (ha : as.ground? = some ks) :
    ev (fun _ => .u) (.atom p as) = some .u ∧ ev (fun _ => .u) (.not (.atom p as)) = some .u ∧
    CHAD.designated .u = false := by
  refine ⟨?_, ?_, rfl⟩ <;> simp [ev, ha, CHAD.neg, CHAD.mkE, CHAD.pos, CHAD.refut]

/-- Why the fragment has no FDE implication: material `¬a ∨ b` is designated when `a = b`
(conflict) and `b = f`, yet the consequent is not designated (modus ponens fails). -/
theorem fde_material_mp_fails :
    CHAD.designated (CHAD.disj (CHAD.neg .b) .f) = true ∧ CHAD.designated .b = true ∧
    CHAD.designated .f = false := by decide

/-! ## Provenance-bearing evidence records -/

inductive Channel where
  | attestation   -- a source text states the content (witness-backed)
  | endorsement   -- a named reviewer endorses a candidate interpretation
  deriving DecidableEq

structure Record where
  source : String
  channel : Channel
  atom : GAtom
  supports : Bool    -- true: positive evidence; false: negative evidence (not object negation)
  deriving DecidableEq

def polarity (r : Record) : CHAD.E := if r.supports then .t else .f

/-- Evidence value of an atom in one channel: information-join of its records (from `u`). -/
def Store.value (c : Channel) (g : GAtom) : List Record → CHAD.E
  | [] => .u
  | r :: rs => if r.channel = c ∧ r.atom = g then CHAD.joinI (polarity r) (Store.value c g rs)
               else Store.value c g rs

theorem joinI_idem_left (x y : CHAD.E) : CHAD.joinI x (CHAD.joinI x y) = CHAD.joinI x y := by
  cases x <;> cases y <;> rfl

/-- **Duplicates add no information.** -/
theorem value_duplicate (c : Channel) (g : GAtom) (r : Record) (rs : List Record) :
    Store.value c g (r :: r :: rs) = Store.value c g (r :: rs) := by
  simp only [Store.value]
  split <;> simp_all [joinI_idem_left]

/-- **Isolation.** Records about other atoms or other channels never change a value. -/
theorem value_isolated (c : Channel) (g : GAtom) (r : Record) (rs : List Record)
    (h : ¬ (r.channel = c ∧ r.atom = g)) : Store.value c g (r :: rs) = Store.value c g rs := by
  simp [Store.value, h]

/-- **Attestation is not endorsement.** Adding any attestation record leaves every
endorsement value unchanged. -/
theorem attestation_not_endorsement (g : GAtom) (r : Record) (rs : List Record)
    (h : r.channel = .attestation) :
    Store.value .endorsement g (r :: rs) = Store.value .endorsement g rs :=
  value_isolated _ _ _ _ (fun hc => by rw [h] at hc; cases hc.1)

def memS (x : String) : List String → Bool
  | [] => false
  | y :: ys => if y = x then true else memS x ys

/-- Distinct source identifiers (a provenance count, independent of the evidence value). -/
def dedup : List String → List String
  | [] => []
  | x :: xs => if memS x xs then dedup xs else x :: dedup xs

theorem value_cons_hit (c : Channel) (g : GAtom) (r : Record) (rs : List Record)
    (h : r.channel = c ∧ r.atom = g) :
    Store.value c g (r :: rs) = CHAD.joinI (polarity r) (Store.value c g rs) := by
  simp only [Store.value]
  exact ite_eq_left h

/-- **Duplicate ≠ independent.** Equal evidence values can come from one source or from two
independent sources: independence must be tracked by provenance, not by the value. -/
theorem value_not_independence (g : GAtom) :
    let r₁ : Record := ⟨"witness:A", .attestation, g, true⟩
    let r₂ : Record := ⟨"witness:B", .attestation, g, true⟩
    Store.value .attestation g [r₁, r₁] = Store.value .attestation g [r₁, r₂] ∧
    (dedup ([r₁, r₁].map Record.source)).length ≠ (dedup ([r₁, r₂].map Record.source)).length := by
  intro r₁ r₂
  refine ⟨?_, ?_⟩
  · rw [value_cons_hit _ _ r₁ _ ⟨rfl, rfl⟩, value_cons_hit _ _ r₁ _ ⟨rfl, rfl⟩,
        value_cons_hit _ _ r₁ _ ⟨rfl, rfl⟩, value_cons_hit _ _ r₂ _ ⟨rfl, rfl⟩]
    rfl
  · show (dedup ["witness:A", "witness:A"]).length ≠ (dedup ["witness:A", "witness:B"]).length
    decide

end CBA.Kernel
