"""Corpus-wide mechanical relational metrics for the CBA R21c registry (read-only).
Usage: python3 -I corpus_metrics.py <REGISTRY.json> <out.json>
Denominators are stated in the output. No interpretation is performed: every measure is a
syntactic property of the formula AST plus registry-level co-occurrence.

Measures
  relational_class        R / P / S1 / W1 / W0 / O (same definitions as sample_audit.py)
  entity_linkage          claims sharing >=1 constant (and >=1 non-context constant) with another claim
  constant_book_span      books per constant, book := witness['reference'].split()[0]
  surface_name_groups     person/group constants with equal normalised local name, distinct keys
  guarded_rules           forall-chains whose innermost body is an implication
  guard_witness           is each guard atom unifiable with some positively asserted atom of another claim?
  rule_chaining           ordered pairs (r1, r2) of guarded rules, r1 != r2, such that some consequent
                          atom of r1 unifies with some guard atom of r2
"""
import json, sys, collections

reg = json.load(open(sys.argv[1]))
preds = {p['id']: p for p in reg['predicates']}
consts = {c['id']: c for c in reg['constants']}
claims = reg['claims']
N = len(claims)

def walk(f, fn):
    fn(f); op = f['op']
    if op in ('forall', 'exists', 'not'): walk(f['body'], fn)
    elif op in ('and', 'or', 'implies', 'iff'): walk(f['left'], fn); walk(f['right'], fn)

def atoms_of(f):
    out = []; walk(f, lambda g: out.append(g) if g['op'] == 'atom' else None); return out

def consts_of(f):
    out = []
    def g(x):
        if x['op'] == 'atom':
            out.extend(a['const'] for a in x['args'] if isinstance(a, dict))
        elif x['op'] == 'eq':
            out.extend(t['const'] for t in (x['left'], x['right']) if isinstance(t, dict))
    walk(f, g); return out

def books_of(c):
    return {w['reference'].split()[0] for w in c['witnesses']}

pred_claims = collections.defaultdict(set); const_claims = collections.defaultdict(set)
for c in claims:
    for a in atoms_of(c['formula']): pred_claims[a['predicate']].add(c['id'])
    for k in consts_of(c['formula']): const_claims[k].add(c['id'])

# ---------- relational class ----------
def rclass(c):
    f = c['formula']; atoms = atoms_of(f); binders = []; eqs = []
    walk(f, lambda g: binders.append(g) if g['op'] in ('forall', 'exists') else (eqs.append(g) if g['op'] == 'eq' else None))
    occ = collections.Counter()
    for a in atoms:
        for t in a['args']: occ[t if isinstance(t, str) else '#' + t['const']] += 1
    for e in eqs:
        for t in (e['left'], e['right']): occ[t if isinstance(t, str) else '#' + t['const']] += 1
    linked = sum(1 for n in occ.values() if n >= 2)
    if c['depth'] == 'opaque': return 'O_opaque'
    if len(atoms) == 1 and not binders and not eqs:
        a = atoms[0]
        if not a['args']: return 'W0_nullary_structured'
        return 'W1_single_oneuse_atom' if len(pred_claims[a['predicate']]) == 1 else 'S1_single_shared_atom'
    return 'P_unlinked_connectives' if linked == 0 else 'R_linked_relational'

cls = {c['id']: rclass(c) for c in claims}
cls_hist = collections.Counter(cls.values())
cls_by_kind = collections.defaultdict(collections.Counter)
for c in claims: cls_by_kind[c['kind']][cls[c['id']]] += 1

# ---------- entity linkage ----------
link_any = link_nonctx = 0
for c in claims:
    ks = set(consts_of(c['formula']))
    if any(len(const_claims[k]) >= 2 for k in ks): link_any += 1
    if any(len(const_claims[k]) >= 2 and consts[k]['sort'] != 'context' for k in ks): link_nonctx += 1

# ---------- constant book span ----------
const_books = collections.defaultdict(set)
for c in claims:
    b = books_of(c)
    for k in consts_of(c['formula']): const_books[k] |= b
span_hist = collections.Counter(len(v) for v in const_books.values())
multi_book = {k: sorted(v) for k, v in const_books.items() if len(v) > 1}
multi_book_by_sort = collections.Counter(consts[k]['sort'] for k in multi_book)

# ---------- surface-name groups (candidate coreference sets, NOT identities) ----------
nm = collections.defaultdict(list)
for k, c in consts.items():
    if c['sort'] in ('person', 'group') and k in const_claims:
        nm[k.split('.')[-1].lower().replace('_as_reported', '')].append(k)
surface = {n: sorted(v) for n, v in nm.items() if len(v) > 1}

# ---------- guarded rules, guard witnesses, chaining ----------
def conj_atoms(f):
    """atoms reachable from f through 'and' only (used for consequents)"""
    if f['op'] == 'atom': return [f]
    if f['op'] == 'and': return conj_atoms(f['left']) + conj_atoms(f['right'])
    return []

def dnf(f):
    """guard formula -> list of conjunctive alternatives (lists of atoms); None if the guard contains
    not/eq/iff/quantifier/implication (reported separately as 'unanalysed', never as live or dormant)"""
    op = f['op']
    if op == 'atom': return [[f]]
    if op in ('and', 'or'):
        l, r = dnf(f['left']), dnf(f['right'])
        if l is None or r is None: return None
        return [a + b for a in l for b in r] if op == 'and' else l + r
    return None

def positive_atoms(f):
    """atoms asserted positively: reachable from the root through and/exists only"""
    if f['op'] == 'atom': return [f]
    if f['op'] == 'and': return positive_atoms(f['left']) + positive_atoms(f['right'])
    if f['op'] == 'exists': return positive_atoms(f['body'])
    return []

rules = []  # (claim_id, guard_alternatives or None, consequent_atoms)
for c in claims:
    def find(f):
        if f['op'] == 'forall':
            b = f['body']
            while b['op'] == 'forall': b = b['body']
            if b['op'] == 'implies':
                # curried guards: A -> (B -> C) is read as (A and B) -> C; foralls inside are peeled
                alts = dnf(b['left']); k = b['right']
                while k['op'] in ('implies', 'forall'):
                    if k['op'] == 'forall': k = k['body']; continue
                    more = dnf(k['left'])
                    alts = None if (alts is None or more is None) else [a + m for a in alts for m in more]
                    k = k['right']
                rules.append((c['id'], alts, conj_atoms(k)))
            find(b); return
        op = f['op']
        if op in ('exists', 'not'): find(f['body'])
        elif op in ('and', 'or', 'implies', 'iff'): find(f['left']); find(f['right'])
    find(c['formula'])

facts = collections.defaultdict(list)  # pred -> list of (claim_id, args)
for c in claims:
    for a in positive_atoms(c['formula']): facts[a['predicate']].append((c['id'], a['args']))

def unifies(xs, ys):
    """same predicate assumed; constants must agree position-wise, a variable matches anything.
    Variable consistency is ignored (over-approximation), so 'not unifiable' is a sound negative."""
    return all(not (isinstance(x, dict) and isinstance(y, dict) and x['const'] != y['const']) for x, y in zip(xs, ys))

def witnessed(cid, g):
    return any(fc != cid and unifies(g['args'], args) for fc, args in facts[g['predicate']])

n_rules = len(rules)
unanalysed = []; live = []; dormant = []; dormant_pred_level = 0
dormant_guard_preds = collections.Counter()
for cid, alts, cs in rules:
    if alts is None: unanalysed.append(cid); continue
    if any(all(witnessed(cid, g) for g in alt) for alt in alts):
        live.append(cid); continue
    dormant.append(cid)
    if not any(all(any(fc != cid for fc, _ in facts[g['predicate']]) for g in alt) for alt in alts):
        dormant_pred_level += 1
    for alt in alts:
        for g in alt:
            if not witnessed(cid, g): dormant_guard_preds[g['predicate']] += 1

# rule chaining: some consequent atom of r1 unifies with some guard atom of r2 (different claims)
by_guard_pred = collections.defaultdict(list)
for i, (cid, alts, cs) in enumerate(rules):
    for alt in (alts or []):
        for g in alt: by_guard_pred[g['predicate']].append((i, g))
chain_pairs = set()
for i, (cid, alts, cs) in enumerate(rules):
    for a in cs:
        for j, g in by_guard_pred[a['predicate']]:
            if rules[j][0] != cid and unifies(a['args'], g['args']):
                chain_pairs.add((i, j))
rules_feeding = len({i for i, _ in chain_pairs}); rules_fed = len({j for _, j in chain_pairs})
rule_claims = len({r[0] for r in rules})

out = dict(
    denominators=dict(claims=N, constants_declared=len(consts), constants_used=len(const_claims),
                      guarded_rules=n_rules, claims_with_guarded_rule=rule_claims),
    relational_class=dict(sorted(cls_hist.items())),
    relational_class_by_kind={k: dict(v) for k, v in sorted(cls_by_kind.items())},
    entity_linkage=dict(claims_sharing_any_constant=link_any, claims_sharing_non_context_constant=link_nonctx),
    constant_book_span=dict(hist=dict(sorted(span_hist.items())), multi_book_constants=len(multi_book),
                            multi_book_by_sort=dict(multi_book_by_sort),
                            examples=dict(sorted(multi_book.items(), key=lambda kv: -len(kv[1]))[:15])),
    surface_name_groups=dict(groups=len(surface), keys=sum(len(v) for v in surface.values()),
                             groups_detail=dict(sorted(surface.items(), key=lambda kv: (-len(kv[1]), kv[0])))),
    guard_witness=dict(live_rules=len(live), dormant_rules=len(dormant), unanalysed_rules=len(unanalysed),
                       dormant_even_at_predicate_level=dormant_pred_level,
                       dormant_by_unwitnessed_guard_predicate=dict(dormant_guard_preds.most_common(12)),
                       live_rule_claims=live, unanalysed_rule_claims=unanalysed[:40],
                       dormant_rule_claim_examples=dormant[:25],
                       note='live := some guard alternative whose every atom unifies with a positive atom asserted by '
                            'ANOTHER claim (positive := reachable from a claim root through and/exists). Unification '
                            'ignores variable consistency (over-approximation), so dormant is a sound negative.'),
    rule_chaining=dict(ordered_pairs=len(chain_pairs), rules_feeding_another=rules_feeding, rules_fed_by_another=rules_fed,
                       pairs=sorted({(rules[i][0], rules[j][0]) for i, j in chain_pairs})),
)
json.dump(out, open(sys.argv[2], 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ('relational_class_by_kind', 'surface_name_groups')}, indent=1)[:6000])
print('surface groups', out['surface_name_groups']['groups'], 'keys', out['surface_name_groups']['keys'])
