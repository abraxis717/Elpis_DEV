import json, sys, collections, re
reg = json.load(open(sys.argv[1]))
preds = {p['id']: p for p in reg['predicates']}
consts = {c['id']: c for c in reg['constants']}
claims = reg['claims']
def walk(f, env, acc, depth=0):
    op = f['op']; acc['ops'][op] += 1; acc['maxdepth'] = max(acc['maxdepth'], depth)
    if op == 'atom':
        acc['atoms'].append(f)
        for t in f['args']:
            if isinstance(t, str): acc['varargs'] += 1; acc['varuse'][t] += 1
            else: acc['constargs'] += 1; acc['consts'].add(t['const'])
    elif op in ('forall','exists'):
        acc['binders'].append((f['var'], f['sort'], op)); walk(f['body'], env+[f['var']], acc, depth+1)
    elif op == 'not': walk(f['body'], env, acc, depth+1)
    elif op == 'eq':
        acc['eqs'].append(f)
        for t in (f['left'], f['right']):
            if isinstance(t,str): acc['varuse'][t] += 1
            else: acc['consts'].add(t['const'])
    else:
        walk(f['left'], env, acc, depth+1); walk(f['right'], env, acc, depth+1)
def analyze(c):
    acc = dict(ops=collections.Counter(), maxdepth=0, atoms=[], varargs=0, constargs=0, consts=set(), binders=[], eqs=[], varuse=collections.Counter())
    walk(c['formula'], [], acc)
    acc['preds'] = sorted({a['predicate'] for a in acc['atoms']})
    return acc
pred_use = collections.Counter(); pred_claims = collections.defaultdict(set); const_use = collections.Counter()
opmix = collections.Counter(); shapes = collections.Counter(); depthdist = collections.Counter()
single_ground_atom = 0; single_atom = 0; with_binder = 0; with_eq = 0; with_implies = 0; with_not = 0
by_kind = collections.Counter(); by_depth = collections.Counter(); kind_role = collections.Counter()
nullary_atoms = 0; claims_with_context_arg = 0; total_atoms = 0
var_coref = 0  # claims where some bound var used in >=2 atom/eq positions
per_claim = {}
for c in claims:
    a = analyze(c); per_claim[c['id']] = a
    by_kind[c['kind']] += 1; by_depth[c['depth']] += 1
    for p in a['preds']: pred_claims[p].add(c['id'])
    for at in a['atoms']: pred_use[at['predicate']] += 1; total_atoms += 1; nullary_atoms += (len(at['args'])==0)
    for k in a['consts']: const_use[k] += 1
    opmix.update(a['ops']); depthdist[a['maxdepth']] += 1
    if a['ops']['atom']==1 and sum(a['ops'].values())==1:
        single_atom += 1
        if a['varargs']==0: single_ground_atom += 1
    if a['binders']: with_binder += 1
    if a['eqs']: with_eq += 1
    if a['ops']['implies'] or a['ops']['iff']: with_implies += 1
    if a['ops']['not']: with_not += 1
    if any(n>=2 for n in a['varuse'].values()): var_coref += 1
    if any('context' in preds[p]['sorts'] for p in a['preds']): claims_with_context_arg += 1
    for p in a['preds']: kind_role[(c['kind'], preds[p]['semantic_role'])] += 1
used_preds = set(pred_claims)
one_use = [p for p in used_preds if len(pred_claims[p])==1]
unused_preds = set(preds) - used_preds
out = dict(
  claims=len(claims), predicates=len(preds), constants=len(consts),
  used_predicates=len(used_preds), unused_predicates=len(unused_preds),
  one_claim_predicates=len(one_use), one_claim_predicate_fraction=round(len(one_use)/len(used_preds),4),
  predicate_claim_count_hist=dict(sorted(collections.Counter(min(len(v),10) for v in pred_claims.values()).items())),
  used_constants=len(const_use), one_claim_constants=sum(1 for v in const_use.values() if v==1),
  total_atoms=total_atoms, nullary_atoms=nullary_atoms,
  op_mix=dict(opmix), max_depth_hist=dict(sorted(depthdist.items())),
  single_atom_claims=single_atom, single_ground_atom_claims=single_ground_atom,
  claims_with_binder=with_binder, claims_with_eq=with_eq, claims_with_implies_or_iff=with_implies, claims_with_not=with_not,
  claims_with_bound_var_reuse=var_coref, claims_with_context_sorted_predicate=claims_with_context_arg,
  by_kind=dict(by_kind.most_common()), by_depth=dict(by_depth),
  pred_roles=dict(collections.Counter(p['semantic_role'] for p in preds.values()).most_common()),
  pred_arity_hist=dict(sorted(collections.Counter(len(p['sorts']) for p in preds.values()).items())),
  pred_sort_freq=dict(collections.Counter(s for p in preds.values() for s in p['sorts']).most_common()),
  const_sort_freq=dict(collections.Counter(c['sort'] for c in consts.values()).most_common()),
  top_predicates=[(p, len(pred_claims[p])) for p in sorted(pred_claims, key=lambda p:-len(pred_claims[p]))[:25]],
  kind_role_top=[(f'{k}/{r}', n) for (k,r),n in kind_role.most_common(40)],
)
json.dump(out, open(sys.argv[2],'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])
