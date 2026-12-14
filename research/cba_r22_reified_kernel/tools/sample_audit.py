"""Bounded, reproducible sample audit of the CBA R21c registry.
Usage: python3 -I sample_audit.py <archive_root> <out_dir>
Selection: every claim having >=1 witness inside the declared reference windows (SAMPLE_WINDOWS),
plus all claims with kind 'genealogy' (genealogy control) and the OBA/JON books in full.
No interpretation is performed; all measures are mechanical over the formula AST and registry.
Outputs: <out_dir>/SAMPLE_AUDIT.json (aggregate, one row per claim, verse texts) and
<out_dir>/SAMPLE_AUDIT_SUMMARY.json (aggregate plus compact rows, no verse texts)."""
import json, sys, os, re, hashlib, collections, glob
root, out = sys.argv[1], sys.argv[2]
W = os.path.join(root, 'workspaces')
reg = json.load(open(os.path.join(W, 'r21c/REGISTRY.json')))
preds = {p['id']: p for p in reg['predicates']}; consts = {c['id']: c for c in reg['constants']}
claims = reg['claims']; cbyid = {c['id']: c for c in claims}
SAMPLE_WINDOWS = [
 ('MAT', 5, 43, 48), ('MAT', 7, 17, 19), ('MAT', 8, 1, 999), ('MAT', 9, 1, 999),
 ('MAT', 14, 1, 999), ('MAT', 15, 1, 999), ('MAT', 16, 1, 999), ('MAT', 17, 1, 999),
 ('LUK', 10, 25, 37), ('GAL', 6, 1, 5), ('GAL', 6, 10, 10),
 ('ROM', 7, 15, 19), ('ROM', 14, 3, 3), ('ROM', 14, 21, 21), ('ROM', 15, 2, 2),
 ('1CO', 12, 22, 22), ('1CO', 15, 13, 17), ('2CO', 2, 6, 8), ('2CO', 8, 12, 14), ('2CO', 9, 7, 7),
 ('1TI', 5, 19, 19), ('2TI', 2, 2, 2), ('1PE', 3, 15, 16), ('1PE', 5, 1, 3),
 ('JON', 1, 1, 999), ('JON', 2, 1, 999), ('JON', 3, 1, 999), ('JON', 4, 1, 999), ('OBA', 1, 1, 999)]
def in_windows(ref):
    b, cv = ref.split(' '); ch, v = cv.split(':'); ch, v = int(ch), int(v)
    return any(b == wb and ch == wc and lo <= v <= hi for wb, wc, lo, hi in SAMPLE_WINDOWS)
# global usage counts
pred_claims = collections.defaultdict(set); const_claims = collections.defaultdict(set)
def walk(f, fn, env=()):
    fn(f, env); op = f['op']
    if op in ('forall', 'exists'): walk(f['body'], fn, env + ((f['var'], f['sort']),))
    elif op == 'not': walk(f['body'], fn, env)
    elif op in ('and', 'or', 'implies', 'iff'): walk(f['left'], fn, env); walk(f['right'], fn, env)
for c in claims:
    def g(f, env, cid=c['id']):
        if f['op'] == 'atom':
            pred_claims[f['predicate']].add(cid)
            for t in f['args']:
                if not isinstance(t, str): const_claims[t['const']].add(cid)
        if f['op'] == 'eq':
            for t in (f['left'], f['right']):
                if not isinstance(t, str): const_claims[t['const']].add(cid)
    walk(c['formula'], g)
def short(pid): return '.'.join(pid.split('.')[-2:]) if pid.split('.')[-2] in ('event','action','state','content','object','role','context','group','person') or pid.split('.')[-2][:1].isdigit() else pid.split('.')[-1]
def render(f):
    op = f['op']
    T = lambda t: t if isinstance(t, str) else '#' + short(t['const'])
    if op == 'atom': return f"{short(f['predicate'])}({', '.join(T(t) for t in f['args'])})"
    if op in ('forall', 'exists'): return f"{'∀' if op=='forall' else '∃'}{f['var']}:{f['sort']}. {render(f['body'])}"
    if op == 'not': return '¬' + render(f['body'])
    if op == 'eq': return f"{T(f['left'])} = {T(f['right'])}"
    return '(' + render(f['left']) + {' and': ''}.get('', '') + {'and': ' ∧ ', 'or': ' ∨ ', 'implies': ' → ', 'iff': ' ↔ '}[op] + render(f['right']) + ')'
CONTENT_SORTS = {'proposition', 'utterance', 'action', 'disposition', 'intention', 'consequence', 'commandment', 'obligation', 'promise'}
def lean_name(k): return 'C_' + re.sub('[^A-Za-z0-9_]', '_', k) + '_' + hashlib.sha256(k.encode()).hexdigest()[:10]
decl_module = {}
for p in glob.glob(os.path.join(W, '*/NEW_DECLARATIONS.json')) + [os.path.join(W, 'base/DECLARATIONS.json')]:
    try:
        for k, v in json.load(open(p)).items(): decl_module.setdefault(k, v.get('module'))
    except Exception: pass
def profile(c):
    f = c['formula']; atoms = []; binders = []; eqs = []; ops = collections.Counter(); depth = [0]
    def d(f, lvl=0):
        depth[0] = max(depth[0], lvl); ops[f['op']] += 1
        if f['op'] in ('forall', 'exists'): binders.append(f); d(f['body'], lvl + 1)
        elif f['op'] == 'not': d(f['body'], lvl + 1)
        elif f['op'] in ('and', 'or', 'implies', 'iff'): d(f['left'], lvl + 1); d(f['right'], lvl + 1)
        elif f['op'] == 'atom': atoms.append(f)
        elif f['op'] == 'eq': eqs.append(f)
    d(f)
    occ = collections.Counter()
    for a in atoms:
        for t in a['args']: occ[t if isinstance(t, str) else '#' + t['const']] += 1
    for e in eqs:
        for t in (e['left'], e['right']): occ[t if isinstance(t, str) else '#' + t['const']] += 1
    ps = sorted({a['predicate'] for a in atoms}); cs = sorted({k[1:] for k in occ if k.startswith('#')})
    roles = [preds[p]['semantic_role'] for p in ps]
    nullary = sum(1 for a in atoms if not a['args'])
    shared_atoms = sum(1 for a in atoms if len(pred_claims[a['predicate']]) >= 2)
    linked = sum(1 for k, n in occ.items() if n >= 2)  # entity occurrences reused inside the formula
    cross_consts = sum(1 for k in cs if len(const_claims[k]) >= 2)
    opaque_content = [k for k in cs if consts[k]['sort'] in CONTENT_SORTS and len(const_claims[k]) == 1]
    context_arg = any('context' in preds[p]['sorts'] for p in ps)
    # guard pattern: forall ... implies with antecedent atom(s) mentioning the bound variable
    guarded = False
    def gp(f):
        nonlocal guarded
        if f['op'] == 'forall':
            b = f['body']
            while b['op'] == 'forall': b = b['body']
            if b['op'] == 'implies': guarded = True
    walk(f, lambda x, env: gp(x))
    unguarded_univ = bool(binders) and any(b['op'] == 'forall' for b in binders) and not guarded
    # relational class (mechanical, not a quality score)
    if c['depth'] == 'opaque': cls = 'O_opaque'
    elif len(atoms) == 1 and not binders and not eqs:
        a = atoms[0]
        if not a['args']: cls = 'W0_nullary_structured'
        elif len(pred_claims[a['predicate']]) == 1: cls = 'W1_single_oneuse_atom'
        else: cls = 'S1_single_shared_atom'
    elif linked == 0: cls = 'P_unlinked_connectives'
    else: cls = 'R_linked_relational'
    return dict(atoms=len(atoms), nullary_atoms=nullary, shared_vocab_atoms=shared_atoms, binders=len(binders),
                eq=len(eqs), ops=dict(ops), formula_depth=depth[0], linked_entities=linked, cross_claim_constants=cross_consts,
                opaque_content_constants=opaque_content, context_sorted_predicate=context_arg, guarded_universal=guarded,
                unguarded_universal=unguarded_univ, roles=roles, predicates=ps, constants=cs, relational_class=cls)
sample = []
for c in claims:
    refs = [w['reference'] for w in c['witnesses']]
    if any(in_windows(r) for r in refs) or c['kind'] == 'genealogy':
        sample.append(c)
verse_text = {}
need = {w['node_id'] for c in sample for w in c['witnesses']}
for line in open(os.path.join(root, 'source/verses.jsonl'), encoding='utf-8'):
    r = json.loads(line); r = r.get('canonical_record', r)
    if r['node_id'] in need: verse_text[r['node_id']] = r['text_raw'].strip()
rows = []
for c in sample:
    p = profile(c)
    rows.append(dict(id=c['id'], kind=c['kind'], depth=c['depth'], genre=c['genre'], speaker=c['speaker'], audience=c['audience'],
                     scope=c['scope'], interpretation=c['interpretation'], limitations=c['limitations'],
                     witnesses=[w['reference'] for w in c['witnesses']], formula=render(c['formula']),
                     lean_module=decl_module.get(c['id']), lean_content='C_' + lean_name(c['id'])[2:],
                     predicate_defs={k: dict(sorts=preds[k]['sorts'], role=preds[k]['semantic_role'], uses=len(pred_claims[k]), description=preds[k]['description']) for k in p['predicates']},
                     constant_defs={k: dict(sort=consts[k]['sort'], uses=len(const_claims[k]), description=consts[k]['description']) for k in p['constants']},
                     **{k: v for k, v in p.items() if k not in ('predicates', 'constants')}))
# aggregate metrics with explicit denominators
N = len(rows)
sp = {k for r in rows for k in r['predicate_defs']}; sc = {k for r in rows for k in r['constant_defs']}
agg = dict(
  selection='claims with >=1 witness in SAMPLE_WINDOWS, plus all kind=genealogy claims (registry-wide)',
  windows=SAMPLE_WINDOWS, claims=N,
  by_depth=dict(collections.Counter(r['depth'] for r in rows)), by_kind=dict(collections.Counter(r['kind'] for r in rows).most_common()),
  relational_class=dict(collections.Counter(r['relational_class'] for r in rows).most_common()),
  unique_predicates=len(sp), unique_constants=len(sc),
  predicates_used_by_one_claim_registry_wide=sum(1 for k in sp if len(pred_claims[k]) == 1),
  constants_used_by_one_claim_registry_wide=sum(1 for k in sc if len(const_claims[k]) == 1),
  predicate_reuse_hist=dict(sorted(collections.Counter(min(len(pred_claims[k]), 10) for k in sp).items())),
  op_mix=dict(sum((collections.Counter(r['ops']) for r in rows), collections.Counter())),
  formula_depth_hist=dict(sorted(collections.Counter(r['formula_depth'] for r in rows).items())),
  claims_with_binders=sum(1 for r in rows if r['binders']), claims_with_eq=sum(1 for r in rows if r['eq']),
  claims_with_linked_entities=sum(1 for r in rows if r['linked_entities']),
  claims_with_context_sorted_predicate=sum(1 for r in rows if r['context_sorted_predicate']),
  claims_scope_metadata_only=sum(1 for r in rows if not r['context_sorted_predicate'] and not r['guarded_universal']),
  claims_guarded_universal=sum(1 for r in rows if r['guarded_universal']), claims_unguarded_universal=sum(1 for r in rows if r['unguarded_universal']),
  claims_with_opaque_content_constant=sum(1 for r in rows if r['opaque_content_constants']),
  structured_claims_whose_payload_is_one_use_only=sum(1 for r in rows if r['depth']=='structured' and all(v['uses']==1 for v in r['predicate_defs'].values())),
  role_mix=dict(collections.Counter(x for r in rows for x in r['roles']).most_common()),
)
# witness overlap
vcl = collections.defaultdict(list)
for r in rows:
    for w in r['witnesses']: vcl[w].append(r['id'])
agg['sample_verses_with_claims'] = len(vcl)
agg['verses_with_multiple_claims'] = sum(1 for v in vcl.values() if len(v) > 1)
agg['max_claims_per_verse'] = max(len(v) for v in vcl.values())
agg['claims_with_multiple_witnesses'] = sum(1 for r in rows if len(r['witnesses']) > 1)
# per-verse best relational class
order = ['R_linked_relational', 'P_unlinked_connectives', 'S1_single_shared_atom', 'W1_single_oneuse_atom', 'W0_nullary_structured', 'O_opaque']
best = {}
cls_of = {r['id']: r['relational_class'] for r in rows}
for v, ids in vcl.items(): best[v] = min((cls_of[i] for i in ids), key=order.index)
agg['per_verse_best_class'] = dict(collections.Counter(best.values()).most_common())
os.makedirs(out, exist_ok=True)
json.dump(dict(aggregate=agg, claims=rows, verse_text={k: verse_text[k] for k in sorted(verse_text)}), open(os.path.join(out, 'SAMPLE_AUDIT.json'), 'w'), indent=1, ensure_ascii=False)
SUMMARY_KEYS = ('id', 'kind', 'genre', 'depth', 'lean_module', 'lean_content', 'witnesses', 'formula', 'atoms',
                'nullary_atoms', 'binders', 'eq', 'formula_depth', 'linked_entities', 'cross_claim_constants',
                'opaque_content_constants', 'context_sorted_predicate', 'guarded_universal', 'unguarded_universal',
                'relational_class')
summary = dict(note='Projection of SAMPLE_AUDIT.json written by tools/sample_audit.py (build step 7): aggregate plus '
                    'one compact row per sampled claim; verse texts omitted (they are in the pinned source/verses.jsonl).',
               aggregate=agg, claims=[{k: r[k] for k in r if k in SUMMARY_KEYS} for r in rows])
json.dump(summary, open(os.path.join(out, 'SAMPLE_AUDIT_SUMMARY.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(agg, indent=1, ensure_ascii=False))
